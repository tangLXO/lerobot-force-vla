"""Non-blocking client. All packet times used for expiry are on the local monotonic clock."""

import hashlib
import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import grpc
import numpy as np

from lerobot.force_control.async_plan import ArmReply, Observation

from .brain_service import CLOCK, METHOD, VERSION, encode_observation


@dataclass(frozen=True)
class Request:
    source: Observation
    gripper_deg: float
    images: dict
    instruction: str
    mock_phase: str | None = None


@dataclass(frozen=True)
class FaultInjection:
    """Delay on the simulated return path can reorder two independent in-flight requests."""

    return_delay_ms: float = 0
    copies: int = 1
    disconnect: bool = False

    def __post_init__(self):
        if not 0 <= self.return_delay_ms <= 5000 or self.copies not in (1, 2):
            raise ValueError("Expected a bounded simulated fault")


@dataclass
class Delivery:
    source: Observation
    response: dict | None
    timing: dict
    error: str | None = None

    def chunk(self):
        from lerobot.force_student.task_condition import TaskIntent

        from .coordination import BrainChunk

        reply = self.response
        arm = ArmReply(
            self.source.attempt,
            self.source.sequence,
            self.source.captured_ns,
            reply["representation"],
            tuple(tuple(row) for row in reply["arm_deg"]),
        )
        reference = reply.get("gripper_deg")
        if any(key in reply for key in ("condition", "grasp", "release")):
            raise ValueError("Network permissions and task conditions require a versioned TaskIntent")
        payload = reply.get("intent")
        intent = None
        if payload is not None:
            if not isinstance(payload, dict):
                raise ValueError("Expected a versioned intent object")
            intent = TaskIntent.from_payload(payload)
            if (intent.attempt, intent.sequence, intent.source_ns) != (
                arm.attempt,
                arm.sequence,
                arm.plan_start_ns,
            ) or (intent.condition and intent.condition.kind == "C0"):
                raise ValueError("Mismatched or external oracle intent on the model channel")
        return BrainChunk(arm=arm, gripper_deg=None if reference is None else tuple(reference), intent=intent)


def query(rpc, metadata, request, timeout_s, backend):
    source = request.source
    began = CLOCK()
    state = (*source.arm_deg, request.gripper_deg)
    payload = encode_observation(
        asdict(source.attempt),
        source.sequence,
        source.captured_ns,
        state,
        request.images,
        request.instruction,
        mock_phase=request.mock_phase,
    )
    sent = CLOCK()
    reply = json.loads(rpc(payload, metadata=metadata, timeout=timeout_s))
    received = CLOCK()
    if (
        reply["protocol"] != VERSION
        or reply["backend"] != backend
        or reply["attempt"] != asdict(source.attempt)
        or reply["sequence"] != source.sequence
        or reply["source_ns"] != source.captured_ns
        or reply["payload_sha256"] != hashlib.sha256(payload).hexdigest()
        or reply["representation"] != "absolute"
        or not np.array_equal(reply["source_arm_deg"], np.asarray(source.arm_deg, dtype=np.float32))
    ):
        raise ValueError("Brain reply does not match the locally retained observation")
    arm = np.asarray(reply["arm_deg"])
    if arm.shape != (50, 6) or not np.isfinite(arm).all():
        raise ValueError("Invalid arm predictions")
    if backend == "native_a6" and any(
        key in reply for key in ("grasp", "release", "gripper_deg", "condition", "intent")
    ):
        raise ValueError("A6 produced an undeclared task or gripper output")
    forward = reply["server_inference_ns"]
    unpack = reply["server_unpack_ns"]
    if any(type(x) is not int or x < 0 for x in (forward, unpack)):
        raise ValueError("Invalid server timing")
    timing = {
        "pack_ms": (sent - began) / 1e6,
        "rpc_ms": (received - sent) / 1e6,
        "infer_ms": forward / 1e6,
        "rpc_residual_ms": (received - sent - forward - unpack) / 1e6,
        "source_ns": source.captured_ns,
        "received_ns": received,
        "request_bytes": len(payload),
    }
    return Delivery(source, reply, timing)


class AsyncBrainLink:
    """The Owner polls finished RPCs. A full worker pool skips a new source without blocking a tick."""

    def __init__(self, channel, token, backend, *, timeout_s=1.0, workers=2):
        if timeout_s <= 0 or not 1 <= workers <= 4:
            raise ValueError("Invalid RPC timeout or worker count")
        self.rpc = channel.unary_unary(METHOD)
        self.metadata = (("b601-auth", token),)
        self.backend = backend
        self.timeout_s = timeout_s
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="b601-brain")
        self.slots = threading.BoundedSemaphore(workers)
        self.completed = queue.SimpleQueue()
        self.skipped = 0

    def offer(self, request, *, fault=FaultInjection()):
        if not self.slots.acquire(blocking=False):
            self.skipped += 1
            return False
        # Copying the image or encoding the archive belongs off the scheduling thread.
        # Callers supply immutable frame buffers for the lifetime of the request.
        self.executor.submit(self._call, request, fault)
        return True

    def _call(self, request, fault):
        try:
            if fault.disconnect:
                raise ConnectionError("injected disconnect")
            item = query(self.rpc, self.metadata, request, self.timeout_s, self.backend)
            if fault.return_delay_ms:
                time.sleep(fault.return_delay_ms / 1000)
            item.timing["delivered_ns"] = CLOCK()
        except Exception as exc:
            code = exc.code().name if isinstance(exc, grpc.RpcError) else type(exc).__name__
            item = Delivery(request.source, None, {"delivered_ns": CLOCK()}, code)
        self.completed.put((item, fault.copies))

    def drain(self):
        while True:
            try:
                item, copies = self.completed.get_nowait()
            except queue.Empty:
                return
            self.slots.release()
            for _ in range(copies):
                yield item

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
