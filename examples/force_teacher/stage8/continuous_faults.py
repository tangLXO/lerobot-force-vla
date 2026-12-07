"""Fault injection for the continuous requester, including a real wall-clock blocked worker and memory Owner."""

import argparse
import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import grpc
import numpy as np
import torch

from lerobot.force_control.async_plan import PERIOD_NS, ArmReply, Attempt, Observation
from lerobot.force_control.fake_hardware import FakePlant
from lerobot.force_control.local_arm_plan import ArmFeedback
from lerobot.force_student.task_condition import TaskCondition
from lerobot.sensors.sensor import SensorSample

from ..stage7.brain_service import CAMERAS, CLOCK, OPTIONS, BrainService, ScriptedBrain
from ..stage7.coordination import BrainChunk, CoordinationLimits, PositionReference
from ..stage7.local_b2 import DEFAULT_FOLDER, FrozenB2
from ..stage7.local_runtime import NativeTactileRing, ticks
from ..stage7.transport import AsyncBrainLink, Request
from .continuous import ContinuousChunks
from .continuous_replay import OUT
from .handover import HandoverCoordinator

ARM = (0.0, -60.0, -75.0, 0.0, 0.0, 0.0)


def packet_faults():
    attempt = Attempt("timing", 1, "cycle", 1, "simulation")
    p = ContinuousChunks("D2", attempt)
    for seq, stamp in enumerate((1, 2, 3, 4)):
        p.sent(Observation(attempt, seq, stamp, ARM), stamp)

    def body(seq):
        return ArmReply(attempt, seq, seq + 1, "absolute", (ARM,) * 50)

    cases = {
        "new": p.delivery(body(2), 6),
        "duplicate": p.delivery(body(2), 7),
        "out_of_order": p.delivery(body(0), 8),
        "expired": p.delivery(body(3), 4 + 50 * PERIOD_NS),
    }
    p.reset(replace(attempt, revision=2))
    cases["prior_revision"] = p.delivery(body(1), 10 + 50 * PERIOD_NS)
    return cases


def blocked_pass(delay_ms):
    """The only commanded device is the repository's passive contact regression plant."""

    class Block(ScriptedBrain):
        def predict(self, meta, state, images):
            if meta["sequence"] == 1:
                begin = CLOCK()
                time.sleep(delay_ms / 1000)
                windows.append((begin, CLOCK()))
            out = super().predict(meta, state, images)
            out.pop("gripper_deg", None)
            return out

    windows = []
    attempt = Attempt("hold under blocked server", 1, "one", 1, "simulated_contact")
    ring = NativeTactileRing()
    plant = FakePlant(
        position_deg=-150.0, contact_position_deg=-149.0, stiffness_N_deg=0.12, response_time_s=0.025
    )
    feedback = FrozenB2(DEFAULT_FOLDER)
    limits = CoordinationLimits.recorded_b601()
    receipts = []
    faults = []
    owner = HandoverCoordinator(
        feedback,
        limits=limits,
        clock_ns=CLOCK,
        on_fault=lambda reason, action, joints: faults.append((CLOCK(), reason, action)),
    )

    def submit(arm, grip, source):
        plant.target_deg = grip
        receipts.append((CLOCK(), source, grip))
        return True

    stop = threading.Event()
    errors = []

    def native():
        i = 0
        wake = CLOCK()
        try:
            while not stop.is_set():
                now = CLOCK()
                if now < wake:
                    time.sleep((wake - now) / 1e9)
                    continue
                left, right = plant.forces()
                ring.publish(
                    attempt,
                    SensorSample(
                        now,
                        i,
                        {"left.normal_force": left, "right.normal_force": right},
                        arrival_timestamp_ns=CLOCK(),
                    ),
                )
                wake = max(wake + 2_500_000, now)
                i += 1
        except Exception as exc:
            errors.append(str(exc))

    token = "local-timing-fault"
    images = {k: np.zeros((480, 640, 3), np.uint8) for k in CAMERAS}
    stream = ContinuousChunks("D2", attempt)
    with (
        BrainService(Block(), token) as service,
        grpc.insecure_channel(f"127.0.0.1:{service.port}", options=OPTIONS) as ch,
    ):
        grpc.channel_ready_future(ch).result(timeout=5)
        link = AsyncBrainLink(ch, token, "scripted", timeout_s=2, workers=1)
        began = CLOCK()
        owner.activate(attempt, TaskCondition("C0", 2.0), now_ns=began)
        ring.activate(attempt, began)
        producer = threading.Thread(target=native)
        producer.start()
        seq = 0
        try:
            for _slot, due, _ in ticks(began + 60_000_000, 120):
                now = CLOCK()
                plant.advance()
                grip = plant.position_deg
                fb = ArmFeedback(ARM, (now,) * 6, (now,) * 6)
                for delivery in link.drain():
                    if delivery.error:
                        if stream.link_error(delivery.source) == "link_failed":
                            owner.fault(delivery.error, CLOCK())
                    elif not owner.fault_reason:
                        stream.receive_chunk(delivery.chunk(), CLOCK(), owner)
                if not owner.fault_reason and stream.wants_observation(CLOCK()):
                    obs = Observation(attempt, seq, due - 5_000_000, ARM)
                    if link.offer(Request(obs, grip, images, attempt.task, mock_phase="feedback")):
                        owner.observe(obs, CLOCK())
                        stream.sent(obs, CLOCK())
                        if seq == 0:
                            # Independent, explicitly scripted approach reference for a supported dummy object.
                            owner.offer_reference(
                                PositionReference(attempt, seq, obs.captured_ns, (-145.0,) * 50), CLOCK()
                            )
                        seq += 1
                if not owner.fault_reason:
                    stream.advance(
                        CLOCK(), fb, owner.tracker, lambda arm, t: owner.offer(BrainChunk(arm), t)["arm"]
                    )
                anchor = CLOCK()
                owner.tick(
                    anchor,
                    arm_deg=ARM,
                    gripper_deg=grip,
                    feedback_ns=now,
                    tactile=ring.window(attempt, anchor),
                    submit=submit,
                    scheduled_ns=due,
                )
        finally:
            stop.set()
            producer.join(timeout=3)
            link.close()
    if errors or producer.is_alive():
        raise RuntimeError(str(errors))
    if len(windows) != 1:
        raise RuntimeError(f"Expected one server block, got {windows}, faults {faults}")
    a, b = windows[0]
    during = [t for t, src, _ in receipts if src == "force_feedback" and a < t < b]
    return {
        "injected_ms": delay_ms,
        "observed_block_ms": (b - a) / 1e6,
        "requests": seq,
        "submissions_during_block": len(during),
        "submitted_feedback_total": sum(s == "force_feedback" for _, s, _ in receipts),
        "feedback_gaps_during_block_ms": (np.diff(during) / 1e6).tolist(),
        "faults": faults,
        "clock": "same workstation perf_counter_ns",
        "interval_ns": [a, b],
        "receipts": receipts,
        "plant": {"kind": "FakePlant", "stiffness_N_deg": 0.12, "response_time_s": 0.025, "supported": True},
    }


def main(output):
    torch.set_num_threads(1)
    runs = [blocked_pass(delay) for delay in (160, 620)]
    result = {"returns": packet_faults(), "blocked": runs}
    output.mkdir(parents=True, exist_ok=True)
    (output / "faults.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(result["returns"], [(r["injected_ms"], r["submissions_during_block"], r["faults"]) for r in runs])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    main(**vars(p.parse_args()))
