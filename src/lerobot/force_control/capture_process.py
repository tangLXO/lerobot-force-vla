"""Isolate capture, encoding and commit work from the motor interpreter.

The producer retains hardware ownership. Only immutable completed ticks,
original Sensor samples and explicit end boundaries cross the bounded channel.
The child reuses DemonstrationController, LeRobotDataset and Sidecar v2.
"""

from __future__ import annotations

import copy
import multiprocessing
import os
import queue
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

from lerobot.datasets.sensor_raw_input import RawStreamDescriptor, RawStreamInput
from lerobot.utils.import_utils import _av_available, _datasets_available, require_package

from .demonstration import CameraCapture, DemonstrationController, TeacherRecordConfig
from .owner import OwnerSubscription

if TYPE_CHECKING or (_av_available and _datasets_available):
    from lerobot.datasets.sensor_stream import SensorStreamRecorder


class _StopFlag:
    """Monotonic byte without a cross-process condition wait on a crashed child."""

    def __init__(self, context):
        self.value = context.RawValue("b", 0)

    def set(self):
        self.value.value = 1

    def is_set(self):
        return bool(self.value.value)


class _CompletedTicks:
    """Recorder endpoint only; no command posting or motor transport exists here."""

    def __init__(self, joint_names, control_hz):
        self.runtime = SimpleNamespace(config=SimpleNamespace(joint_names=joint_names, control_hz=control_hz))
        self.is_running = False
        self.has_resources = False
        self._latest = None
        self._subscriptions = []
        self._prepared = None
        self._lock = threading.Lock()

    def snapshot(self):
        return self._latest

    def subscribe(self, capacity):
        with self._lock:
            if self._prepared is not None:
                subscription = self._prepared
                if subscription.queue.maxsize != capacity:
                    raise RuntimeError("Recorder completed-tick capacity changed during startup")
                self._prepared = None
                return subscription
            subscription = OwnerSubscription(capacity)
            self._subscriptions.append(subscription)
        return subscription

    def prepare_episode(self, capacity):
        """Receive ticks before asynchronous recorder startup claims its queue."""
        with self._lock:
            if self._subscriptions:
                raise RuntimeError("Previous recorder completed-tick queue is still owned")
            self._prepared = OwnerSubscription(capacity)
            self._subscriptions.append(self._prepared)

    def clear_episode(self):
        """Retire unclaimed startup queues after failure as well as normal queues."""
        with self._lock:
            for subscription in self._subscriptions:
                subscription.closed = True
            self._subscriptions.clear()
            self._prepared = None

    def unsubscribe(self, subscription):
        with self._lock:
            if subscription in self._subscriptions:
                self._subscriptions.remove(subscription)
            subscription.closed = True

    def accept(self, snapshot):
        self._latest = snapshot
        with self._lock:
            for subscription in self._subscriptions:
                try:
                    subscription.queue.put_nowait(snapshot)
                except queue.Full as exc:
                    subscription.error = "Recorder completed-tick queue overflow"
                    raise RuntimeError(subscription.error) from exc


class _ChildController(DemonstrationController):
    def __init__(self, *args, **kwargs):
        self.start_processed = False
        super().__init__(*args, **kwargs)

    def _start(self, config):
        try:
            super()._start(config)
        finally:
            self.start_processed = True

    def _check_resume(self, root):
        self.validating_history.value = 1
        try:
            super()._check_resume(root)
        finally:
            self.validating_history.value = 0

    def _prepare_next_capture(self):
        # Codec startup can pause this interpreter's camera readers. Do it
        # between episodes, before the producer can subscribe the next tick.
        self._dataset.prepare_episode_recording(collect_garbage=False)

    def prepare_after_discard(self):
        """Reopen the cancelled codecs and see fresh RGB before accepting new ticks."""
        self._dataset.prepare_episode_recording(collect_garbage=False)
        prepared_ns = time.perf_counter_ns()
        deadline = time.monotonic() + 5
        while not self._save_cancelled():
            self._cameras.check_health()
            frames = [buffer.latest() for buffer in self._cameras.buffers.values()]
            now = time.perf_counter_ns()
            if all(
                frame is not None
                and prepared_ns <= frame.timestamp_ns <= frame.arrival_timestamp_ns <= now
                and now - frame.timestamp_ns <= self._config.camera_max_age_ms * 1e6
                for frame in frames
            ):
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("Cameras did not publish fresh frames after discard")
            time.sleep(0.005)


def _latest_put(channel, value):
    try:
        channel.put_nowait(value)
    except queue.Full:
        # Telemetry may be replaced; samples and boundaries never use this path.
        try:
            channel.get_nowait()
        except queue.Empty:
            return
        with suppress(queue.Full):
            channel.put_nowait(value)


def _capture_worker(
    config,
    descriptor,
    names,
    hz,
    instance,
    provenance,
    incoming,
    outgoing,
    cancel,
    close_failed,
    cameras,
    source_file,
    terminal=None,
    validating_history=None,
):
    # This channel contains replaceable status/previews, never samples or commit
    # receipts. A full preview pipe must not keep an otherwise closed child alive.
    outgoing.cancel_join_thread()
    controller = None
    source = RawStreamInput(descriptor, 0)
    owner = _CompletedTicks(names, hz)
    token = released = None
    discarded = False
    received_controls = 0
    previous_tick = None
    next_status = next_preview = 0.0
    preview = {}
    failure = None
    parent = multiprocessing.parent_process()
    if parent is not None:
        incoming._writer.close()

    def recorder_factory(root, _sensors):
        return SensorStreamRecorder.from_raw_inputs(root, {instance: source})

    def emit(**extra):
        status = controller.status() if controller else {"state": "error", "active": False}
        if failure is not None:
            extra["error"] = failure
        _latest_put(outgoing, {"status": status, "preview": preview, "released": released, **extra})

    try:
        if Path(__file__).resolve() != Path(source_file).resolve():
            raise RuntimeError("Capture child imported a different source checkout")
        provenance = {
            **provenance,
            "capture_process": {
                "writer_pid": os.getpid(),
                "producer_pid": os.getppid(),
                "transport": "bounded_original_samples_and_completed_ticks_v1",
            },
        }
        controller = _ChildController(
            owner,
            descriptor,
            force_instance=instance,
            provenance=provenance,
            camera_factory=cameras,
            recorder_factory=recorder_factory,
        )
        controller._completion_cancel = cancel
        controller.validating_history = validating_history
        controller.prepare_before_control(config)
        emit(ready=True)
        while True:
            if parent is not None and not parent.is_alive():
                cancel.set()
                raise RuntimeError("Capture producer exited before recorder shutdown")
            try:
                kind, payload = incoming.get(timeout=0.01)
            except queue.Empty:
                kind, payload = None, None
            # Cancellation withholds completion immediately. Orderly shutdown
            # must still receive the producer's Raw/control tail before close.
            # Only a failed close delivery may abort at an empty input queue.
            if close_failed.is_set() and kind is None:
                break
            if kind == "close":
                controller._shutdown_error = payload
                break
            if kind == "owner":
                owner.is_running, owner._latest = payload
            elif kind == "start":
                if token is not None:
                    raise RuntimeError("Capture producer started before prior episode release")
                token, descriptor, first_sequence, value = payload
                episode_config = TeacherRecordConfig(**value["config"])
                episode_config.validate()
                owner.prepare_episode(episode_config.queue_capacity)
                source = RawStreamInput(descriptor, first_sequence)
                controller.sensor = descriptor
                controller._recorder.close()
                controller._recorder = recorder_factory(controller._dataset.root, {})
                controller.start_processed = False
                received_controls, previous_tick = 0, None
                controller.submit("record_start", value)
            elif kind == "data":
                message_token, samples, snapshots = payload
                if message_token != token or token is None:
                    raise RuntimeError("Capture data belongs to another episode")
                for sample in samples:
                    source.accept(sample)
                for snapshot in snapshots:
                    if previous_tick is not None and snapshot.tick_id != previous_tick + 1:
                        raise RuntimeError("Capture IPC control tick gap")
                    previous_tick = snapshot.tick_id
                    received_controls += 1
                    owner.accept(snapshot)
            elif kind == "end":
                message_token, count, end_sequence, command, value = payload
                if message_token != token or count != received_controls:
                    raise RuntimeError("Capture IPC control tail incomplete")
                source.seal(end_sequence)
                discarded = command == "record_discard"
                if command == "interrupt":
                    # The sealed tail precedes close on this FIFO. close() will
                    # retain queued control evidence with the actual stop reason.
                    controller._shutdown_error = value.get("error")
                else:
                    controller.submit(command, value)
            elif kind == "outcome":
                controller.submit("record_outcome", payload)
            recorder_status = controller.status()
            if recorder_status.get("state") == "error":
                raise RuntimeError(recorder_status.get("error") or "Capture recorder failed")
            if token is not None and controller.start_processed and controller._uid is None:
                if controller._cleanup_pending:
                    raise RuntimeError("Capture child retained failed episode resources")
                owner.clear_episode()
                if discarded and not cancel.is_set():
                    controller.prepare_after_discard()
                discarded = False
                released, token = token, None
            now = time.monotonic()
            if now >= next_status:
                if now >= next_preview:
                    preview = controller.preview()
                    next_preview = now + 0.25
                emit(ready=True)
                next_status = now + 0.05
    except BaseException as exc:
        cancel.set()
        recorder_status = controller.status() if controller is not None else {}
        recorder_error = recorder_status.get("error") if recorder_status.get("state") == "error" else None
        failure = recorder_error or f"{type(exc).__name__}: {exc}"
        if controller is not None:
            controller._shutdown_error = failure
        emit()
    finally:
        try:
            if controller is not None:
                controller.close()
        except BaseException as exc:
            cleanup = f"Capture cleanup failed: {type(exc).__name__}: {exc}"
            failure = f"{failure}; {cleanup}" if failure else cleanup
            emit()
        owner.clear_episode()
        emit(closed=True)
        if terminal is not None:
            status = controller.status() if controller is not None else {}
            if failure:
                status.update(state="error", active=False, error=failure)
            try:
                terminal.send(status)
            finally:
                terminal.close()


class ProcessDemonstrationController:
    """Small producer bridge; all large allocations and file work stay in the child."""

    _writer_shutdown_grace_s = 30.0

    def __init__(
        self, owner, sensor, *, force_instance="gripper_force", provenance=None, camera_factory=CameraCapture
    ):
        """Allocate bounded channels without connecting hardware or starting a child."""
        self.owner, self.sensor = owner, sensor
        self.force_instance, self.provenance = force_instance, provenance or {}
        from .capture_contract import communication_policy

        policy = communication_policy(owner.runtime)
        if policy is not None:
            self.provenance = {**self.provenance, "communication_policy": policy}
        self._camera_factory = camera_factory
        self._context = multiprocessing.get_context("spawn")
        self._cancel = _StopFlag(self._context)
        self._close_failed = _StopFlag(self._context)
        self._incoming = self._context.Queue(maxsize=256)
        self._outgoing = self._context.Queue(maxsize=4)
        self._commands = queue.Queue(maxsize=8)
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._status = {"state": "idle", "active": False, "episode_count": 0, "frame_count": 0, "error": None}
        self._preview = {}
        self._process = self._thread = None
        self._lease = self._raw = self._ticks = None
        self._token = None
        self._count = 0
        self._error = None
        self._end_command = None
        self._restart = None
        self._closed = False
        self._writer_stop_deadline = None
        self._writer_killed = False
        self._terminal = None
        self._final_status = None
        self._validating_history = self._context.RawValue("b", 0)
        self._shutdown_error = None

    @property
    def has_resources(self):
        """Keep ownership until producer and writer exit have both been confirmed."""
        return not self._closed and self._process is not None

    def status(self):
        """Return the latest detached recorder telemetry."""
        with self._lock:
            return copy.deepcopy(self._status)

    def preview(self):
        """Return small child-generated camera previews."""
        with self._lock:
            return copy.deepcopy(self._preview)

    def prepare_before_control(self, config, *, stop=None):
        """Spawn and prewarm the recorder before any motor or sampling worker starts."""
        require_package("datasets", extra="dataset")
        require_package("av", extra="dataset")
        if self.owner.is_running or self.owner.has_resources or self._process is not None:
            raise RuntimeError("Capture process preparation requires an unopened motor owner")
        if stop is not None and stop.is_set():
            raise InterruptedError("user_stop_before_owner_start")
        config.validate()
        self._terminal, terminal_sender = self._context.Pipe(duplex=False)
        self._process = self._context.Process(
            target=_capture_worker,
            args=(
                config,
                RawStreamDescriptor.from_sensor(self.sensor),
                tuple(self.owner.runtime.config.joint_names),
                self.owner.runtime.config.control_hz,
                self.force_instance,
                self.provenance,
                self._incoming,
                self._outgoing,
                self._cancel,
                self._close_failed,
                self._camera_factory,
                str(Path(__file__).resolve()),
                terminal_sender,
                self._validating_history,
            ),
            name="teacher-capture-writer",
            daemon=False,
        )
        try:
            self._process.start()
        finally:
            terminal_sender.close()
        # Only the child writes previews and reads capture input. Keeping these
        # duplicates open can hide a broken pipe if it dies mid-message.
        self._outgoing._writer.close()
        self._incoming._reader.close()
        self._thread = threading.Thread(target=self._bridge, name="teacher-capture-producer", daemon=False)
        self._thread.start()
        deadline = time.monotonic() + 60
        while not self._ready.wait(0.05):
            if self._stop.is_set() or (stop is not None and stop.is_set()):
                self._cancel.set()
                raise InterruptedError("user_stop_before_owner_start")
            if self._validating_history.value:
                deadline = time.monotonic() + 60
            elif time.monotonic() >= deadline:
                raise TimeoutError("Capture process preparation timed out")
        if self._error:
            raise RuntimeError(self._error)

    def submit(self, kind, value=None):
        """Queue capture intent without waiting on hardware or file I/O."""
        if kind not in ("record_start", "record_finish", "record_discard", "record_outcome"):
            raise ValueError("Unsupported recording event")
        if self._stop.is_set() or self._error or not self._ready.is_set():
            raise RuntimeError(self._error or "Capture process is not ready")
        try:
            self._commands.put_nowait((kind, copy.deepcopy(value or {})))
        except queue.Full as exc:
            raise RuntimeError("Recording event queue is full") from exc

    def _send(self, kind, payload):
        try:
            self._incoming.put_nowait((kind, payload))
        except queue.Full as exc:
            raise RuntimeError("Capture IPC overflow; episode cannot be complete") from exc

    def _receive(self):
        while True:
            try:
                event = self._outgoing.get_nowait()
            except queue.Empty:
                return
            except (EOFError, BrokenPipeError) as exc:
                raise RuntimeError("Capture writer status channel closed unexpectedly") from exc
            with self._lock:
                self._status = event["status"]
                if (
                    self._token is not None
                    and event.get("released") != self._token
                    and self._status["state"] in ("discarded", "saved")
                ):
                    # A manual start can claim the next segment only after the
                    # writer releases this one and finishes camera/codec preparation.
                    self._status = {**self._status, "busy": True}
                self._preview = event.get("preview", {})
            if event.get("error"):
                raise RuntimeError(event["error"])
            if event.get("released") == self._token and self._token is not None:
                self._release()
                if self._restart is not None and not self._stop.is_set():
                    value, self._restart = self._restart, None
                    self._begin(value)
            if event.get("ready"):
                self._ready.set()

    def _read_terminal(self, timeout=0):
        if self._terminal is not None and self._final_status is None:
            try:
                if self._terminal.poll(timeout):
                    self._final_status = self._terminal.recv()
            except (EOFError, OSError):
                self._final_status = {}

    def _begin(self, value):
        if self._token is not None or not self.owner.is_running:
            raise RuntimeError("Recording requires a running owner and no pending episode")
        config = TeacherRecordConfig(**value["config"])
        config.validate()
        self._record_value = copy.deepcopy(value)
        self._lease = self.sensor.acquire_recorder()
        self._raw = self.sensor.subscribe(self.sensor.config.resolve_recorder_queue_capacity())
        self._lease.start_sequence = self._raw.start_sequence
        self._ticks = self.owner.subscribe(config.queue_capacity)
        self._token, self._count, self._end_command = str(uuid.uuid4()), 0, None
        self._send("owner", (self.owner.is_running, self.owner.snapshot()))
        self._send(
            "start",
            (self._token, RawStreamDescriptor.from_sensor(self.sensor), self._raw.start_sequence, value),
        )

    @staticmethod
    def _take(subscription, limit):
        result = []
        for _ in range(limit):
            try:
                result.append(subscription.queue.get_nowait())
            except queue.Empty:
                break
        return result

    def _drain(self):
        if self._token is None or self._end_command:
            return False
        self.sensor._check_recorder_fault()
        if self._lease.error or self._raw.overflowed:
            raise RuntimeError(self._lease.error or "Capture Raw producer overflow")
        self._ticks.check_health()
        samples, snapshots = self._take(self._raw, 32), self._take(self._ticks, 8)
        if samples or snapshots:
            self._send("data", (self._token, samples, snapshots))
            self._count += len(snapshots)
            return True
        return False

    def _end(self, kind, value):
        if self._token is None or self._end_command:
            raise RuntimeError("No episode is recording")
        if kind == "record_discard" and value.get("rerecord"):
            self._restart = copy.deepcopy(self._record_value)
            value = {**value, "rerecord": False}
        freeze = getattr(self.owner, "freeze_subscription", self.owner.unsubscribe)
        freeze(self._ticks)
        self.sensor.unsubscribe(self._raw)
        while self._drain():
            pass
        self._send("end", (self._token, self._count, self._raw.end_sequence, kind, value))
        self._end_command = kind

    def _freeze(self):
        if self._ticks is not None:
            self.owner.unsubscribe(self._ticks)
        if self._raw is not None:
            self.sensor.unsubscribe(self._raw)

    def _release(self):
        self._freeze()
        if self._lease is not None:
            self.sensor.release_recorder(self._lease)
        self._lease = self._raw = self._ticks = self._token = None

    def _bridge(self):
        next_owner = 0.0
        try:
            while not self._stop.is_set():
                self._receive()
                self._read_terminal()
                if self._final_status is not None:
                    raise RuntimeError(
                        self._final_status.get("error") or "Capture writer exited unexpectedly"
                    )
                if self._lease is not None:
                    self.sensor._check_recorder_fault()
                    if self._lease.error:
                        raise RuntimeError(self._lease.error)
                if not self._process.is_alive():
                    raise RuntimeError(f"Capture process exited unexpectedly ({self._process.exitcode})")
                try:
                    kind, value = self._commands.get_nowait()
                except queue.Empty:
                    kind, value = None, None
                if kind == "record_start":
                    self._begin(value)
                elif kind in ("record_finish", "record_discard"):
                    self._end(kind, value)
                elif kind == "record_outcome":
                    self._send("outcome", value)
                self._drain()
                # Resume verification may take longer than the entire queue's
                # capacity. The unopened Owner has no evidence to forward until
                # the writer finishes preparation and starts receiving messages.
                # Discard prewarm has no ticks to consume. The next start sends
                # fresh owner state explicitly, so periodic status can wait.
                if (
                    self._ready.is_set()
                    and self._end_command != "record_discard"
                    and time.monotonic() >= next_owner
                ):
                    self._send("owner", (self.owner.is_running, self.owner.snapshot(allow_empty=True)))
                    next_owner = time.monotonic() + 0.05
                self._stop.wait(0.002)
        except BaseException as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self._cancel.set()
            with self._lock:
                self._status.update(state="error", active=False, error=self._error)
            self._ready.set()
        finally:
            self._freeze()
            if self._process.is_alive():
                try:
                    if self._token is not None and not self._end_command:
                        self._end("interrupt", {"error": self._shutdown_error or self._error})
                except Exception:
                    # Shared cancellation already withholds completion. Keep ownership
                    # until confirmed process exit; never claim a missing tail arrived.
                    self._cancel.set()
                try:
                    self._send("close", self._shutdown_error or self._error)
                except Exception:
                    self._cancel.set()
                    self._close_failed.set()

    def request_shutdown(self, *, error=None):
        """Latch cancellation before the motor owner publishes its stop tick."""
        if error:
            self._shutdown_error = error
        self._cancel.set()
        self._stop.set()

    def close(self, timeout_s=30, *, error=None):
        """Withhold completion, drain inputs and confirm writer exit before releasing leases."""
        if self._closed:
            return
        self.request_shutdown(error=error)
        deadline = time.monotonic() + timeout_s
        if self._thread is not None:
            self._thread.join(max(0, deadline - time.monotonic()))
            if self._thread.is_alive():
                raise TimeoutError("Capture producer shutdown unconfirmed; ownership retained")
        if self._process is not None and self._process.pid is not None:
            if self._writer_stop_deadline is None:
                self._writer_stop_deadline = time.monotonic() + self._writer_shutdown_grace_s
            join_by = min(deadline, self._writer_stop_deadline)
            self._read_terminal(max(0, join_by - time.monotonic()))
            self._process.join(max(0, join_by - time.monotonic()))
            if self._process.is_alive() and time.monotonic() >= self._writer_stop_deadline:
                # Cancellation is latched and the producer is gone. Only this
                # isolated file/camera writer can be reaped. Leave its journal
                # for normal writer recovery and retain leases until confirmed exit.
                if not self._writer_killed:
                    self._process.kill()
                    self._writer_killed = True
                self._process.join(max(0, deadline - time.monotonic()))
            if self._process.is_alive():
                raise TimeoutError("Capture writer shutdown unconfirmed; ownership retained")
            self._read_terminal()
        self._release()
        if self._terminal is not None:
            self._terminal.close()
            self._terminal = None
        missing_receipt = (
            self._process is not None and self._process.pid is not None and not self._final_status
        )
        if self._final_status:
            with self._lock:
                self._status = self._final_status
        if self._process is not None:
            self._process.close()
            self._process = None
        for channel in (self._incoming, self._outgoing):
            channel.cancel_join_thread()
            channel.close()
        self._closed = True
        if self._writer_killed or missing_receipt:
            error = (
                "Capture writer exceeded its shutdown deadline and was stopped"
                if self._writer_killed
                else "Capture writer exited without a final recording receipt"
            )
            with self._lock:
                self._status.update(
                    state="error", active=False, error=self._error or error, cleanup_error=error
                )
            if self._writer_killed or not self._error:
                raise RuntimeError(error)
        elif (
            self._final_status
            and self._final_status.get("state") == "error"
            and not self._error
            and not self._shutdown_error
        ):
            raise RuntimeError(
                self._final_status.get("error")
                or self._final_status.get("cleanup_error")
                or "Capture writer cleanup failed"
            )
