"""Record RL control evidence with the existing Sidecar v2 transaction writer."""

from __future__ import annotations

import math
import queue
import threading
from pathlib import Path

import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.sensor_stream import SensorStreamRecorder

from .observations import FORCE_FEATURES


def _frame_and_sync(row, instance):
    """Bind one submitted gripper action to the Owner's frozen observation."""
    state, action, left, right = (
        row.get(key) for key in ("q_measured_deg", "q_sent_deg", "force_left_N", "force_right_N")
    )
    if any(value is None or not math.isfinite(value) for value in (state, action, left, right)):
        raise ValueError("RL evidence tick has missing or invalid submitted values")
    start, anchor, measurement, arrival = (
        row.get(key)
        for key in ("tick_start_ns", "decision_anchor_ns", "force_timestamp_ns", "force_arrival_timestamp_ns")
    )
    if not all(type(value) is int and value >= 0 for value in (start, anchor, measurement, arrival)):
        raise ValueError("RL evidence tick has invalid observation times")
    if max(start, measurement, arrival) > anchor or row.get("force_valid") is not True:
        raise ValueError("RL evidence tick has no causal force selection")
    frame = {
        "observation.state": np.asarray([state], dtype=np.float32),
        "observation.tactile": np.asarray([left, right], dtype=np.float32),
        "action": np.asarray([action], dtype=np.float32),
    }
    capture = {
        "observation_start_ns": start,
        "frame_anchor_ns": anchor,
        "observation_complete_ns": anchor,
        "sensors": {
            instance: {
                "timestamp_ns": measurement,
                "arrival_timestamp_ns": arrival,
                "sequence": row["force_sequence"],
                "hardware_sequence": row.get("force_hardware_sequence"),
                "age_ns": anchor - measurement,
                "status": row["force_status"],
            }
        },
    }
    return frame, capture


class RLSidecarRecorder:
    """Write a camera-free RL Dataset without performing disk I/O on the Owner thread."""

    def __init__(self, root, sensor, owner, *, force_instance, task="Force RL control", queue_capacity=256):
        """Retain disconnected-safe configuration for a new recording."""
        self.root = Path(root).resolve()
        self.sensor = sensor
        self.owner = owner
        self.force_instance = force_instance
        self.task = task
        self.queue_capacity = queue_capacity
        self._worker = None
        self._dataset = None
        self._recorder = None
        self._subscription = None
        self._ready = threading.Event()
        self._finish = threading.Event()
        self._error = None
        self._status = {"state": "idle", "root": str(self.root), "frame_count": 0}

    @property
    def status(self) -> dict:
        """Return the latest detached recorder state for a supervisor or UI."""
        return self._status.copy()

    @property
    def has_resources(self) -> bool:
        """Keep dependent resources alive while the worker or recorder still owns them."""
        return (
            (self._worker is not None and self._worker.is_alive())
            or self._recorder is not None
            or self._dataset is not None
        )

    def _update(self, **fields):
        self._status = {**self._status, **fields}

    def start(self, timeout_s=30.0) -> None:
        """Wait for Raw subscription readiness before accepting control evidence."""
        if self._worker is not None:
            raise RuntimeError("RL sidecar recorder is single-use")
        if self.root.exists():
            raise FileExistsError(self.root)
        self._worker = threading.Thread(target=self._run, name="force-rl-sidecar", daemon=False)
        self._worker.start()
        if not self._ready.wait(timeout_s):
            self._finish.set()
            raise TimeoutError("RL sidecar recorder startup timed out")
        self.check_health()

    def check_health(self) -> None:
        """Raise if any recording queue or transaction failed."""
        if self._error is not None:
            raise RuntimeError(f"RL sidecar recording failed: {self._error}") from self._error
        subscription = self._subscription
        if subscription is not None:
            subscription.check_health()

    def close(self, timeout_s=300.0) -> None:
        """After Owner shutdown, commit eligible evidence and join the writer."""
        if self._worker is None:
            return
        self._finish.set()
        self._worker.join(timeout_s)
        if self._worker.is_alive():
            raise TimeoutError("RL sidecar recorder still owns resources")
        self._close_outputs()
        self.check_health()

    def _close_outputs(self):
        if self._recorder is not None:
            self._recorder.close()
            self._recorder = None
        if self._dataset is not None:
            self._dataset.finalize()
            self._dataset = None

    def _open(self):
        feature_paths = self.sensor.config.frame_features
        if feature_paths is None:
            feature_paths = tuple(self.sensor.features)
        if tuple(feature_paths) != FORCE_FEATURES or not self.sensor.config.required:
            raise ValueError("RL evidence requires a required Sidecar v2 two-force frame view")
        robot_names = ["gripper.pos"]
        tactile_names = [f"sensor.{self.force_instance}.{key}" for key in FORCE_FEATURES]
        self._dataset = LeRobotDataset.create(
            repo_id="local/force_rl",
            root=self.root,
            fps=50,
            robot_type="rebot_b601_gripper",
            use_videos=False,
            features={
                "observation.state": {"dtype": "float32", "shape": (1,), "names": robot_names},
                "action": {"dtype": "float32", "shape": (1,), "names": robot_names},
                "observation.tactile": {"dtype": "float32", "shape": (2,), "names": tactile_names},
            },
        )
        self._recorder = SensorStreamRecorder(self.root, {self.force_instance: self.sensor})
        uid = self._recorder.start_episode(0, dataset=self._dataset)
        self._recorder.wait_until_ready()
        # Subscribe to complete ticks only after the independent Raw start boundary.
        self._subscription = self.owner.subscribe(self.queue_capacity)
        self._update(state="recording", episode_uid=uid)
        return self._recorder._subscriptions[self.force_instance].start_sequence

    def _record(self, start_sequence):
        subscription = self._subscription
        frame_count = 0
        last_tick = None
        reason = None
        while reason is None:
            if self._finish.is_set() and not subscription.closed:
                self.owner.unsubscribe(subscription)
            self._recorder.check_health()
            try:
                snapshot = subscription.get(timeout=0 if subscription.closed else 0.05)
            except queue.Empty:
                if subscription.closed:
                    break
                continue
            if last_tick is not None and snapshot.tick_id != last_tick + 1:
                raise RuntimeError("RL evidence lost a completed control tick")
            last_tick = snapshot.tick_id
            row = snapshot.row
            if row.get("failure_reason") or row.get("phase") == "FAULT":
                reason = row.get("failure_reason") or "owner_fault"
                continue
            if row.get("rl", {}).get("requested_stage") == "finished":
                reason = "finished"
                continue
            sequence = row.get("force_sequence")
            if row.get("send_status") != "submitted" or sequence is None or sequence < start_sequence:
                continue
            frame, sync = _frame_and_sync(row, self.force_instance)
            self._dataset.add_frame({**frame, "task": self.task})
            self._recorder.record_sync(frame_count, sync)
            frame_count += 1
            self._update(frame_count=frame_count)
        self.owner.unsubscribe(subscription)
        subscription.check_health()
        self._subscription = None
        reason = reason or "closed"
        # A finish/fault tick only closes frame intake. The supervisor closes
        # this writer after the Owner and its transport have stopped.
        self._update(end_reason=reason)
        self._finish.wait()
        self._update(state="saving")
        if frame_count:
            self._recorder.save_episode(self._dataset, task_info=[self.task])
        else:
            self._recorder.abort_episode(reason)
        return "saved" if frame_count else "empty"

    def _run(self):
        self._update(state="preparing")
        completed_state = None
        try:
            start_sequence = self._open()
            self._ready.set()
            completed_state = self._record(start_sequence)
        except Exception as exc:
            self._error = exc
        finally:
            if self._subscription is not None:
                self.owner.unsubscribe(self._subscription)
                self._subscription = None
            try:
                self._close_outputs()
            except Exception as exc:
                self._error = (
                    exc
                    if self._error is None
                    else ExceptionGroup("RL recorder and cleanup failed", [self._error, exc])
                )
            if self._error is None:
                self._update(state=completed_state)
            else:
                self._update(state="error", error=str(self._error))
            self._ready.set()
