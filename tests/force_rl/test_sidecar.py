"""RL evidence reuses actual Sidecar v2 Raw and Sync transactions."""

import json
import time

import pyarrow.parquet as pq
import pytest

from lerobot.datasets.sensor_stream import SensorStreamRecorder
from lerobot.datasets.sensor_window import SensorStreamReader
from lerobot.force_control.fake_hardware import FakeForceSensor, FakePlant
from lerobot.force_control.owner import OwnerSnapshot, OwnerSubscription
from lerobot.force_rl.sidecar import RLSidecarRecorder


class _Owner:
    def subscribe(self, capacity):
        self.subscription = OwnerSubscription(capacity)
        return self.subscription

    def unsubscribe(self, subscription):
        subscription.closed = True

    def publish(self, sensor, tick, *, stage="train", failure_reason=None):
        if self.subscription.closed:
            return
        anchor = time.perf_counter_ns()
        sample = sensor.read_latest_before(anchor)
        row = {
            "tick_start_ns": anchor - 1000,
            "decision_anchor_ns": anchor,
            "q_measured_deg": 2.5,
            "q_sent_deg": 3.5,
            "send_status": "submitted",
            "force_valid": True,
            "force_left_N": sample.values["left.normal_force"],
            "force_right_N": sample.values["right.normal_force"],
            "force_sequence": sample.sequence,
            "force_timestamp_ns": sample.timestamp_ns,
            "force_arrival_timestamp_ns": sample.arrival_timestamp_ns,
            "force_hardware_sequence": sample.hardware_sequence,
            "force_status": sample.status,
            "failure_reason": failure_reason,
            "rl": {"requested_stage": stage},
        }
        self.subscription.queue.put_nowait(OwnerSnapshot(row, None, (), 0, "TEACHER", tick))


@pytest.mark.parametrize("failure_reason", [None, "invalid_joint_feedback"])
def test_close_commits_camera_free_dataset_after_owner_shutdown(tmp_path, monkeypatch, failure_reason):
    """Keep the valid prefix at finish/fault and defer its commit until close."""
    owner = _Owner()
    sensor = FakeForceSensor(FakePlant(position_deg=3), sample_rate_hz=400)
    root = tmp_path / "evidence"
    writer = RLSidecarRecorder(root, sensor, owner, force_instance="gripper_force")
    save_episode = SensorStreamRecorder.save_episode
    owner_stopped = False

    def save_after_stop(recorder, *args, **kwargs):
        assert owner_stopped
        return save_episode(recorder, *args, **kwargs)

    monkeypatch.setattr(SensorStreamRecorder, "save_episode", save_after_stop)
    sensor.connect()
    try:
        writer.start(timeout_s=10)
        # Recorder readiness and Sync both need a sample inside its own subscription boundary.
        time.sleep(0.03)
        for tick in range(3):
            owner.publish(sensor, tick)
            time.sleep(0.02)
        stage = "train" if failure_reason else "finished"
        owner.publish(sensor, 3, stage=stage, failure_reason=failure_reason)
        deadline = time.monotonic() + 10
        while "end_reason" not in writer.status and time.monotonic() < deadline:
            time.sleep(0.02)
        assert writer.status["state"] == "recording", writer.status
        assert sensor.is_connected
        assert writer.status["frame_count"] == 3
        assert writer.status["end_reason"] == (failure_reason or "finished")
    finally:
        owner_stopped = True
        try:
            writer.close(timeout_s=10)
        finally:
            sensor.disconnect()

    assert writer.status["state"] == "saved", writer.status
    assert not writer.has_resources
    assert sensor.subscriber_count == 0
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    assert info["features"]["observation.state"]["names"] == ["gripper.pos"]
    assert info["features"]["observation.tactile"]["shape"] == [2]
    reader = SensorStreamReader(root, episode_index=0, verify="full")
    raw = {row["sequence"]: row for row in reader.read_raw(instance="gripper_force")}
    main_rows = pq.read_table(next((root / "data").rglob("*.parquet"))).to_pylist()
    assert len(raw) > len(main_rows) == 3
    for sync, row in zip(reader.read_sync(), main_rows, strict=True):
        ref = sync["sensors"]["gripper_force"]
        assert ref["arrival_timestamp_ns"] <= sync["frame_anchor_ns"]
        sample = raw[ref["sequence"]]
        assert ref["timestamp_ns"] == sample["timestamp_ns"]
        assert row["observation.tactile"] == list(sample["values"].values())
        assert row["observation.state"] == 2.5
        assert row["action"] == 3.5
