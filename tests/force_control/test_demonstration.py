"""Unified demonstration evidence, bounded handoff and recording lifecycle regressions."""

import copy
import json
import queue
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from lerobot.force_control import demonstration as demo
from lerobot.force_control.fake_hardware import FakePlant
from lerobot.force_control.hardware_types import JointFeedback, JointSnapshot
from lerobot.force_control.owner import OwnerService, OwnerSnapshot, OwnerSubscription
from lerobot.force_control.types import HANDOFF_CONTRACT
from lerobot.utils.import_utils import _av_available, _datasets_available
from tests.force_control.hardware_helpers import ManualSensor

_RECORDING_AVAILABLE = _av_available and _datasets_available
requires_recording = pytest.mark.skipif(
    not _RECORDING_AVAILABLE, reason="Asynchronous recording requires lerobot[dataset]"
)


def record_config(tmp_path, **changes):
    return demo.TeacherRecordConfig(
        root=str(tmp_path / "dataset"),
        task="抓取并放下",
        fps=50,
        h264_encoder="software",
        camera_configs={"front": {"index_or_path": 0, "fps": 50, "width": 16, "height": 16}},
        **changes,
    )


def snapshot(tick=0, *, anchor=1_000_000_000, sequence=1):
    joints = JointSnapshot(
        tuple(
            JointFeedback(name, index + 0.25, True, anchor - 1000, tick + 1, 1000, "fake")
            for index, name in enumerate(demo.JOINT_NAMES)
        ),
        anchor - 100,
        anchor,
    )
    receipts = [
        {
            "name": name,
            "candidate_deg": 100 + index,
            "clipped_deg": index + 0.5,
            "submitted_deg": index + 0.5,
            "status": "success",
            "send_start_ns": anchor + 10,
            "send_end_ns": anchor + 20,
            "hardware_ack": "unknown",
            "error": None,
        }
        for index, name in enumerate(demo.JOINT_NAMES)
    ]
    row = {
        "tick_id": tick,
        "tick_start_ns": anchor - 2000,
        "decision_anchor_ns": anchor,
        "epoch": 0,
        "phase": "FOLLOW",
        "phase_at_tick_start": "FOLLOW",
        "send_status": "submitted",
        "feedback_valid": True,
        "force_valid": True,
        "force_sequence": sequence,
        "force_timestamp_ns": anchor - 500,
        "force_arrival_timestamp_ns": anchor - 200,
        "force_max_age_ms": 100,
        "joint_feedback_max_age_ms": 100,
        "force_left_N": 0.5,
        "force_right_N": 0.75,
        "force_target_effective_N": 2.0,
        "send_start_ns": anchor + 10,
        "send_end_ns": anchor + 20,
        "per_joint_results": receipts,
        "joint_snapshot": asdict(joints),
        "q_candidate_deg": 206.0,
        "arm_intent": {f"{name}.pos": 100 + index for index, name in enumerate(demo.JOINT_NAMES)},
        "submitted_action": {f"{item['name']}.pos": item["submitted_deg"] for item in receipts},
        "label_valid": False,
        "action_label_valid": True,
        "capture_stage": "approach",
        "failure_reason": None,
    }
    return OwnerSnapshot(
        row, joints, tuple((item["name"], item["submitted_deg"]) for item in receipts), 0, "TEACHER", tick
    )


def camera_buffer(anchor=1_000_000_000):
    buffer = demo.CausalCameraBuffer(4)
    buffer.publish(np.full((16, 16, 3), 37, dtype=np.uint8), anchor - 100, anchor - 50)
    return buffer


def test_stale_camera_error_identifies_role_tick_and_original_capture_age(tmp_path):
    completed = snapshot()
    anchor = completed.row["decision_anchor_ns"]
    buffer = demo.CausalCameraBuffer(4)
    buffer.publish(np.zeros((16, 16, 3), dtype=np.uint8), anchor - 101_000_000, anchor - 100_000_000)
    with pytest.raises(TimeoutError) as error:
        demo.completed_tick_frame(completed, {"front": buffer}, record_config(tmp_path), frame_index=6)
    detail = str(error.value)
    assert "Camera 'front'" in detail and f"tick_id={completed.tick_id}" in detail
    assert "frame_index=6" in detail and "consume_lag_ms=" in detail
    diagnostics = json.loads(detail[detail.index("{") :])
    assert diagnostics["latest_age_ms"] == 101 and diagnostics["max_age_ms"] == 100
    assert diagnostics["total_published"] == 1


def test_frame_uses_submitted_clipped_action_and_same_tick_force(tmp_path):
    completed = snapshot()
    completed.row.update(force_hardware_sequence=47, force_status="driver_calibrated")
    frame, capture, evidence = demo.completed_tick_frame(
        completed, {"front": camera_buffer()}, record_config(tmp_path), frame_index=4
    )
    np.testing.assert_array_equal(frame["action"], np.arange(7, dtype=np.float32) + 0.5)
    np.testing.assert_array_equal(frame["observation.state"], np.arange(7, dtype=np.float32) + 0.25)
    np.testing.assert_array_equal(frame["observation.tactile"], [0.5, 0.75])
    assert "sensor_windows" not in frame
    assert evidence["frame_index"] == 4 and evidence["control_tick_id"] == completed.tick_id
    assert capture["sensors"]["gripper_force"]["sequence"] == completed.row["force_sequence"]
    assert capture["sensors"]["gripper_force"]["hardware_sequence"] == 47
    assert capture["sensors"]["gripper_force"]["status"] == "driver_calibrated"
    assert evidence["action_deg"] != list(completed.row["arm_intent"].values())


def test_cached_reuse_and_soft_overrun_preserve_frozen_frame_and_evidence(tmp_path):
    completed = snapshot()
    completed.row.update(
        command_feedback_mode="cached",
        soft_deadline_miss=True,
        soft_deadline_streak=1,
        feedback_reused=dict.fromkeys(demo.JOINT_NAMES, True),
        feedback_reuse_counts=dict.fromkeys(demo.JOINT_NAMES, 2),
    )
    frame, _, evidence = demo.completed_tick_frame(
        completed, {"front": camera_buffer()}, record_config(tmp_path)
    )
    assert evidence["soft_deadline_miss"] and evidence["soft_deadline_streak"] == 1
    assert all(evidence["feedback_reused"].values())
    assert evidence["joint_feedback"] == [asdict(j) for j in completed.joint_snapshot.joints]
    np.testing.assert_array_equal(frame["observation.state"], np.arange(7) + 0.25)


@pytest.mark.parametrize(
    "old_mode,new_mode,compatible",
    [
        (None, "cached", False),
        ("cached", "cached", True),
        ("cached", "sequential", False),
        ("sequential", "cached", False),
        (None, "sequential", True),
    ],
)
def test_resume_requires_matching_communication_policy(
    stub_recording, tmp_path, old_mode, new_mode, compatible
):
    from lerobot.force_control.capture_contract import capture_contract

    controller = stub_recording[0]
    root = tmp_path / "policy_root"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({"total_episodes": 0}), encoding="utf-8")
    old = {"mode": old_mode, "period_ns": 20_000_000} if old_mode else None
    (root / "meta/teacher_capture.json").write_text(json.dumps(capture_contract(old)), encoding="utf-8")
    controller.provenance["communication_policy"] = {"mode": new_mode, "period_ns": 20_000_000}
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    if compatible:
        controller._check_resume(root)
    else:
        with pytest.raises(ValueError, match="capture version"):
            controller._check_resume(root)
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "field",
    [
        "period_ns",
        "hard_deadline_ns",
        "consecutive_soft_deadline_limit",
        "command_tx_gap_us",
        "force_max_age_ms",
    ],
)
def test_cached_resume_rejects_changed_timing_policy_without_modifying_root(stub_recording, tmp_path, field):
    from lerobot.force_control.capture_contract import capture_contract

    controller = stub_recording[0]
    root = tmp_path / "timing_policy_root"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({"total_episodes": 0}), encoding="utf-8")
    policy = {
        "mode": "cached",
        "period_ns": 20_000_000,
        "hard_deadline_ns": 40_000_000,
        "consecutive_soft_deadline_limit": 3,
        "command_tx_gap_us": 1000,
        "force_max_age_ms": 50,
    }
    (root / "meta/teacher_capture.json").write_text(json.dumps(capture_contract(policy)), encoding="utf-8")
    controller.provenance["communication_policy"] = {
        **policy,
        field: 120 if field == "command_tx_gap_us" else policy[field] + 1,
    }
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="capture version") as error:
        controller._check_resume(root)
    if field == "command_tx_gap_us":
        assert "existing 1000 us, requested 120 us" in str(error.value)
        assert "--command-tx-gap-us 1000" in str(error.value)
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "failure", ["future_force", "late_force", "stale_force", "stale_joint", "missing_joint", "unknown_send"]
)
def test_frame_rejects_noncausal_stale_or_unknown_evidence(tmp_path, failure):
    completed = snapshot()
    if failure == "future_force":
        completed.row["force_timestamp_ns"] = completed.row["decision_anchor_ns"] + 1
    elif failure == "late_force":
        completed.row["force_arrival_timestamp_ns"] = completed.row["decision_anchor_ns"] + 1
    elif failure == "stale_force":
        completed.row["force_timestamp_ns"] -= 101_000_000
    elif failure == "stale_joint":
        first, *rest = completed.joint_snapshot.joints
        completed = replace(
            completed,
            joint_snapshot=replace(
                completed.joint_snapshot, joints=(replace(first, receive_timestamp_ns=1), *rest)
            ),
        )
    elif failure == "missing_joint":
        completed = replace(
            completed,
            joint_snapshot=replace(completed.joint_snapshot, joints=completed.joint_snapshot.joints[:-1]),
        )
    else:
        completed.row["per_joint_results"][2]["status"] = "unknown"
    with pytest.raises(ValueError):
        demo.completed_tick_frame(completed, {"front": camera_buffer()}, record_config(tmp_path))


def test_camera_history_is_bounded_and_rejects_late_future_and_stale_frames():
    buffer = demo.CausalCameraBuffer(2)
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    buffer.publish(image, 100, 120)
    buffer.publish(image + 1, 150, 250)
    buffer.publish(image + 2, 300, 310)
    assert len(buffer._frames) == 2
    with pytest.raises(TimeoutError):
        buffer.select(200, 1)
    assert buffer.select(260, 1).timestamp_ns == 150
    with pytest.raises(TimeoutError):
        buffer.select(2_000_000, 1)


@pytest.mark.parametrize("duplicate", ["joint", "receipt"])
def test_frame_rejects_duplicate_joint_or_submission_entries(tmp_path, duplicate):
    completed = snapshot()
    if duplicate == "joint":
        completed = replace(
            completed,
            joint_snapshot=replace(
                completed.joint_snapshot,
                joints=(*completed.joint_snapshot.joints, completed.joint_snapshot.joints[0]),
            ),
        )
    else:
        completed.row["per_joint_results"].append(copy.deepcopy(completed.row["per_joint_results"][0]))
    with pytest.raises(ValueError):
        demo.completed_tick_frame(completed, {"front": camera_buffer()}, record_config(tmp_path))


@pytest.mark.parametrize("cameras", [{}, {"unexpected": camera_buffer()}])
def test_frame_requires_every_configured_camera(tmp_path, cameras):
    with pytest.raises(ValueError, match="camera"):
        demo.completed_tick_frame(snapshot(), cameras, record_config(tmp_path))


def test_owner_subscription_overflow_does_not_block_or_corrupt_owner():
    completed = snapshot()
    runtime = SimpleNamespace(
        latest_joint_snapshot=completed.joint_snapshot,
        last_submitted=dict(completed.last_submitted),
        epoch=0,
        mode="TEACHER",
    )
    owner = OwnerService(runtime)
    first, second = owner.subscribe(1), owner.subscribe(2)
    owner._publish(completed.row)
    first.get().row["per_joint_results"][0]["submitted_deg"] = -999
    assert owner.snapshot().row["per_joint_results"][0]["submitted_deg"] == 0.5
    assert second.get().row["per_joint_results"][0]["submitted_deg"] == 0.5
    owner._publish(completed.row)
    owner._publish(completed.row)
    with pytest.raises(RuntimeError, match="overflow"):
        first.check_health()
    assert owner.snapshot().tick_id == completed.tick_id
    owner.unsubscribe(first)
    assert first.closed


class StubOwner:
    """A cache/subscription source with trap motor operations."""

    def __init__(self):
        self.runtime = SimpleNamespace(config=SimpleNamespace(joint_names=demo.JOINT_NAMES, control_hz=50))
        self.is_running = True
        self.subscriptions = []
        self.post = Mock(side_effect=AssertionError("recording must not issue motion commands"))
        self.stop = Mock(side_effect=AssertionError("recording must not stop motor ownership"))

    def subscribe(self, capacity):
        item = OwnerSubscription(capacity)
        self.subscriptions.append(item)
        return item

    def unsubscribe(self, item):
        self.subscriptions.remove(item)
        item.closed = True

    def emit(self, item):
        for subscription in self.subscriptions:
            try:
                subscription.queue.put_nowait(copy.deepcopy(item))
            except queue.Full:
                subscription.error = "Completed control-tick queue overflow; demonstration is incomplete"


class StubCameras:
    def __init__(self, config):
        self.buffers = {name: demo.CausalCameraBuffer() for name in config.camera_configs}
        self.closed = False

    def start(self):
        pass

    def check_health(self):
        pass

    def close(self):
        self.closed = True


class StubDataset:
    @classmethod
    def create(cls, **kwargs):
        instance = cls()
        instance.root = Path(kwargs["root"])
        instance.root.mkdir(parents=True)
        instance.features, instance.fps = kwargs["features"], kwargs["fps"]
        instance.meta = SimpleNamespace(total_episodes=0)
        instance.frames = []
        instance.finalized = False
        return instance

    def prepare_episode_recording(self, **kwargs):
        pass

    def add_frame(self, frame):
        self.frames.append(frame)

    def clear_episode_buffer(self):
        self.frames.clear()

    def finalize(self):
        self.finalized = True


class StubRecorder:
    def __init__(self, root, sensors):
        self.active = False
        self._transaction = None
        self._subscriptions = {name: SimpleNamespace(start_sequence=0) for name in sensors}
        self.closed = False

    @property
    def is_active(self):
        return self.active

    def start_episode(self, *args, **kwargs):
        self.active = True

    def wait_until_ready(self):
        pass

    def check_health(self):
        pass

    def record_sync(self, *args):
        pass

    def prepare_episode(self, **kwargs):
        self.active = False

    def commit_prepared(self, dataset):
        dataset.meta.total_episodes += 1
        dataset.clear_episode_buffer()

    def abort_episode(self, reason):
        self.active = False

    def abort_prepared(self, reason):
        self._transaction = None

    def close(self):
        self.closed = True


def wait_status(controller, predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = controller.status()
        if predicate(status):
            return status
        if status["state"] == "error":
            pytest.fail(f"Recorder failed: {status}")
        time.sleep(0.005)
    pytest.fail(f"Recorder did not reach expected state: {controller.status()}")


def wait_error_cleanup(controller, timeout=5):
    """Error publication precedes asynchronous abort and final evidence writes."""
    wait_status(controller, lambda status: status["state"] == "error", timeout=timeout)
    deadline = time.monotonic() + timeout
    while controller._uid is not None and not controller._cleanup_pending:
        if time.monotonic() >= deadline:
            pytest.fail("Recorder error cleanup did not finish or retain its dependencies")
        time.sleep(0.005)
    return controller.status()


def publish_frame(controller, owner, tick=0, *, anchor=1_000_000_000, sample=None, control_fields=None):
    completed = snapshot(tick, anchor=anchor, sequence=tick + 1)
    if control_fields is not None:
        completed.row.update(control_fields)
    if sample is not None:
        completed.row.update(
            force_sequence=sample.sequence,
            force_timestamp_ns=sample.timestamp_ns,
            force_arrival_timestamp_ns=sample.arrival_timestamp_ns,
            force_left_N=sample.values["left.normal_force"],
            force_right_N=sample.values["right.normal_force"],
        )
    for buffer in controller._cameras.buffers.values():
        buffer.publish(np.full((16, 16, 3), 40 + tick, np.uint8), anchor - 100, anchor - 50)
    owner.emit(completed)
    return completed


@pytest.fixture
def stub_recording(tmp_path, monkeypatch):
    if not _RECORDING_AVAILABLE:
        pytest.skip("Asynchronous recording requires lerobot[dataset]")
    from lerobot.force_control import demonstration_validation

    monkeypatch.setattr(
        demonstration_validation, "validate_demonstration", lambda *a, **k: {"valid": True, "errors": []}
    )
    owner = StubOwner()
    controller = demo.DemonstrationController(
        owner,
        object(),
        camera_factory=StubCameras,
        dataset_factory=StubDataset,
        recorder_factory=StubRecorder,
    )
    config = record_config(tmp_path)
    yield controller, owner, config
    controller.close()


def begin(stub):
    controller, _, config = stub
    controller.submit("record_start", {"config": asdict(config)})
    return wait_status(controller, lambda status: status["state"] == "recording")


def test_cleanup_retry_preserves_initiating_recording_failure():
    controller = object.__new__(demo.DemonstrationController)
    controller._uid = "failed-episode"
    controller._frame_count = 0
    controller._cleanup_pending = True
    controller._subscription = controller._recorder = controller._dataset = None
    controller.status = lambda: {"state": "error", "error": "Original camera freshness failure"}
    controller._close_files = lambda: None
    persisted = []
    controller._write_manifest = lambda **fields: persisted.append(fields)
    controller._update = lambda **fields: None
    controller._abort("Session stopped or interrupted", status="interrupted")
    assert persisted == [{"complete": False, "status": "error", "error": "Original camera freshness failure"}]


def test_preparation_creates_no_episode_and_reuses_resources_when_recording_starts(stub_recording):
    controller, owner, config = stub_recording
    owner.is_running = owner.has_resources = False
    controller.prepare_before_control(config)
    dataset, cameras, recorder = controller._dataset, controller._cameras, controller._recorder
    assert controller.status()["state"] == "ready"
    assert controller._uid is None and not owner.subscriptions and not recorder.is_active
    assert not dataset.frames and dataset.meta.total_episodes == 0
    owner.is_running = owner.has_resources = True
    begin(stub_recording)
    assert controller._dataset is dataset and controller._cameras is cameras
    assert controller._recorder is recorder and recorder.is_active
    owner.post.assert_not_called()


@pytest.mark.parametrize("running, opened", [(True, False), (False, True), (True, True)])
def test_preparation_rejects_started_motor_owner(stub_recording, running, opened):
    controller, owner, config = stub_recording
    owner.is_running, owner.has_resources = running, opened
    with pytest.raises(RuntimeError, match="unopened motor owner"):
        controller.prepare_before_control(config)
    assert controller._dataset is None and controller._cameras is None
    owner.post.assert_not_called()


def test_manual_finish_saves_without_release_or_other_motor_commands(stub_recording):
    controller, owner, config = stub_recording
    begin(stub_recording)
    publish_frame(controller, owner)
    wait_status(controller, lambda status: status["frame_count"] == 1)
    controller.submit("record_finish", {"task_result": "success"})
    status = wait_status(controller, lambda status: status["state"] == "saved")
    assert status["file_complete"] and status["successful_episode_count"] == 1
    assert not status["normal_release_completed"]
    owner.post.assert_not_called()
    owner.stop.assert_not_called()
    metadata = json.loads(
        next((Path(config.root) / "meta/teacher_episodes").glob("*.json")).read_text(encoding="utf-8")
    )
    assert metadata["complete"] and metadata["task_result"] == "success"


def test_next_writer_failure_preserves_verified_episode(stub_recording, monkeypatch):
    controller, owner, config = stub_recording
    uid = begin(stub_recording)["episode_uid"]
    publish_frame(controller, owner)
    wait_status(controller, lambda status: status["frame_count"] == 1)
    monkeypatch.setattr(controller, "_recorder_factory", Mock(side_effect=OSError("reopen failed")))
    digest = Mock(wraps=demo._digest)
    monkeypatch.setattr(demo, "_digest", digest)
    controller.submit("record_finish", {"task_result": "success"})
    status = wait_error_cleanup(controller)
    assert status["file_complete"] and status["episode_count"] == 1 and "reopen failed" in status["error"]
    assert digest.call_count == 2  # Each sealed JSONL is hashed once by the writer.
    marker = Path(config.root) / "meta/teacher_episodes" / f"{uid}.json"
    assert json.loads(marker.read_text(encoding="utf-8"))["complete"]


def test_saved_state_waits_for_next_capture_preparation(stub_recording, monkeypatch):
    controller, owner, _ = stub_recording
    preparing, ready = threading.Event(), threading.Event()

    def prewarm():
        assert controller._dataset.meta.total_episodes == 1
        preparing.set()
        assert ready.wait(3)

    monkeypatch.setattr(controller, "_prepare_next_capture", prewarm)
    begin(stub_recording)
    publish_frame(controller, owner)
    wait_status(controller, lambda status: status["frame_count"] == 1)
    controller.submit("record_finish", {"task_result": "success"})
    try:
        assert preparing.wait(3)
        assert controller.status()["state"] == "saving"
        assert not controller.status()["file_complete"]
    finally:
        ready.set()
    assert wait_status(controller, lambda status: status["state"] == "saved")["file_complete"]
    owner.post.assert_not_called()


@pytest.mark.parametrize("full", [False, True])
def test_save_video_mode_keeps_completion_and_records_actual_check(stub_recording, monkeypatch, full):
    from lerobot.force_control import demonstration_validation

    validate = Mock(return_value={"valid": True, "errors": []})
    monkeypatch.setattr(demonstration_validation, "validate_demonstration", validate)
    controller, owner, config = stub_recording
    config = replace(config, verify_video_on_save=full)
    begin((controller, owner, config))
    publish_frame(controller, owner)
    wait_status(controller, lambda status: status["frame_count"] == 1)
    controller.submit("record_finish", {"task_result": "success"})
    status = wait_status(controller, lambda status: status["state"] == "saved")
    metadata = json.loads(
        next((Path(config.root) / "meta/teacher_episodes").glob("*.json")).read_text(encoding="utf-8")
    )
    expected = "passed" if full else "not_run"
    assert validate.call_args.kwargs["verify_video"] is full
    assert validate.call_args.kwargs["require_complete"] is False
    assert metadata["complete"] and metadata["video_verification"] == expected
    assert status["file_complete"] and status["video_verification"] == expected
    assert set(status["save_timings"]) == {
        "drain_seconds",
        "transaction_seconds",
        "non_video_seconds",
        "video_decode_seconds",
        "total_seconds",
    }
    assert all(value >= 0 for value in status["save_timings"].values())
    assert status["successful_episode_count"] == 1


def test_resume_validates_existing_episodes_without_video_decode(stub_recording, tmp_path, monkeypatch):
    from lerobot.force_control import demonstration_validation
    from lerobot.force_control.capture_contract import capture_contract

    controller = stub_recording[0]
    root = tmp_path / "resume"
    episode_dir = root / "meta/teacher_episodes"
    episode_dir.mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({"total_episodes": 1}))
    (root / "meta/teacher_capture.json").write_text(json.dumps(capture_contract()))
    (episode_dir / "episode.json").write_text(
        json.dumps({"complete": True, "episode_index": 0, "task_result": "success"})
    )
    validate = Mock(return_value={"valid": True, "errors": []})
    monkeypatch.setattr(demonstration_validation, "validate_demonstration", validate)
    controller._check_resume(root)
    assert validate.call_args.kwargs["verify_video"] is False
    assert controller.status()["successful_episode_count"] == 1


def test_save_video_config_requires_boolean(tmp_path):
    assert record_config(tmp_path).verify_video_on_save is False
    with pytest.raises(ValueError, match="verify_video_on_save"):
        record_config(tmp_path, verify_video_on_save="false").validate()


@pytest.mark.parametrize("full", [False, True])
def test_failed_save_validation_withholds_completion(stub_recording, monkeypatch, full):
    from lerobot.force_control import demonstration_validation

    validate = Mock(return_value={"valid": False, "errors": ["injected verification failure"]})
    monkeypatch.setattr(demonstration_validation, "validate_demonstration", validate)
    controller, owner, config = stub_recording
    config = replace(config, verify_video_on_save=full)
    uid = begin((controller, owner, config))["episode_uid"]
    publish_frame(controller, owner)
    wait_status(controller, lambda status: status["frame_count"] == 1)
    controller.submit("record_finish", {"task_result": "success"})
    status = wait_error_cleanup(controller)
    metadata = json.loads(
        (Path(config.root) / "meta/teacher_episodes" / f"{uid}.json").read_text(encoding="utf-8")
    )
    assert not status["file_complete"] and not metadata["complete"]
    assert "injected verification failure" in status["error"]


def test_every_submitted_tick_is_kept_despite_early_or_late_intervals(stub_recording):
    controller, owner, config = stub_recording
    begin(stub_recording)
    for tick, offset in enumerate((0, 19_000_000, 40_000_000, 81_000_000)):
        publish_frame(controller, owner, tick, anchor=1_000_000_000 + offset)
        wait_status(controller, lambda status, count=tick + 1: status["frame_count"] == count)
    controller.submit("record_finish", {"task_result": "unknown"})
    saved = wait_status(controller, lambda status: status["state"] == "saved")
    metadata = json.loads(
        (Path(config.root) / "meta/teacher_episodes" / f"{saved['episode_uid']}.json").read_text(
            encoding="utf-8"
        )
    )
    assert metadata["frame_count"] == 4 and metadata["complete"]
    assert metadata["timing"]["intervals_over_30ms"] == 1
    assert metadata["task_result"] == "unknown"


def test_discard_and_rerecord_uses_new_uid_without_committing_discard(stub_recording):
    controller, owner, config = stub_recording
    initial = begin(stub_recording)["episode_uid"]
    publish_frame(controller, owner)
    wait_status(controller, lambda status: status["frame_count"] == 1)
    controller.submit("record_discard", {"rerecord": True})
    current = wait_status(
        controller, lambda status: status["state"] == "recording" and status["episode_uid"] != initial
    )
    assert current["episode_count"] == 0 and current["frame_count"] == 0
    metadata = json.loads(
        (Path(config.root) / "meta/teacher_episodes" / f"{initial}.json").read_text(encoding="utf-8")
    )
    assert not metadata["complete"] and metadata["status"] == "discarded"
    publish_frame(controller, owner, tick=3, anchor=1_040_000_000)
    wait_status(controller, lambda status: status["frame_count"] == 1)
    controller.submit("record_finish")
    wait_status(controller, lambda status: status["state"] == "saved")
    assert controller._dataset.meta.total_episodes == 1


def test_stop_marks_active_demonstration_interrupted(stub_recording):
    controller, owner, config = stub_recording
    uid = begin(stub_recording)["episode_uid"]
    publish_frame(controller, owner)
    wait_status(controller, lambda status: status["frame_count"] == 1)
    dataset = controller._dataset
    controller.close()
    metadata = json.loads(
        (Path(config.root) / "meta/teacher_episodes" / f"{uid}.json").read_text(encoding="utf-8")
    )
    assert not metadata["complete"] and metadata["status"] == "interrupted"
    assert not owner.subscriptions and dataset.meta.total_episodes == 0


def test_writer_failure_preserves_incomplete_evidence(stub_recording, monkeypatch):
    controller, owner, config = stub_recording
    uid = begin(stub_recording)["episode_uid"]
    monkeypatch.setattr(controller._dataset, "add_frame", Mock(side_effect=OSError("disk full")))
    publish_frame(controller, owner)
    status = wait_error_cleanup(controller)
    assert "disk full" in status["error"] and not status["file_complete"]
    metadata = json.loads(
        (Path(config.root) / "meta/teacher_episodes" / f"{uid}.json").read_text(encoding="utf-8")
    )
    assert not metadata["complete"] and metadata["status"] == "error"
    assert metadata["files"]["control"]["rows"] == 1
    assert not owner.subscriptions


def test_resume_refuses_main_episodes_without_teacher_attachments(stub_recording, tmp_path):
    controller = stub_recording[0]
    root = tmp_path / "orphaned"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({"total_episodes": 1}), encoding="utf-8")
    from lerobot.force_control.capture_contract import capture_contract

    (root / "meta/teacher_capture.json").write_text(json.dumps(capture_contract()), encoding="utf-8")
    with pytest.raises(ValueError, match="lack complete Teacher"):
        controller._check_resume(root)


def test_owner_fault_row_is_retained_and_recording_cannot_be_complete(stub_recording, monkeypatch):
    controller, owner, config = stub_recording
    uid = begin(stub_recording)["episode_uid"]
    publish_frame(controller, owner)
    wait_status(controller, lambda status: status["frame_count"] == 1)
    failed = snapshot(1, anchor=1_010_000_000)
    failed.row.update(phase="FAULT", send_status="unknown", failure_reason="stale_force")
    release_cleanup = threading.Event()
    abort = controller._abort

    def delayed_abort(*args, **kwargs):
        assert release_cleanup.wait(5), "Test did not release cleanup"
        return abort(*args, **kwargs)

    monkeypatch.setattr(controller, "_abort", delayed_abort)
    owner.emit(failed)
    try:
        early = wait_status(controller, lambda status: status["state"] == "error")
        assert "stale_force" in early["error"] and not early["file_complete"]
        assert controller._uid == uid
    finally:
        release_cleanup.set()
    wait_error_cleanup(controller)
    root = Path(config.root)
    rows = [
        json.loads(line)
        for line in (root / "teacher" / uid / "control.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 2 and rows[-1]["failure_reason"] == "stale_force"
    metadata = json.loads((root / "meta/teacher_episodes" / f"{uid}.json").read_text(encoding="utf-8"))
    assert not metadata["complete"] and metadata["frame_count"] == 1


def test_save_waits_for_communication_tail_and_retains_epoch_changing_fault(stub_recording):
    controller, owner, config = stub_recording
    uid = begin(stub_recording)["episode_uid"]
    publish_frame(controller, owner)
    wait_status(controller, lambda status: status["frame_count"] == 1)

    def freeze(subscription):
        failed = replace(snapshot(1, anchor=1_010_000_000), epoch=1)
        failed.row.update(
            phase="FAULT",
            communication_only=True,
            send_status="none",
            failure_reason="intertick_io: missing seven-axis feedback",
        )
        subscription.queue.put_nowait(failed)
        owner.unsubscribe(subscription)

    owner.freeze_subscription = freeze
    with pytest.raises(RuntimeError, match="epoch changed"):
        controller._freeze_and_drain()
    controller._control_file.flush()
    rows = [
        json.loads(line)
        for line in (Path(config.root) / "teacher" / uid / "control.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert rows[-1]["communication_only"] and "missing seven-axis" in rows[-1]["failure_reason"]
    assert not controller.status()["file_complete"]


def test_capture_queue_fault_invalidates_episode_and_keeps_queued_rows(stub_recording):
    controller, owner, config = stub_recording
    uid = begin(stub_recording)["episode_uid"]
    subscription = owner.subscriptions[0]
    subscription.queue.put_nowait(snapshot())
    subscription.error = "Completed control-tick queue overflow; demonstration is incomplete"
    status = wait_error_cleanup(controller)
    assert "overflow" in status["error"] and not status["file_complete"]
    metadata = json.loads(
        (Path(config.root) / "meta/teacher_episodes" / f"{uid}.json").read_text(encoding="utf-8")
    )
    assert not metadata["complete"] and metadata["files"]["control"]["rows"] == 1
    assert not owner.subscriptions


@requires_recording
def test_abort_timeout_retains_active_dataset_and_sensor_dependencies(tmp_path, monkeypatch):
    class RetainedRecorder(StubRecorder):
        allow_cleanup = False

        def abort_episode(self, reason):
            if not self.allow_cleanup:
                raise TimeoutError("injected raw writer drain timeout")
            super().abort_episode(reason)

        def close(self):
            if not self.allow_cleanup:
                raise TimeoutError("injected raw writer remains alive")
            self.abort_episode("close")
            super().close()

    owner = StubOwner()
    controller = demo.DemonstrationController(
        owner,
        object(),
        camera_factory=StubCameras,
        dataset_factory=StubDataset,
        recorder_factory=RetainedRecorder,
    )
    config = record_config(tmp_path)
    try:
        controller.submit("record_start", {"config": asdict(config)})
        wait_status(controller, lambda status: status["state"] == "recording")
        publish_frame(controller, owner)
        wait_status(controller, lambda status: status["frame_count"] == 1)
        dataset, recorder, uid = controller._dataset, controller._recorder, controller._uid
        controller.submit("record_discard", {"rerecord": False})
        wait_error_cleanup(controller)
        assert len(dataset.frames) == 1 and not dataset.finalized
        assert controller._uid == uid and controller._cleanup_pending
        with pytest.raises(RuntimeError, match="resources remain retained"):
            controller.close(timeout_s=1)
        assert controller.has_resources and controller._dataset is dataset
        assert len(dataset.frames) == 1 and not dataset.finalized
        recorder.allow_cleanup = True
        controller.close(timeout_s=1)
        assert dataset.finalized and not controller.has_resources
    finally:
        if controller._recorder is not None:
            controller._recorder.allow_cleanup = True
        controller.close(timeout_s=1)


@pytest.mark.parametrize("kind", ["record_start", "record_outcome"])
def test_invalid_request_does_not_abort_an_active_demonstration(stub_recording, kind):
    controller, owner, config = stub_recording
    uid = begin(stub_recording)["episode_uid"]
    publish_frame(controller, owner)
    wait_status(controller, lambda status: status["frame_count"] == 1)
    value = {"config": asdict(config)} if kind == "record_start" else {"task_result": "invalid"}
    controller.submit(kind, value)
    status = wait_status(controller, lambda status: bool(status.get("request_error")))
    assert status["state"] == "recording" and status["active"] and controller._uid == uid
    assert owner.subscriptions and controller._recorder.is_active
    publish_frame(controller, owner, tick=1, anchor=1_040_000_000)
    wait_status(controller, lambda status: status["frame_count"] == 2)
    controller.submit("record_finish", {"task_result": "success"})
    wait_status(controller, lambda status: status["state"] == "saved")


def test_duplicate_finish_preserves_saved_completion_and_result(stub_recording):
    controller, owner, config = stub_recording
    uid = begin(stub_recording)["episode_uid"]
    publish_frame(controller, owner)
    wait_status(controller, lambda status: status["frame_count"] == 1)
    controller.submit("record_finish", {"task_result": "success"})
    wait_status(controller, lambda status: status["state"] == "saved")
    path = Path(config.root) / "meta/teacher_episodes" / f"{uid}.json"
    original = path.read_bytes()
    controller.submit("record_finish", {"task_result": "failure"})
    status = wait_status(controller, lambda status: bool(status.get("request_error")))
    assert status["state"] == "saved" and status["file_complete"]
    assert status["task_result"] == "success" and status["successful_episode_count"] == 1
    assert path.read_bytes() == original


@pytest.mark.parametrize("dataset_cleanup_fails", [False, True])
@requires_recording
def test_prepare_failure_retains_each_resource_with_unconfirmed_cleanup(tmp_path, dataset_cleanup_fails):
    class Cameras(StubCameras):
        instances = []

        def __init__(self, config):
            super().__init__(config)
            self.allow_cleanup = False
            self.instances.append(self)

        def close(self):
            if not self.allow_cleanup:
                raise RuntimeError("camera disconnect unconfirmed")
            super().close()

    class Dataset(StubDataset):
        instances = []

        @classmethod
        def create(cls, **kwargs):
            result = super().create(**kwargs)
            result.allow_cleanup = not dataset_cleanup_fails
            cls.instances.append(result)
            return result

        def finalize(self):
            if not self.allow_cleanup:
                raise RuntimeError("dataset finalize unconfirmed")
            super().finalize()

    def failing_recorder(*args, **kwargs):
        raise OSError("cannot create Sensor writer")

    controller = demo.DemonstrationController(
        StubOwner(),
        object(),
        camera_factory=Cameras,
        dataset_factory=Dataset,
        recorder_factory=failing_recorder,
    )
    try:
        with pytest.raises(ExceptionGroup, match="preparation and cleanup failed") as captured:
            controller._prepare(record_config(tmp_path))
        assert isinstance(captured.value.exceptions[0], OSError)
        assert "Sensor writer" in str(captured.value.exceptions[0])
        assert any("camera disconnect" in str(error) for error in captured.value.exceptions[1:])
        dataset, cameras = Dataset.instances[0], Cameras.instances[0]
        assert controller._cleanup_pending and controller._cameras is cameras
        assert dataset.finalized is (not dataset_cleanup_fails)
        if dataset_cleanup_fails:
            assert controller._dataset is dataset
        with pytest.raises(RuntimeError, match="resources remain retained"):
            controller.close(timeout_s=1)
        assert controller.has_resources
        dataset.allow_cleanup = cameras.allow_cleanup = True
        controller.close(timeout_s=1)
        assert dataset.finalized and cameras.closed and not controller.has_resources
    finally:
        for instance in Dataset.instances:
            instance.allow_cleanup = True
        for instance in Cameras.instances:
            instance.allow_cleanup = True
        controller.close(timeout_s=1)


@requires_recording
@pytest.mark.parametrize("verify_video_on_save", [False, True])
def test_real_dataset_video_and_sidecar_roundtrip(tmp_path, monkeypatch, verify_video_on_save):
    from lerobot.datasets.sensor_window import SensorStreamReader
    from lerobot.force_control import demonstration_validation

    decode = demonstration_validation._decode_video
    decoded = []

    def count_decode(*args):
        decoded.append(args[0])
        return decode(*args)

    monkeypatch.setattr(demonstration_validation, "_decode_video", count_decode)

    owner = StubOwner()
    sensor = ManualSensor(FakePlant())

    controller = demo.DemonstrationController(owner, sensor, camera_factory=StubCameras)
    config = record_config(tmp_path, verify_video_on_save=verify_video_on_save)
    try:
        controller.submit("record_start", {"config": asdict(config)})
        # Required Sensor startup waits for its first post-subscription sample.
        deadline = time.monotonic() + 10
        while not controller.status()["active"]:
            sensor.publish_once()
            if controller.status()["state"] == "error":
                pytest.fail(str(controller.status()))
            assert time.monotonic() < deadline, controller.status()
            time.sleep(0.005)
        uid = controller.status()["episode_uid"]
        stages = ("pre_contact", "reset", "force_feedback", "force_feedback")
        for tick, stage in enumerate(stages):
            sample = sensor.publish_once()
            anchor = time.perf_counter_ns()
            publish_frame(
                controller,
                owner,
                tick,
                anchor=anchor,
                sample=sample,
                control_fields={
                    "handoff_contract": HANDOFF_CONTRACT,
                    "feedback_stage": stage,
                    "phase_before": "FOLLOW" if tick < 2 else "FORCE_TRACK",
                    "phase": "FOLLOW" if tick == 0 else "FORCE_TRACK",
                    "transition": "FOLLOW->FORCE_TRACK" if stage == "reset" else None,
                    "label_valid": stage == "force_feedback",
                    "capture_stage": ("approach", "contact_transition", "force_control", "force_control")[
                        tick
                    ],
                },
            )
            wait_status(controller, lambda status, expected=tick + 1: status["frame_count"] == expected)
            time.sleep(0.035)
        controller.submit("record_finish", {"task_result": "success"})
        status = wait_status(controller, lambda status: status["state"] == "saved", timeout=20)
        assert status["file_complete"] and status["episode_count"] == 1
        assert len(decoded) == int(verify_video_on_save)
        assert (status["save_timings"]["video_decode_seconds"] > 0) is verify_video_on_save
    finally:
        controller.close()
    report = demonstration_validation.validate_demonstration(config.root, uid)
    assert report["valid"], report["errors"]
    assert report["episodes"][0]["video_decoded"]
    control = Path(config.root) / "teacher" / uid / "control.jsonl"
    rows = [json.loads(line) for line in control.read_text(encoding="utf-8").splitlines()]
    assert [row["feedback_stage"] for row in rows] == list(stages)
    assert all(row["handoff_contract"] == HANDOFF_CONTRACT for row in rows)
    assert [row["label_valid"] for row in rows] == [False, False, True, True]
    assert all(row["action_label_valid"] for row in rows)
    owner.post.assert_not_called()
    owner.stop.assert_not_called()
    reader = SensorStreamReader(config.root, instance="gripper_force", episode_uid=uid, verify="full")
    raw, sync = reader.read_raw(), reader.read_sync()
    assert len(sync) == 4 and len(raw) >= 4
    sequences = {row["sequence"] for row in raw}
    assert all(row["sensors"]["gripper_force"]["sequence"] in sequences for row in sync)
    assert not (Path(config.root) / ".sensor-writer.lock").exists()

    if not verify_video_on_save:
        old_evidence = (control.read_bytes(), control.stat().st_mtime_ns)
        resumed = demo.DemonstrationController(owner, sensor, camera_factory=StubCameras)
        try:
            resumed.submit("record_start", {"config": asdict(replace(config, resume=True))})
            deadline = time.monotonic() + 10
            while not resumed.status()["active"]:
                sensor.publish_once()
                assert resumed.status()["state"] != "error", resumed.status()
                assert time.monotonic() < deadline, resumed.status()
                time.sleep(0.005)
            sample = sensor.publish_once()
            publish_frame(resumed, owner, 4, anchor=time.perf_counter_ns(), sample=sample)
            wait_status(resumed, lambda status: status["frame_count"] == 1)
            resumed.submit("record_finish", {"task_result": "success"})
            status = wait_status(resumed, lambda status: status["state"] == "saved", timeout=20)
            assert status["file_complete"] and status["episode_count"] == 2
        finally:
            resumed.close()
        assert (control.read_bytes(), control.stat().st_mtime_ns) == old_evidence
        owner.post.assert_not_called()
        owner.stop.assert_not_called()


@pytest.mark.parametrize("clipped", ["none", "arm", "gripper"])
def test_dual_action_preserves_controller_candidate_and_policy_output(tmp_path, clipped):
    from lerobot.configs.types import FeatureType
    from lerobot.utils.feature_utils import dataset_to_policy_features

    completed = snapshot()
    completed.row["phase"] = "FORCE_TRACK"
    if clipped != "arm":
        for receipt in completed.row["per_joint_results"]:
            receipt["candidate_deg"] = receipt["submitted_deg"]
    if clipped != "gripper":
        completed.row["q_candidate_deg"] = completed.row["per_joint_results"][-1]["submitted_deg"]
    frame, _, evidence = demo.completed_tick_frame(
        completed, {"front": camera_buffer()}, record_config(tmp_path)
    )
    expected = [r["candidate_deg"] for r in completed.row["per_joint_results"][:-1]]
    expected.append(completed.row["q_candidate_deg"])
    np.testing.assert_array_equal(frame["teacher.action_pre_safety"], expected)
    assert evidence["action_pre_safety_deg"] == expected
    features = {
        key: {"dtype": "float32", "shape": value.shape}
        for key, value in frame.items()
        if isinstance(value, np.ndarray) and value.ndim == 1
    }
    outputs = {k: v for k, v in dataset_to_policy_features(features).items() if v.type == FeatureType.ACTION}
    assert list(outputs) == ["action"]
    assert outputs["action"].shape == (7,)


@pytest.mark.parametrize("joint", ["arm", "gripper"])
@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), True, 1e100])
def test_dual_action_rejects_missing_or_nonfinite_candidate(tmp_path, joint, value):
    completed = snapshot()
    if joint == "gripper":
        completed.row["q_candidate_deg"] = value
    else:
        completed.row["per_joint_results"][0]["candidate_deg"] = value
    with pytest.raises(ValueError, match="pre-safety"):
        demo.completed_tick_frame(completed, {"front": camera_buffer()}, record_config(tmp_path))


def test_dual_action_refuses_v1_resume_without_changes(stub_recording, tmp_path):
    from lerobot.force_control.capture_contract import capture_contract

    root = tmp_path / "legacy"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({"total_episodes": 0}), encoding="utf-8")
    contract = root / "meta/teacher_capture.json"
    contract.write_text(json.dumps(capture_contract(version=1)), encoding="utf-8")
    before = contract.read_bytes(), contract.stat().st_mtime_ns
    with pytest.raises(ValueError, match="capture version"):
        stub_recording[0]._check_resume(root)
    assert before == (contract.read_bytes(), contract.stat().st_mtime_ns)
