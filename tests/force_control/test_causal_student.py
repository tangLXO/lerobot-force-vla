"""Causal history, checkpoint compatibility and owner integration without external I/O."""

import json
import socket
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.force_control.b601_factory import B601HardwareConfig
from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.fake_hardware import FAKE_B601_JOINT_NAMES, FakeGripper, FakePlant
from lerobot.force_control.runtime import ArmIntent, ForceRuntime, RuntimeConfig
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_control.types import HANDOFF_CONTRACT
from lerobot.force_student import data
from lerobot.force_student.causal import (
    CONTRACT,
    FEATURES,
    HISTORY,
    CausalRegressionInference,
    ObservationHistory,
    OwnerObservationContext,
    observation_packet,
    window_digest,
)
from lerobot.force_student.inference import StudentInference, load_inference
from lerobot.force_student.model import ForceStudent
from lerobot.force_student.teleop_contract import TeleopContract, encode_rows
from lerobot.scripts import lerobot_force_teacher as runner
from lerobot.utils.import_utils import _serial_available
from tests.force_control.hardware_helpers import ManualSensor, MemoryTrace
from tests.force_control.helpers import run_config

if _serial_available:
    import serial


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    """Turn accidental serial, network or B601 construction into a test failure."""

    def denied(*args, **kwargs):
        raise AssertionError("Causal integration tests must not access real hardware or network")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(B601HardwareConfig, "make_device", denied)
    if _serial_available:
        monkeypatch.setattr(serial, "Serial", denied)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def checkpoint(tmp_path):
    """Match the independent experiment's regression schema without external files."""
    model = ForceStudent("gru", features=FEATURES)
    normalization = {
        "feature_mean": [0.25] * len(FEATURES),
        "feature_scale": [2.0] * len(FEATURES),
        "action_mean_deg_s": 0.0,
        "action_scale_deg_s": 1.0,
    }
    document = {
        "contract": CONTRACT,
        "model": "regression",
        "state_dict": model.state_dict(),
        "features": list(FEATURES),
        "history": HISTORY,
        "action_unit": "deg/s",
        "positive_direction": "close",
        "normalization": normalization,
    }
    path = tmp_path / "causal.pt"
    torch.save(document, path)
    return path, document


def row(tick, **changes):
    """Supply a complete pre-decision packet, with conspicuous irrelevant outcomes."""
    anchor = 1_000_000_000 + tick * 20_000_000
    return {
        "tick_id": tick,
        "run_uid": "run",
        "epoch": 0,
        "decision_anchor_ns": anchor,
        "dt_control_s": 0.02,
        "force_timestamp_ns": anchor - 1_000_000,
        "force_arrival_timestamp_ns": anchor,
        "feedback_received_ns": anchor,
        "force_valid": True,
        "feedback_valid": True,
        "force_left_N": 1.0,
        "force_right_N": 1.4,
        "force_target_effective_N": 2.0,
        "q_measured_deg": -20.0,
        "q_prev_sent_deg": -21.0,
        "close_sign": -1,
        "contact_force_threshold_N": 0.1,
        "force_max_age_ms": 50,
        "joint_feedback_max_age_ms": 50,
        "calibration_id": "cal",
        "force_metric": "mean_normal",
        "filter_id": "none",
        "profile_id": "profile",
        "controller_id": "ip",
        "mode": "TEACHER",
        "event": None,
        "control_reference_reset_ns": None,
        "phase_before": "FORCE_TRACK",
        "transition": None,
        "contact_alignment_before": False,
        "delta_contact_deg": 0,
        "gripper_action_source": "teacher",
        "phase": "FORCE_TRACK",
        "send_status": "submitted",
        "q_sent_deg": 999,
        "label_valid": False,
        "u_label_deg_s": 999,
        **changes,
    }


CONTEXT = OwnerObservationContext("session", "explicit-test-coordinates", 60_000_000)


def test_causal_owner_attachment_sets_cpu_budget_before_warmup(checkpoint):
    torch.set_num_threads(2)
    attached = []
    runtime = SimpleNamespace(
        trace=SimpleNamespace(run_uid="offline", metadata={}),
    )

    def attach(student, **context):
        runtime.student = student
        attached.append((student, context))

    runtime.set_student = attach
    runner.StudentDeploymentConfig(checkpoint[0], "student", CONTRACT, "test-coordinates", 60).attach(runtime)
    assert torch.get_num_threads() == 1
    assert runtime.trace.metadata["student_cpu_threads"] == 1
    assert len(attached) == 1 and attached[0][0].identity["contract"] == CONTRACT


def observe(history, value, *, context=CONTEXT, policy="policy"):
    return history.observe(observation_packet(value, context, policy))


def test_alignment_role_target_and_contact_changes_keep_bounded_history(checkpoint):
    history = ObservationHistory(checkpoint[1]["normalization"])
    values = []
    for tick in range(25):
        current = row(
            tick,
            phase_before="APPROACH" if tick == 0 else "FORCE_TRACK",
            transition="APPROACH->FORCE_TRACK" if tick == 0 else None,
            contact_alignment_before=tick < 2,
            delta_contact_deg=0.1 if tick < 2 else 0,
            gripper_action_source="transition" if tick < 2 else "student",
            event="target" if tick == 3 else None,
            force_target_effective_N=1 + tick / 10,
            force_left_N=0.0 if tick == 4 else 1.0,
            force_right_N=0.0 if tick == 4 else 1.4,
        )
        window, evidence = observe(history, current)
        values.append([data.observation(current)[data.FEATURES.index(key)] for key in FEATURES])
        assert evidence["count"] == min(tick + 1, HISTORY)
        assert evidence["reset"] == ("start" if tick == 0 else None)
        expected = np.zeros((HISTORY, len(FEATURES)))
        valid = np.zeros(HISTORY, dtype=bool)
        count = min(tick + 1, HISTORY)
        expected[-count:], valid[-count:] = values[-count:], True
        np.testing.assert_array_equal(window, data.normalized_window(expected, valid, history.normalization))
        history.finish(current)
    assert len(history.values) == HISTORY


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"epoch": 2}, "identity_change"),
        ({"run_uid": "other"}, "identity_change"),
        ({"calibration_id": "other"}, "identity_change"),
        ({"close_sign": 1}, "identity_change"),
        ({"profile_id": "other"}, "identity_change"),
        ({"filter_id": "other"}, "identity_change"),
        ({"event": "student_mode"}, "explicit_reference_or_mode_reset"),
        ({"event": "student_episode"}, "explicit_reference_or_mode_reset"),
        ({"control_reference_reset_ns": 1}, "explicit_reference_or_mode_reset"),
        ({"tick_id": 3}, "tick_gap"),
        ({"dt_control_s": 0.061}, "time_discontinuity"),
        (
            {
                "decision_anchor_ns": 1_080_000_000,
                "force_timestamp_ns": 1_079_000_000,
                "force_arrival_timestamp_ns": 1_080_000_000,
                "feedback_received_ns": 1_080_000_000,
            },
            "time_discontinuity",
        ),
        ({"force_timestamp_ns": 998_000_000}, "force_clock_regression"),
        ({"feedback_received_ns": 999_000_000}, "feedback_clock_regression"),
    ],
)
def test_history_boundaries(checkpoint, change, reason):
    history = ObservationHistory(checkpoint[1]["normalization"])
    observe(history, row(0))
    _, evidence = observe(history, row(1, **change))
    assert evidence == {"count": 1, "reset": reason}


@pytest.mark.parametrize("field", ["session_token", "coordinate_token", "max_gap_ns", "policy"])
def test_explicit_context_boundaries(checkpoint, field):
    history = ObservationHistory(checkpoint[1]["normalization"])
    observe(history, row(0))
    context, policy = CONTEXT, "policy"
    if field == "policy":
        policy = "new-policy"
    elif field == "max_gap_ns":
        context = replace(CONTEXT, max_gap_ns=10_000_000)
    else:
        context = replace(CONTEXT, **{field: "new-identity"})
    _, evidence = observe(history, row(1), context=context, policy=policy)
    assert evidence["count"] == 1
    assert evidence["reset"] == ("time_discontinuity" if field == "max_gap_ns" else "identity_change")


@pytest.mark.parametrize(
    "change",
    [
        {"force_valid": False},
        {"feedback_valid": False},
        {"force_left_N": float("nan")},
        {"force_timestamp_ns": 1_020_000_001},
        {"force_arrival_timestamp_ns": 1_020_000_001},
        {"feedback_received_ns": 1_020_000_001},
        {"force_timestamp_ns": 960_000_000},
        {"feedback_received_ns": 960_000_000},
        {"dt_control_s": 0},
        {"mode": "TELEOP"},
        {"phase_before": "FOLLOW"},
    ],
)
def test_invalid_or_outside_domain_drops_history_without_filling(checkpoint, change):
    history = ObservationHistory(checkpoint[1]["normalization"])
    observe(history, row(0))
    window, evidence = observe(history, row(1, **change))
    assert window is None and evidence["count"] == 0
    assert observe(history, row(2))[1]["count"] == 1


def test_current_action_outcomes_cannot_change_observation(checkpoint):
    before = row(0)
    after = before | {
        "phase": "FAULT",
        "phase_after": "DISABLED",
        "send_status": "failed",
        "q_sent_deg": -999,
        "q_candidate_deg": -888,
        "u_label_deg_s": -777,
        "label_valid": True,
        "safety_override": True,
    }
    assert observation_packet(before, CONTEXT, "p") == observation_packet(after, CONTEXT, "p")
    history = ObservationHistory(checkpoint[1]["normalization"])
    window, _ = observe(history, after)
    saved = window.copy()
    history.finish(after)
    np.testing.assert_array_equal(window, saved)
    assert not history.values
    assert observe(history, row(1))[1] == {"count": 1, "reset": "final_fault"}


@pytest.mark.parametrize("outcome", [{"send_status": "failed"}, {"phase": "FOLLOW"}])
def test_post_action_failure_or_exit_affects_only_next_window(checkpoint, outcome):
    history = ObservationHistory(checkpoint[1]["normalization"])
    observe(history, row(0))
    history.finish(row(0, **outcome))
    assert observe(history, row(1))[1] == {"count": 1, "reset": "post_action_failure_or_exit"}


@pytest.mark.parametrize(
    "change",
    [
        {"contract": "future"},
        {"model": "flow"},
        {"history": 19},
        {"history": 20.0},
        {"features": list(reversed(FEATURES))},
        {"action_unit": "rad/s"},
        {"positive_direction": "open"},
    ],
)
def test_checkpoint_semantics_cannot_be_guessed(checkpoint, change):
    path, document = checkpoint
    torch.save(document | change, path)
    with pytest.raises(ValueError, match="contract"):
        load_inference(path, history_contract=CONTRACT)


@pytest.mark.parametrize(
    "key,value",
    [
        ("feature_scale", [0] * len(FEATURES)),
        ("feature_mean", [float("nan")] * len(FEATURES)),
        ("feature_mean", [0]),
        ("action_scale_deg_s", -1),
        ("action_mean_deg_s", float("inf")),
    ],
)
def test_bad_normalization_rejected(checkpoint, key, value):
    path, document = checkpoint
    document["normalization"][key] = value
    torch.save(document, path)
    with pytest.raises(ValueError, match="checkpoint"):
        CausalRegressionInference(path)


def test_explicit_load_entry_and_legacy_checkpoint_are_isolated(checkpoint):
    path, document = checkpoint
    with pytest.raises(ValueError, match="explicit matching"):
        load_inference(path)
    with pytest.raises(ValueError, match="Unknown"):
        load_inference(path, history_contract="auto")
    with pytest.raises(ValueError, match="CPU"):
        load_inference(path, history_contract=CONTRACT, device="cuda")
    assert isinstance(load_inference(path, history_contract=CONTRACT), CausalRegressionInference)
    document.pop("contract")
    document.update(
        version=1,
        model="gru",
        config={"history": 20, "use_absolute_position": False, "use_feedback_age": False},
        features=[*FEATURES, "history_valid"],
        action=data.ACTION,
        epoch=1,
    )
    torch.save(document, path)
    legacy = load_inference(path)
    assert isinstance(legacy, StudentInference)
    assert legacy.step(row(0))["history_count"] == 1
    assert legacy.step(row(1, gripper_action_source="student"))["history_count"] == 1
    with pytest.raises(ValueError, match="contract"):
        load_inference(path, history_contract=CONTRACT)


class Clock:
    def __init__(self):
        self.now = 10_000_000_000

    def __call__(self):
        return self.now


@pytest.fixture
def student_mode(request):
    return getattr(request, "param", "shadow")


@pytest.fixture
def rig(checkpoint, request, student_mode):
    runtime, sensor, clock = make_rig(checkpoint[0], student_mode, getattr(request, "param", ("gripper",)))
    yield runtime, sensor, clock
    if runtime._started:
        runtime.close()


def make_rig(checkpoint, student_mode, joint_names):
    clock = Clock()
    plant = FakePlant(response_time_s=0)
    sensor, device, trace = ManualSensor(plant), FakeGripper(plant, clock=clock), MemoryTrace()
    trace.metadata = {}
    teacher = TeacherConfig.fake(contact_force_threshold_N=0.1, gripper_follow_speed_deg_s=2)
    runtime = ForceRuntime(
        device,
        sensor,
        ForceTeacher(teacher, close_sign=1),
        SafetySupervisor(SafetyConfig.fake(), close_sign=1),
        trace,
        RuntimeConfig(joint_names=joint_names),
        clock=clock,
        student_mode=student_mode,
    )
    if student_mode != "teacher":
        runner.StudentDeploymentConfig(checkpoint, student_mode, CONTRACT, "test-coordinates", 60).attach(
            runtime
        )
    runtime.open()
    return runtime, sensor, clock


def tick(rig, *, force=1.0, command=None, value=None, leader=0.8, arm=0.0):
    runtime, sensor, clock = rig
    clock.now += 20_000_000
    if command:
        runtime.post(command, version=runtime.tick_id, epoch=runtime.epoch, value=value)
    if len(runtime.config.joint_names) == 7:
        goals = {f"{name}.pos": leader if name == "gripper" else arm for name in runtime.config.joint_names}
        runtime.post_arm_intent(
            ArmIntent(
                tuple(goals.items()),
                clock(),
                runtime.epoch,
                clock(),
                200_000_000,
                json.dumps(
                    {
                        "raw_action_deg": goals,
                        "leader_sequence": clock(),
                        "leader_request_started_ns": clock(),
                        "leader_response_completed_ns": clock(),
                        "leader_config_sha256": "test-mapping",
                    }
                ),
            )
        )
    sensor._publish_sample(
        {"left.normal_force": force, "right.normal_force": force}, clock(), arrival_timestamp_ns=clock()
    )
    return runtime.tick()


def start(rig):
    tick(rig, command="arm")
    tick(rig, command="start", value={"mode": "approach", "position_deg": None})
    for _ in range(5):
        result = tick(rig)
    assert result["phase"] == "FORCE_TRACK"
    assert "student_prediction" in result, result.get("student_shadow_error")
    return result


def test_owner_observes_alignment_once_then_predicts_and_replays(rig):
    runtime, _, _ = rig
    start(rig)
    takeover = tick(rig, command="student_mode", value="student")
    assert takeover["student_prediction"]["history_reset"] is None
    assert takeover["student_observation"]["predecision"]["event"] == "student_mode"
    assert takeover["student_observation"]["predecision"]["student_mode_before"] == "shadow"
    assert takeover["student_observation"]["predecision"]["student_mode"] == "student"
    tick(rig, command="target", value=1.2)
    tick(rig, force=0.05)
    history = ObservationHistory(runtime.student.normalization)
    observations = predictions = 0
    for current in runtime.trace.rows:
        evidence = current.get("student_observation")
        if evidence:
            if evidence["external_reset"] is not None:
                history.reset(evidence["external_reset"])
            context = OwnerObservationContext(**evidence["context"])
            window, state = observe(
                history, evidence["predecision"], context=context, policy=evidence["policy_token"]
            )
            assert state["count"] == evidence["count"]
            assert state["reset"] == evidence["reset"]
            assert window_digest(window) == evidence["window_sha256"]
            observations += window is not None
            if suggestion := current.get("student_prediction"):
                rate, _ = runtime.student._forward(window)
                assert rate == suggestion["rate_deg_s"]
                assert data.position_candidate(evidence["predecision"], rate) == suggestion["candidate_deg"]
                predictions += 1
                if current["student_mode"] == "student":
                    assert current["gripper_action_source"] == "student"
                    assert evidence["predecision"]["gripper_action_source"] == "teacher"
                    assert not current["label_valid"]
        history.finish(current)
    assert observations == predictions + 1 and predictions > 2
    first = next(r for r in runtime.trace.rows if r.get("student_prediction"))
    assert first["student_prediction"]["history_count"] == 2
    assert runtime.student.pending_tick is None


@pytest.mark.parametrize("mode", ["shadow", "student"])
@pytest.mark.parametrize("stage", ["observe", "predict", "finish"])
def test_errors_are_explicit_and_do_not_fallback(rig, monkeypatch, mode, stage):
    runtime = rig[0]
    start(rig)
    tick(rig, command="student_mode", value=mode)

    def fail(*args, **kwargs):
        raise ValueError("injected causal failure")

    monkeypatch.setattr(runtime.student, stage, fail)
    result = tick(rig)
    assert "injected causal failure" in result["student_error"]
    if mode == "student":
        assert result["phase"] == "FAULT"
        if stage != "finish":
            assert result["submitted_action"] == {} and result["q_candidate_deg"] is None
        assert not runtime.student.observer.values
    else:
        assert result["phase"] == "FORCE_TRACK"
        assert result["gripper_action_source"] == "teacher"
        assert result["student_shadow_error"]


@pytest.mark.parametrize("failure", ["force", "trace", "send", "deadline"])
def test_existing_safety_faults_clear_causal_history(rig, monkeypatch, failure):
    runtime, _, clock = rig
    start(rig)
    tick(rig, command="student_mode", value="student")
    assert runtime.student.observer.values
    if failure == "trace":
        monkeypatch.setattr(runtime.trace, "submit", lambda row: False)
    elif failure == "send":

        def failed_send(*args, **kwargs):
            raise OSError("injected send failure")

        monkeypatch.setattr(runtime.device, "send_gripper_position", failed_send)
    elif failure == "deadline":
        original = runtime.student._forward

        def delayed(window):
            result = original(window)
            clock.now += 50_000_000
            return result

        monkeypatch.setattr(runtime.student, "_forward", delayed)
    result = tick(rig, force=6 if failure == "force" else 1)
    assert result["phase"] == "FAULT" and not result["label_valid"]
    assert not runtime.student.observer.values
    assert runtime.student.pending_tick is None


def test_attach_requires_matching_context_and_disconnected_owner(rig, checkpoint):
    runtime = rig[0]
    with pytest.raises(RuntimeError, match="before owner startup"):
        runtime.set_student(CausalRegressionInference(checkpoint[0]), observation_context=CONTEXT)
    runtime.close()
    with pytest.raises(ValueError, match="matching"):
        runtime.set_student(CausalRegressionInference(checkpoint[0]))
    with pytest.raises(ValueError, match="Unknown"):
        runtime.set_student(SimpleNamespace(contract="future"))


@pytest.mark.parametrize(
    "changes",
    [
        {"history_contract": "auto"},
        {"coordinate_token": None},
        {"coordinate_token": " "},
        {"coordinate_token": 123},
        {"history_max_gap_ms": None},
        {"history_max_gap_ms": 0},
        {"history_max_gap_ms": float("nan")},
        {"history_max_gap_ms": 0.0000001},
        {"history_contract": "legacy"},
    ],
)
def test_deployment_rejects_ambiguous_contract_or_context(checkpoint, changes):
    config = runner.StudentDeploymentConfig(checkpoint[0], "shadow", CONTRACT, "coordinates", 60)
    with pytest.raises(ValueError):
        replace(config, **changes).validate()


def test_runner_rejects_wrong_checkpoint_before_sensor_or_owner_connect(tmp_path, checkpoint, monkeypatch):
    connections = []

    def denied(*args, **kwargs):
        connections.append(True)
        raise AssertionError("Connected before checkpoint validation")

    monkeypatch.setattr(runner.FakeForceSensor, "connect", denied)
    monkeypatch.setattr(runner.FakeGripper, "connect", denied)
    config = run_config(tmp_path, armed=True)
    config.student = runner.StudentDeploymentConfig(checkpoint[0], "student")
    with pytest.raises(ValueError, match="explicit matching"):
        runner.run(config)
    assert not connections


def test_inspection_cli_does_not_require_owner_context(checkpoint, monkeypatch, capsys):
    from lerobot.force_student.inference import main

    monkeypatch.setattr("sys.argv", ["inference", str(checkpoint[0]), "--history-contract", CONTRACT])
    main()
    identity = json.loads(capsys.readouterr().out)
    assert identity["contract"] == CONTRACT and identity["device"] == "cpu"


def test_policy_target_is_not_a_reset_but_parameter_changes_are(rig):
    runtime = rig[0]
    previous = start(rig)["student_observation"]
    current = tick(rig, command="target", value=1.2)["student_observation"]
    assert previous["policy_token"] == current["policy_token"]
    assert current["reset"] is None
    runtime.controller.config = replace(runtime.controller.config, ki_deg_per_N_s=0.25)
    changed = tick(rig)["student_observation"]
    assert changed["policy_token"] != current["policy_token"]
    assert changed["reset"] == "identity_change" and changed["count"] == 1


@pytest.mark.parametrize("rig", [FAKE_B601_JOINT_NAMES], indirect=True)
def test_seven_axis_hybrid_keeps_arm_teleop_and_manual_release(rig):
    runtime = rig[0]
    tick(rig, command="arm", force=0.05)
    follow = tick(rig, command="start", value={"mode": "hybrid", "position_deg": None}, force=0.05)
    assert follow["gripper_action_source"] == "teleop"
    alignment = tick(rig, force=0.7)
    assert alignment["student_observation"]["count"] == 2
    assert "student_prediction" not in alignment
    for _ in range(5):
        holding = tick(rig, force=0.7)
    assert holding["student_prediction"]["history_count"] > 1
    active = tick(rig, force=0.7, command="student_mode", value="student", arm=0.2)
    assert active["gripper_action_source"] == "student"
    assert active["student_prediction"]["history_count"] == holding["student_prediction"]["history_count"] + 1
    assert active["student_prediction"]["history_reset"] is None
    assert active["submitted_action"]["shoulder_pan.pos"] == pytest.approx(0.2, abs=0.01)
    assert active["action_sources"]["shoulder_pan.pos"] == "teleop"
    release = tick(rig, force=0.7, leader=-1, arm=0.3)
    assert release["phase"] == "FOLLOW_WAIT_CLEAR"
    assert release["gripper_action_source"] == "teleop" and "student_prediction" not in release
    assert not runtime.student.observer.values


def test_snapshot_lifecycle_is_strict_and_cold_prediction_has_no_extra_gate(rig):
    runtime = rig[0]
    start(rig)
    student = runtime.student
    student.reset("explicit-test-boundary")
    current = row(0)
    evidence = student.observe(current, owner=runtime)
    assert evidence["count"] == 1
    with pytest.raises(RuntimeError, match="not finished"):
        student.observe(row(1), owner=runtime)
    with pytest.raises(ValueError, match="this tick"):
        student.predict(row(1))
    assert student.predict(current)["history_count"] == 1
    with pytest.raises(RuntimeError, match="does not match"):
        student.finish(row(1))
    student.finish(current)
    with pytest.raises(ValueError, match="this tick"):
        student.predict(current)


def test_missing_contact_definition_is_rejected_before_connection(rig, checkpoint):
    runtime = rig[0]
    runtime.close()
    runtime.controller.config = TeacherConfig.fake()
    with pytest.raises(ValueError, match="contact_force_threshold_N"):
        runtime.set_student(CausalRegressionInference(checkpoint[0]), observation_context=CONTEXT)


def test_observation_uses_current_owner_limits_after_parameter_update(rig):
    runtime = rig[0]
    start(rig)
    # Row headers are allocated before the owner processes a parameters command.
    runtime.safety.config = replace(runtime.safety.config, force_max_age_ms=2, joint_feedback_max_age_ms=3)
    current = row(0, force_timestamp_ns=995_000_000, force_max_age_ms=100, joint_feedback_max_age_ms=100)
    evidence = runtime.student.observe(current, owner=runtime)
    assert evidence["predecision"]["force_max_age_ms"] == 2
    assert evidence["predecision"]["joint_feedback_max_age_ms"] == 3
    assert evidence["count"] == 0 and evidence["window_sha256"] is None
    runtime.student.finish(current)


def test_fake_runner_persists_contract_and_observation_evidence(tmp_path, checkpoint):
    config = run_config(tmp_path, armed=True)
    config.teacher = replace(config.teacher, contact_force_threshold_N=0.05, gripper_follow_speed_deg_s=5)
    config.initial_mode = "approach"
    config.duration_s = 0.6
    config.student = runner.StudentDeploymentConfig(
        checkpoint[0], "shadow", CONTRACT, "fake-coordinates", 500
    )
    report = runner.run(config)
    assert report["valid"], report["errors"]
    manifest = json.loads((config.trace_root / "manifest.json").read_text())
    metadata = manifest["metadata"]
    assert metadata["student_checkpoint"]["contract"] == CONTRACT
    assert metadata["student_observation_context"] == {
        "session_token": manifest["run_uid"],
        "coordinate_token": "fake-coordinates",
        "max_gap_ns": 500_000_000,
    }
    rows = [json.loads(line) for line in (config.trace_root / "control.jsonl").read_text().splitlines()]
    assert any(r.get("student_observation", {}).get("count", 0) > 1 for r in rows)
    assert any(r.get("student_prediction") for r in rows)
    assert rows[-1]["phase"] == "DISABLED"


@pytest.mark.parametrize("history_count", [1, 7, 20])
def test_takeover_preserves_exact_window_and_prediction(rig, monkeypatch, history_count):
    runtime = rig[0]
    tick(rig, command="arm")
    tick(rig, command="start", value={"mode": "force", "position_deg": None})
    for _ in range(history_count - 1):
        tick(rig)
    student = runtime.student
    previous = list(student.observer.values)
    assert len(previous) == history_count
    windows = []
    original = student._forward

    def capture(window):
        windows.append(window.copy())
        return original(window)

    monkeypatch.setattr(student, "_forward", capture)
    current = tick(rig, command="student_mode", value="student", force=0.9)
    assert runtime.student is student and len(windows) == 1
    pre = current["student_observation"]["predecision"]
    selected = data.observation(pre)
    values = (previous + [[selected[data.FEATURES.index(key)] for key in FEATURES]])[-HISTORY:]
    expected = np.zeros((HISTORY, len(FEATURES)))
    valid = np.zeros(HISTORY, dtype=bool)
    expected[-len(values) :], valid[-len(values) :] = values, True
    window = data.normalized_window(expected, valid, student.normalization)
    np.testing.assert_array_equal(windows[0], window)
    rate, _ = original(window)
    prediction = current["student_prediction"]
    assert prediction["history_count"] == min(history_count + 1, HISTORY)
    assert prediction["history_reset"] is None
    assert prediction["rate_deg_s"] == rate
    assert prediction["candidate_deg"] == data.position_candidate(pre, rate)
    assert current["gripper_action_source"] == "student" and current["send_status"] == "submitted"
    following = tick(rig)
    assert following["student_prediction"]["history_count"] == min(history_count + 2, HISTORY)
    assert following["student_prediction"]["history_reset"] is None


@pytest.mark.parametrize(
    "before,after",
    [
        ("teacher", "student"),
        ("student", "shadow"),
        ("student", "teacher"),
        ("shadow", "shadow"),
        ("student", "student"),
        ("teacher", "shadow"),
    ],
)
def test_other_mode_requests_keep_existing_reset_semantics(rig, before, after):
    runtime = rig[0]
    start(rig)
    tick(rig, command="student_mode", value=before)
    tick(rig)
    result = tick(rig, command="student_mode", value=after)
    if after == "teacher":
        assert "student_prediction" not in result and not runtime.student.observer.values
    else:
        assert result["student_prediction"]["history_count"] == 1
        assert result["student_prediction"]["history_reset"] == "student_mode"


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"epoch": 1}, "identity_change"),
        ({"calibration_id": "changed"}, "identity_change"),
        ({"tick_id": 5}, "tick_gap"),
        ({"dt_control_s": 0.061}, "time_discontinuity"),
        ({"force_timestamp_ns": 998_000_000}, "force_clock_regression"),
        ({"feedback_received_ns": 999_000_000}, "feedback_clock_regression"),
        ({"control_reference_reset_ns": 1}, "explicit_reference_or_mode_reset"),
    ],
)
def test_takeover_exception_cannot_hide_real_history_boundaries(checkpoint, change, reason):
    history = ObservationHistory(checkpoint[1]["normalization"])
    observe(history, row(0))
    current = row(1, event="student_mode", student_mode_before="shadow", student_mode="student", **change)
    _, evidence = observe(history, current)
    assert evidence == {"count": 1, "reset": reason}


@pytest.mark.parametrize(
    "change",
    [
        {"force_valid": False},
        {"force_arrival_timestamp_ns": 1_020_000_001},
        {"mode": "TELEOP"},
        {"phase_before": "FOLLOW"},
    ],
)
def test_takeover_does_not_reuse_invalid_or_outside_domain_observations(checkpoint, change):
    history = ObservationHistory(checkpoint[1]["normalization"])
    observe(history, row(0))
    current = row(1, event="student_mode", student_mode_before="shadow", student_mode="student", **change)
    window, evidence = observe(history, current)
    assert window is None and evidence["count"] == 0 and not history.values


@pytest.mark.parametrize(
    "modes",
    [
        {},
        {"student_mode_before": "shadow"},
        {"student_mode": "student"},
        {"student_mode_before": "teacher", "student_mode": "student"},
    ],
)
def test_older_or_other_transition_evidence_keeps_mode_reset(checkpoint, modes):
    history = ObservationHistory(checkpoint[1]["normalization"])
    observe(history, row(0))
    _, evidence = observe(history, row(1, event="student_mode", **modes))
    assert evidence == {"count": 1, "reset": "explicit_reference_or_mode_reset"}


@pytest.mark.parametrize("student_mode", ["student"], indirect=True)
def test_direct_cold_start_uses_masked_padding_without_wait_or_fabricated_history(rig, monkeypatch):
    runtime = rig[0]
    student = runtime.student
    # Load-time warm-up must not be treated as a real observation or command.
    assert not student.observer.values and student.pending_tick is None
    runtime.device.plant.position_deg = 0.7
    runtime.device.plant.target_deg = 0.7
    tick(rig, command="arm")
    windows = []
    original = student._forward

    def capture(window):
        windows.append(window.copy())
        return original(window)

    monkeypatch.setattr(student, "_forward", capture)
    first = tick(rig, command="start", value={"mode": "force", "position_deg": None})
    assert first["student_mode_before"] == first["student_mode"] == "student"
    assert first["student_prediction"]["history_count"] == 1
    assert first["gripper_action_source"] == "student" and first["send_status"] == "submitted"
    assert first["q_prev_sent_deg"] == pytest.approx(0.7)
    assert first["student_prediction"]["candidate_deg"] == data.position_candidate(
        first, first["student_prediction"]["rate_deg_s"]
    )
    for count in range(1, HISTORY + 2):
        if count > 1:
            tick(rig)
        window = windows[-1]
        actual = min(count, HISTORY)
        assert window[:, -1].tolist() == [0.0] * (HISTORY - actual) + [1.0] * actual
        np.testing.assert_array_equal(window[: HISTORY - actual], 0)
        assert len(student.observer.values) == actual
    assert len(windows) == HISTORY + 1


@pytest.mark.parametrize("student_mode", ["student"], indirect=True)
@pytest.mark.parametrize("rig", [FAKE_B601_JOINT_NAMES], indirect=True)
@pytest.mark.parametrize("initial_mode", ["approach", "hybrid"])
def test_cold_start_observes_entry_and_predicts_on_next_tick(rig, initial_mode):
    tick(rig, command="arm", force=0.05)
    before_contact = tick(
        rig, command="start", value={"mode": initial_mode, "position_deg": None}, force=0.05
    )
    assert "student_prediction" not in before_contact
    contact = tick(rig, force=0.7)
    assert contact["student_observation"]["count"] == 2 and "student_prediction" not in contact
    assert contact["gripper_action_source"] == "transition"
    assert contact["delta_i_deg"] == contact["delta_p_deg"] == contact["delta_setpoint_deg"] == 0
    assert contact["feedback_stage"] == "reset"
    current = tick(rig, force=0.07)  # Neither the target nor the contact threshold needs to be reached again.
    assert current["student_prediction"]["history_count"] == 3
    assert current["tick_id"] == contact["tick_id"] + 1
    assert current["gripper_action_source"] == "student" and current["send_status"] == "submitted"


@pytest.mark.parametrize("student_mode", ["student"], indirect=True)
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("previous", [0.8, 0.05])
def test_first_network_increment_uses_actual_reset_submission(rig, monkeypatch, sign, previous):
    runtime = rig[0]
    runtime.controller.close_sign = runtime.safety.close_sign = sign
    runtime.safety.config = replace(runtime.safety.config, acceleration_limit_deg_s2=None)
    monkeypatch.setattr(runtime.student, "_forward", lambda window: (3.0, 0.0))
    tick(rig, command="arm", force=0.05)
    tick(rig, command="start", value={"mode": "approach", "position_deg": None}, force=0.05)
    runtime.last_sent = sign * previous
    runtime.device.plant.position_deg = sign * 0.1
    monkeypatch.setattr(runtime.device.plant, "advance", lambda: None)
    contact = tick(rig, force=0.7)
    assert contact["send_status"] == "submitted"
    assert contact["q_prev_sent_deg"] == sign * previous
    assert contact["student_observation"]["predecision"]["q_prev_sent_deg"] == sign * previous
    assert contact["delta_i_deg"] == contact["delta_p_deg"] == contact["delta_setpoint_deg"] == 0
    assert contact["delta_contact_deg"] == pytest.approx(-max(0, previous - 0.1))
    assert "student_prediction" not in contact
    assert contact["q_candidate_deg"] == pytest.approx(sign * min(previous, 0.1))
    assert contact["delta_raw_deg"] == pytest.approx(contact["delta_contact_deg"])
    assert contact["u_raw_deg_s"] == pytest.approx(contact["delta_raw_deg"] / 0.02)
    if previous == 0.8:
        assert "speed" in contact["clip_flags"]
        assert contact["q_sent_deg"] == pytest.approx(sign * 0.7)
    following = tick(rig, force=0.8)
    assert following["delta_contact_deg"] == 0 and following["feedback_stage"] == "force_feedback"
    assert following["q_prev_sent_deg"] == contact["q_sent_deg"]
    assert following["q_candidate_deg"] == pytest.approx(contact["q_sent_deg"] + sign * 0.06)


@pytest.mark.parametrize("send_fails", [False, True])
def test_teacher_mask_and_student_first_action_share_the_committed_handoff(
    checkpoint, monkeypatch, send_fails
):
    runs = {}
    predictions = []

    def predict(window):
        predictions.append(window.copy())
        return 3.0, 0.0

    for role in ("teacher", "student"):
        rig = make_rig(checkpoint[0], role, FAKE_B601_JOINT_NAMES)
        runtime = rig[0]
        if runtime.student is not None:
            monkeypatch.setattr(runtime.student, "_forward", predict)
        try:
            tick(rig, command="arm", force=0.03)
            tick(rig, command="start", value={"mode": "hybrid", "position_deg": None}, force=0.03)
            tick(rig, force=0.04)
            runtime.device.send_failure = send_fails
            reset = tick(rig, force=0.7)
            assert not predictions
            assert reset["feedback_stage"] == "reset" and not reset["label_valid"]
            runtime.device.send_failure = False
            first = tick(rig, force=0.05)
            runs[role] = (reset, first, runtime.trace.rows)
        finally:
            runtime.close()

    teacher_reset, teacher_first, teacher_rows = runs["teacher"]
    student_reset, student_first, _ = runs["student"]
    assert teacher_reset["q_sent_deg"] == student_reset["q_sent_deg"]
    assert teacher_reset["q_candidate_deg"] == student_reset["q_candidate_deg"]
    assert teacher_reset["send_status"] == student_reset["send_status"]
    encoded = encode_rows(teacher_rows, TeleopContract(supervision=HANDOFF_CONTRACT))
    if send_fails:
        assert student_reset["send_status"] == "unknown" and student_first["phase"] == "FAULT"
        assert not predictions and not encoded["supervised"].any()
    else:
        assert teacher_reset["action_label_valid"]  # A physical action remains in the capture evidence.
        supervised = np.flatnonzero(encoded["supervised"])
        assert supervised.tolist() == [teacher_first["tick_id"]]
        assert student_first["tick_id"] == teacher_first["tick_id"] == teacher_reset["tick_id"] + 1
        assert (
            student_first["gripper_action_source"] == "student"
            and student_first["send_status"] == "submitted"
        )
        assert teacher_first["delta_p_deg"] == pytest.approx(
            -TeacherConfig.fake().kp_deg_per_N * (0.05 - 0.7)
        )
        assert teacher_first["delta_i_deg"] > 0
        assert len(predictions) == 1 and predictions[0][:, -1].sum() == 4
        assert encoded["windows"][supervised[0], :, -1].sum() == 4
        assert encoded["labels"][supervised[0]] == teacher_first["u_label_deg_s"]


def test_shadow_error_then_takeover_starts_fresh_without_restoring_old_history(rig, monkeypatch):
    runtime = rig[0]
    start(rig)
    original = runtime.student._forward

    def fail(window):
        raise ValueError("injected shadow inference error")

    monkeypatch.setattr(runtime.student, "_forward", fail)
    failed = tick(rig)
    assert failed["student_shadow_error"] and not runtime.student.observer.values
    monkeypatch.setattr(runtime.student, "_forward", original)
    current = tick(rig, command="student_mode", value="student")
    assert current["student_prediction"]["history_count"] == 1
    assert current["student_prediction"]["history_reset"] == "inference_error"


def test_episode_reset_after_takeover_still_starts_with_one_real_frame(rig):
    start(rig)
    tick(rig, command="student_mode", value="student")
    current = tick(rig, command="student_episode")
    assert current["student_prediction"]["history_count"] == 1
    assert current["student_prediction"]["history_reset"] == "student_episode"


def test_legacy_runtime_takeover_still_uses_legacy_history(rig, checkpoint):
    runtime = rig[0]
    runtime.close()
    path, document = checkpoint
    document.pop("contract")
    document.update(
        version=1,
        model="gru",
        epoch=1,
        action=data.ACTION,
        config={"history": HISTORY, "use_absolute_position": False, "use_feedback_age": False},
        features=[*FEATURES, "history_valid"],
    )
    torch.save(document, path)
    runner.StudentDeploymentConfig(path, "shadow").attach(runtime)
    runtime.open()
    before = start(rig)
    assert before["student_prediction"]["history_count"] > 1
    current = tick(rig, command="student_mode", value="student")
    assert current["student_prediction"]["history_count"] == 1
    assert current["student_prediction"]["history_reset"] == "student_mode"


@pytest.mark.parametrize("student_mode", ["student"], indirect=True)
def test_cold_start_with_no_valid_observation_cannot_predict_from_padding(rig, monkeypatch):
    runtime = rig[0]
    student = runtime.student

    def forbidden(window):
        raise AssertionError("No valid observation must not run inference")

    monkeypatch.setattr(student, "_forward", forbidden)
    current = row(0, force_valid=False)
    evidence = student.observe(current, owner=runtime)
    assert evidence["count"] == 0 and evidence["window_sha256"] is None
    with pytest.raises(ValueError, match="valid observed window"):
        student.predict(current)
    student.finish(current)
