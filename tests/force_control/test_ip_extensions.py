"""Independent setpoint increments and measurement-P filtering, without hardware."""

import json
import math
from dataclasses import asdict, replace

import draccus
import pytest

from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_control.types import ControlPhase
from tests.force_control.helpers import inputs, submit, tracking_teacher


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("target", [0.2, 2.0])
@pytest.mark.parametrize("kp", [0, 2, 5])
def test_target_gain_is_independent_net_change_once_even_after_wire_clipping(sign, target, kp):
    teacher = tracking_teacher(sign, kp_deg_per_N=kp, ki_deg_per_N_s=0, setpoint_gain_deg_per_N=0.4)
    submit(teacher, teacher.propose(inputs(0.5)))
    teacher.set_target(2.5)
    teacher.set_target(target)
    proposal = teacher.propose(inputs(0.5))
    assert proposal.delta_setpoint_deg == pytest.approx(0.4 * (target - 1))
    assert proposal.delta_i_deg == proposal.delta_p_deg == 0
    assert proposal.q_candidate_deg == pytest.approx(sign * proposal.delta_setpoint_deg)
    assert proposal.setpoint_reference_N == 1
    assert teacher.propose(inputs(0.5)) == proposal
    submit(teacher, proposal, q=sign * 0.001)  # Actual wire encoding/clipping wins.
    teacher.set_target(target)
    again = teacher.propose(inputs(0.5, q=sign * 0.001))
    assert again.delta_setpoint_deg == 0 and again.q_candidate_deg == sign * 0.001


@pytest.mark.parametrize("dt", [0.01, 0.02, 0.037])
def test_filter_exact_step_and_repeated_propose_commit(dt):
    teacher = tracking_teacher(kp_deg_per_N=2, ki_deg_per_N_s=3, p_force_filter_tau_s=0.03)
    first = teacher.propose(inputs(0.2))
    assert first.delta_p_deg == 0 and first.p_force_N == 0.2
    submit(teacher, first)
    inp = inputs(0.8, dt=dt)
    proposal = teacher.propose(inp)
    expected = 0.8 - 0.6 * math.exp(-dt / 0.03)
    assert proposal.p_force_N == pytest.approx(expected)
    assert proposal.delta_p_deg == pytest.approx(-2 * (expected - 0.2))
    assert proposal.delta_i_deg == pytest.approx(3 * dt * 0.2)  # Raw error, not filtered error.
    assert teacher.propose(inp) == proposal
    submit(teacher, proposal)
    # Reusing the same sample is a zero-order-held input, not a new measurement.
    held = teacher.propose(replace(inp, now_ns=inp.now_ns + round(dt * 1e9)))
    assert held.inputs.force.sequence == proposal.inputs.force.sequence
    assert held.p_force_N == pytest.approx(0.8 - 0.6 * math.exp(-2 * dt / 0.03))


@pytest.mark.parametrize(
    "field,value",
    [
        ("kp_deg_per_N", 3),
        ("ki_deg_per_N_s", 5),
        ("setpoint_gain_deg_per_N", 0.8),
        ("p_force_filter_tau_s", 0.04),
    ],
)
def test_atomic_gain_and_target_update_rebases_without_kick(field, value):
    teacher = tracking_teacher(kp_deg_per_N=2, setpoint_gain_deg_per_N=0.5, p_force_filter_tau_s=0.02)
    submit(teacher, teacher.propose(inputs(0.2)))
    teacher.update_config(replace(teacher.config, **{field: value, "force_target_N": 2}))
    proposal = teacher.propose(inputs(0.8))
    assert proposal.delta_p_deg == proposal.delta_setpoint_deg == 0
    assert proposal.p_force_N == 0.8 and proposal.setpoint_reference_N == 2


def test_target_only_config_update_does_not_reset_filter():
    teacher = tracking_teacher(kp_deg_per_N=2, setpoint_gain_deg_per_N=0.5, p_force_filter_tau_s=0.02)
    submit(teacher, teacher.propose(inputs(0.2)))
    teacher.update_config(replace(teacher.config, force_target_N=2))
    proposal = teacher.propose(inputs(0.8))
    assert proposal.delta_setpoint_deg == 0.5
    assert 0.2 < proposal.p_force_N < 0.8


@pytest.mark.parametrize("event", ["resume", "fault", "external_output"])
def test_lifecycle_and_external_owner_rebase_teacher_only(event):
    teacher = tracking_teacher(kp_deg_per_N=2, setpoint_gain_deg_per_N=0.5, p_force_filter_tau_s=0.02)
    submit(teacher, teacher.propose(inputs(0.2)))
    teacher.set_target(2)
    if event == "resume":
        teacher.move_to(0, 0, 0)
        submit(teacher, teacher.propose(inputs(0.5)))
        teacher.resume(1, 0, force_N=0.5)
    elif event == "fault":
        teacher.commit(teacher.propose(inputs(0.5)), software_success=False)
        assert teacher.phase == ControlPhase.FAULT
        teacher.reset_fault()
        teacher.arm()
        teacher.start(1, 0)
    else:
        submit(teacher, replace(teacher.propose(inputs(0.5)), teacher_feedback_active=False))
    proposal = teacher.propose(inputs(0.8))
    assert proposal.delta_p_deg == proposal.delta_setpoint_deg == 0
    assert proposal.p_force_N == 0.8


def hybrid_input(force, leader, sequence, *, q=0, measured=0):
    now = 1_000_000_000 + sequence * 20_000_000
    return replace(
        inputs(force, now=now, q=q, measured=measured),
        leader_gripper_deg=leader,
        leader_raw_gripper_deg=leader,
        leader_sequence=sequence,
        leader_captured_ns=now,
    )


@pytest.mark.parametrize("mode", ["hybrid", "approach"])
def test_contact_seeds_filtered_tracking_from_reset_without_alignment_retry(mode):
    teacher = ForceTeacher(
        TeacherConfig.fake(
            kp_deg_per_N=2,
            ki_deg_per_N_s=0,
            setpoint_gain_deg_per_N=0.5,
            p_force_filter_tau_s=0.05,
            gripper_follow_speed_deg_s=2,
            contact_force_threshold_N=0.5,
        ),
        1,
    )
    teacher.arm()
    teacher.start(0, 0, mode=mode)
    submit(teacher, teacher.propose(hybrid_input(0.1, 0.8, 1)))
    teacher.set_target(2)
    contact = teacher.propose(hybrid_input(0.6, 0.8, 2, q=0.8, measured=0.1))
    assert contact.delta_p_deg == 0 and contact.delta_contact_deg == pytest.approx(-0.7)
    assert contact.delta_setpoint_deg == 0 and not contact.p_filter_active
    submit(teacher, contact, q=0.7)  # Remaining lead after Safety/driver restriction.
    assert not teacher.contact_alignment_pending
    teacher.set_target(2.5)
    pending = teacher.propose(hybrid_input(0.8, 0.8, 3, q=0.7, measured=0.1))
    assert pending.delta_contact_deg == 0
    assert pending.target_N == 2.5
    assert pending.p_force_N == pytest.approx(0.8 - 0.2 * math.exp(-0.02 / 0.05))
    assert pending.delta_p_deg == pytest.approx(-2 * (pending.p_force_N - 0.6))
    assert pending.delta_setpoint_deg == 0 and pending.p_filter_active
    submit(teacher, pending)
    assert not teacher.contact_alignment_pending
    stable = teacher.propose(hybrid_input(1, 0.8, 4, q=pending.q_candidate_deg, measured=0.1))
    assert stable.p_filter_active and stable.delta_setpoint_deg == 0
    assert stable.p_force_N == pytest.approx(1 - (1 - pending.p_force_N) * math.exp(-0.02 / 0.05))
    assert stable.delta_p_deg == pytest.approx(-2 * (stable.p_force_N - pending.p_force_N))
    submit(teacher, stable)
    if mode == "hybrid":
        teacher.set_target(1)
        opened = teacher.propose(hybrid_input(1, -1, 5, measured=0.1))
        assert opened.next_phase == ControlPhase.FOLLOW_WAIT_CLEAR
        assert opened.delta_setpoint_deg == opened.delta_p_deg == 0
        submit(teacher, opened)
        submit(teacher, teacher.propose(hybrid_input(0.1, -0.9, 6)))
        assert teacher.phase == ControlPhase.FOLLOW
        recontact = teacher.propose(hybrid_input(0.6, -0.8, 7))
        assert recontact.delta_setpoint_deg == 0 and not recontact.p_filter_active


@pytest.mark.parametrize("sign", [-1, 1])
def test_setpoint_cannot_push_into_blocked_lead_but_can_open(sign):
    teacher = tracking_teacher(sign, kp_deg_per_N=2, ki_deg_per_N_s=1, setpoint_gain_deg_per_N=0.5)
    submit(teacher, teacher.propose(inputs(0.5)))
    teacher.set_target(2)
    inp = inputs(0.5, q=sign, measured=0)
    safety = SafetySupervisor(SafetyConfig.fake(acceleration_limit_deg_s2=None), sign)
    decision = safety.apply(inp, teacher.propose(inp))
    assert decision.fault_reason is None
    assert decision.i_blocked and "setpoint_blocked" in decision.clip_flags
    assert decision.q_after_safety_deg == sign
    teacher.set_target(0)
    opening = safety.apply(inp, teacher.propose(inp))
    assert "setpoint_blocked" not in opening.clip_flags
    assert sign * opening.q_after_safety_deg < 1


def test_integral_block_does_not_discard_opposite_setpoint_or_measurement_p():
    teacher = tracking_teacher(kp_deg_per_N=2, ki_deg_per_N_s=1, setpoint_gain_deg_per_N=0.5)
    submit(teacher, teacher.propose(inputs(0.2)))
    teacher.set_target(0.8)  # I still closes, target change opens.
    inp = inputs(0.3, q=1, measured=0)
    proposal = teacher.propose(inp)
    decision = SafetySupervisor(SafetyConfig.fake(acceleration_limit_deg_s2=None), 1).apply(inp, proposal)
    assert decision.i_blocked and "setpoint_blocked" not in decision.clip_flags
    assert decision.q_after_safety_deg < 1


@pytest.mark.parametrize("direction", [-1, 1])
def test_stall_blocks_setpoint_without_integral_and_does_not_replay_it(direction):
    teacher = tracking_teacher(kp_deg_per_N=0, ki_deg_per_N_s=0, setpoint_gain_deg_per_N=1)
    safety = SafetySupervisor(SafetyConfig.fake(acceleration_limit_deg_s2=None), 1)
    inp = inputs(1, q=direction * 0.5, measured=0)
    first = teacher.propose(inp)
    decision = safety.apply(inp, first)
    safety.commit(inp.q_prev_sent_deg, decision.q_after_safety_deg, inp.dt_control_s, True)
    submit(teacher, first, q=decision.q_after_safety_deg)
    teacher.set_target(1 + direction * 0.5)
    inp = inputs(1, now=1_600_000_000, q=direction * 0.5, measured=0)
    proposal = teacher.propose(inp)
    decision = safety.apply(inp, proposal)
    assert not decision.i_blocked
    assert "stall" in decision.clip_flags and "setpoint_blocked" in decision.clip_flags
    assert decision.q_after_safety_deg == inp.q_prev_sent_deg
    submit(teacher, proposal, q=decision.q_after_safety_deg)
    assert teacher.propose(inp).delta_setpoint_deg == 0


def test_new_increment_is_part_of_safety_sum_validation():
    teacher = tracking_teacher()
    inp = inputs(0.5)
    corrupted = replace(teacher.propose(inp), delta_setpoint_deg=0.5)
    decision = SafetySupervisor(SafetyConfig.fake(), 1).apply(inp, corrupted)
    assert decision.fault_reason == "candidate_ip_increment_mismatch"


def test_raw_force_protection_ignores_filtered_value_and_rejects_invalid_target_component():
    teacher = tracking_teacher(p_force_filter_tau_s=100)
    submit(teacher, teacher.propose(inputs(0)))
    inp = inputs(6)
    proposal = teacher.propose(inp)
    assert proposal.p_force_N < 0.1
    safety = SafetySupervisor(SafetyConfig.fake(), 1)
    assert safety.apply(inp, proposal).fault_reason == "left_force_hard_limit"
    inp = inputs(0.5)
    safety = SafetySupervisor(SafetyConfig.fake(), 1)
    bad = replace(teacher.propose(inp), delta_setpoint_deg=float("nan"))
    assert safety.apply(inp, bad).fault_reason == "invalid_candidate"


@pytest.mark.parametrize(
    "field,value",
    [
        ("setpoint_gain_deg_per_N", -0.1),
        ("setpoint_gain_deg_per_N", float("inf")),
        ("setpoint_gain_deg_per_N", True),
        ("setpoint_gain_deg_per_N", float("nan")),
        ("p_force_filter_tau_s", -0.1),
        ("p_force_filter_tau_s", float("inf")),
    ],
)
def test_invalid_extension_config_rejected_atomically(field, value):
    teacher = tracking_teacher()
    original = teacher.config
    with pytest.raises(ValueError):
        teacher.update_config(replace(original, **{field: value}))
    assert teacher.config == original


def test_v10_settings_migrate_readonly_and_v12_roundtrip(panel, settings, calibration, tmp_path):
    values, enabled = settings
    doc = panel.settings_document(values, enabled, calibration.path)
    assert doc["schema_version"] == 12
    doc["schema_version"] = 10
    for key in ("setpoint_gain_deg_per_N", "p_force_filter_tau_s"):
        doc["values"].pop(key)
    path = tmp_path / "old.json"
    path.write_text(json.dumps(doc))
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    loaded, toggles, calibration_path = panel.read_settings(path)
    assert loaded["setpoint_gain_deg_per_N"] == loaded["p_force_filter_tau_s"] == "0"
    assert before == (path.read_bytes(), path.stat().st_mtime_ns)
    loaded.update(setpoint_gain_deg_per_N="0.4", p_force_filter_tau_s="0.02")
    panel.save_settings(tmp_path / "new.json", loaded, toggles, calibration_path)
    reread, _, _ = panel.read_settings(tmp_path / "new.json")
    assert reread == loaded
    config = panel.build_config(reread, toggles, calibration, tmp_path / "trace")
    assert config.teacher.setpoint_gain_deg_per_N == 0.4 and config.teacher.p_force_filter_tau_s == 0.02


@pytest.mark.parametrize(
    "key,value",
    [
        ("setpoint_gain_deg_per_N", None),
        ("setpoint_gain_deg_per_N", "-1"),
        ("p_force_filter_tau_s", "nan"),
        ("p_force_filter_tau_s", "-1"),
    ],
)
def test_v12_settings_reject_missing_or_invalid_extensions(panel, settings, tmp_path, key, value):
    values, enabled = settings
    doc = panel.settings_document(values, enabled, tmp_path / "calibration.json")
    if value is None:
        doc["values"].pop(key)
    else:
        doc["values"][key] = value
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        panel.read_settings(path)


@pytest.mark.parametrize("kp", [0, 2.5, 10])
def test_v11_weight_migrates_to_same_physical_gain_readonly(panel, settings, calibration, tmp_path, kp):
    doc = panel.settings_document(*settings, calibration.path)
    doc["schema_version"] = 11
    doc["values"].pop("setpoint_gain_deg_per_N")
    doc["values"].update(setpoint_weight="0.4", kp_deg_per_N=str(kp))
    path = tmp_path / "v11.json"
    path.write_text(json.dumps(doc))
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    values, enabled, calibration_path = panel.read_settings(path)
    assert float(values["setpoint_gain_deg_per_N"]) == 0.4 * kp
    assert "setpoint_weight" not in values
    assert before == (path.read_bytes(), path.stat().st_mtime_ns)
    panel.save_settings(tmp_path / "v12.json", values, enabled, calibration_path)
    assert panel.read_settings(tmp_path / "v12.json")[0] == values


@pytest.mark.parametrize("weight", [None, True, "nan", "inf", "-0.1", "1.1"])
def test_invalid_legacy_weight_rejected(panel, settings, calibration, tmp_path, weight):
    doc = panel.settings_document(*settings, calibration.path)
    doc["schema_version"] = 11
    doc["values"].pop("setpoint_gain_deg_per_N")
    if weight is not None:
        doc["values"]["setpoint_weight"] = weight
    path = tmp_path / "v11.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        panel.read_settings(path)


@pytest.mark.parametrize("version", [11, 12])
def test_settings_reject_mixed_gain_units(panel, settings, calibration, tmp_path, version):
    doc = panel.settings_document(*settings, calibration.path)
    doc["schema_version"] = version
    doc["values"]["setpoint_weight"] = "0.4"
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        panel.read_settings(path)


def test_legacy_runtime_config_decode_converts_units_and_rejects_conflict():
    doc = asdict(TeacherConfig.fake(kp_deg_per_N=2.5))
    doc.pop("setpoint_gain_deg_per_N")
    doc["setpoint_weight"] = 0.4
    decoded = draccus.decode(TeacherConfig, doc)
    decoded.validate()
    assert decoded.setpoint_gain_deg_per_N == 1
    doc["setpoint_gain_deg_per_N"] = 0.4
    with pytest.raises(draccus.utils.DecodingError, match="Conflicting"):
        draccus.decode(TeacherConfig, doc)


def test_independent_gain_over_one_is_valid_and_p_still_tracks_force_only():
    teacher = tracking_teacher(kp_deg_per_N=2, ki_deg_per_N_s=0, setpoint_gain_deg_per_N=2.5)
    submit(teacher, teacher.propose(inputs(0.5)))
    teacher.set_target(2)
    proposal = teacher.propose(inputs(0.8))
    assert proposal.delta_setpoint_deg == 2.5
    assert proposal.delta_p_deg == pytest.approx(-0.6)
    assert proposal.delta_i_deg == 0
    assert proposal.q_candidate_deg == pytest.approx(1.9)


@pytest.mark.parametrize("weight", ["0", "0.1"])
def test_v11_unconfigured_draft_only_migrates_disabled_target_term(panel, settings, tmp_path, weight):
    doc = panel.settings_document(*settings, tmp_path / "unconfigured.json")
    doc["schema_version"] = 11
    doc["values"].pop("setpoint_gain_deg_per_N")
    doc["values"].update(setpoint_weight=weight, kp_deg_per_N="")
    path = tmp_path / "v11.json"
    path.write_text(json.dumps(doc))
    if weight == "0":
        values, _, _ = panel.read_settings(path)
        assert values["setpoint_gain_deg_per_N"] == "0" and values["kp_deg_per_N"] == ""
    else:
        with pytest.raises(ValueError):
            panel.read_settings(path)
