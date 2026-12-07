"""Offline feature/output contracts, with independent physical arithmetic."""

from copy import deepcopy

import numpy as np
import pytest

from lerobot.force_control.types import HANDOFF_CONTRACT
from lerobot.force_student.teleop_contract import TeleopContract, TeleopHistory, encode_rows


def sample(i=0, sign=1):
    now = 1_000_000_000 + i * 20_000_000
    return {
        "tick_id": i,
        "run_uid": "run",
        "epoch": 0,
        "close_sign": sign,
        "calibration_id": "cal",
        "profile_id": "profile",
        "controller_id": "ip",
        "mode": "TEACHER",
        "phase_before": "FOLLOW",
        "phase": "FORCE_TRACK",
        "force_valid": True,
        "feedback_valid": True,
        "force_left_N": 1 + i * 0.2,
        "force_right_N": 3 + i * 0.2,
        "force_mean_N": 2 + i * 0.2,
        "force_target_effective_N": 5,
        "q_measured_deg": sign * 2,
        "q_prev_sent_deg": sign * 3,
        "dt_control_s": 0.02,
        "contact_force_threshold_N": 0.1,
        "decision_anchor_ns": now,
        "force_timestamp_ns": now - 1_000_000,
        "force_arrival_timestamp_ns": now,
        "feedback_received_ns": now,
        "force_max_age_ms": 50,
        "joint_feedback_max_age_ms": 50,
        "arm_intent": {"gripper.pos": sign * (4 + 0.4 * i)},
        "arm_intent_metadata": {
            "leader_request_started_ns": now - 2_000_000,
            "leader_response_completed_ns": now - 1_000_000,
            "leader_sequence": i,
            "leader_config_sha256": "map",
        },
        "send_status": "submitted",
        "q_sent_deg": sign * 2.5,
        "action_label_valid": True,
        "label_valid": False,
        "delta_contact_deg": -1,
        "gripper_action_source": "teacher",
        "prev_successful_tick_id": i - 1,
        "safety_override": False,
        "deadline_miss": False,
        "failure_reason": None,
        "force_sequence": i,
        "u_label_deg_s": -25,
        "send_start_ns": now,
        "send_end_ns": now + 1000,
    }


@pytest.mark.parametrize("kind", ["base5", "trend7"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_features_and_causal_slopes(kind, sign):
    h = TeleopHistory(TeleopContract(kind))
    for i in range(8):
        w = h.observe(sample(i, sign))
        np.testing.assert_allclose(w[-1, :5], [2 + i * 0.2, 5, -2, 2 + i * 0.4, 1])
        assert w[:, -1].sum() == i + 1
        if kind == "trend7":
            np.testing.assert_allclose(w[-1, 5:7], [10, 20] if i else [0, 0], atol=1e-10)


@pytest.mark.parametrize("output", ["reference_velocity", "measured_offset"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_output_roundtrip_uses_wire_target_not_measured_motion(output, sign):
    c = TeleopContract(output=output)
    r = sample(sign=sign)
    assert c.action(r) == (-25 if output == "reference_velocity" else 0.5)
    assert c.action(r, c.action(r)) == r["q_sent_deg"]
    r["send_status"] = "unknown"
    with pytest.raises(ValueError):
        c.action(r)


def test_repeated_source_is_not_a_new_velocity_sample():
    h = TeleopHistory(TeleopContract("trend7"))
    r = sample()
    h.observe(r)
    next_row = sample(1)
    next_row["arm_intent"] = r["arm_intent"]
    next_row["arm_intent_metadata"] = r["arm_intent_metadata"]
    assert h.observe(next_row)[-1, 6] == 0
    next_row = sample(2)
    assert h.observe(next_row)[-1, 6] == pytest.approx(20)


@pytest.mark.parametrize("damage", ["future", "stale", "nan", "source_rewrite", "clock_regression"])
def test_invalid_inputs_clear_history(damage):
    h = TeleopHistory(TeleopContract())
    first = sample()
    h.observe(first)
    r = sample(1)
    if damage == "future":
        r["arm_intent_metadata"]["leader_response_completed_ns"] = r["decision_anchor_ns"] + 1
    elif damage == "stale":
        r["arm_intent_metadata"]["leader_request_started_ns"] -= 200_000_000
    elif damage == "nan":
        r["arm_intent"]["gripper.pos"] = float("nan")
    elif damage == "source_rewrite":
        r["arm_intent_metadata"] = first["arm_intent_metadata"]
    else:
        r["force_timestamp_ns"] = first["force_timestamp_ns"] - 1
    with pytest.raises(ValueError):
        h.observe(r)
    assert not h.values


def test_outcome_does_not_leak_into_current_observation():
    a, b = TeleopHistory(TeleopContract()), TeleopHistory(TeleopContract())
    r = sample()
    altered = r | {"q_sent_deg": 1000, "phase": "FAULT", "send_status": "unknown", "label_valid": True}
    np.testing.assert_array_equal(a.observe(r), b.observe(altered))
    b.finish(altered)
    assert b.observe(sample(1))[:, -1].sum() == 1


def test_phase_change_keeps_history_gap_resets_it():
    h = TeleopHistory(TeleopContract())
    h.observe(sample())
    assert h.observe(sample(1) | {"phase_before": "FORCE_TRACK"})[:, -1].sum() == 2
    assert h.observe(sample(4))[:, -1].sum() == 1


def test_alignment_can_be_supervised_without_rewriting_old_mask():
    rows = [sample(1), sample(2)]
    rows[1]["q_prev_sent_deg"] = rows[0]["q_sent_deg"]
    rows[1]["u_label_deg_s"] = 0
    original = deepcopy(rows)
    result = encode_rows(rows, TeleopContract())
    assert result["supervised"].all()
    np.testing.assert_allclose(result["labels"], [-25, 0])
    assert rows == original and not rows[0]["label_valid"]
    rows[1]["send_status"] = "unknown"
    assert not encode_rows(rows, TeleopContract())["supervised"][1]


def test_contracts_cannot_be_mixed():
    c = TeleopContract()
    c.validate_identity(c.identity)
    for other in (TeleopContract("trend7"), TeleopContract(output="measured_offset")):
        with pytest.raises(ValueError):
            c.validate_identity(other.identity)


def test_reference_mismatch_excludes_action_and_resets_window():
    result = encode_rows([sample(1), sample(2)], TeleopContract())
    assert result["supervised"].tolist() == [True, False]
    assert result["windows"][1, :, -1].sum() == 1
    assert result["reasons"][1] == "submitted_reference_discontinuity"


def test_prepare_preserves_source_and_refuses_overwrite_or_bad_hash(tmp_path):
    import hashlib
    import json

    from lerobot.force_student.prepare_teleop import prepare

    source = tmp_path / "raw" / "control.jsonl"
    source.parent.mkdir()
    source.write_text(json.dumps(sample(1)) + "\n")
    content, mtime = source.read_bytes(), source.stat().st_mtime_ns
    manifest = tmp_path / "input.json"
    doc = {
        "episodes": [
            {
                "episode_uid": "abc",
                "root": str(source.parent),
                "run_uids": ["run"],
                "input_evidence": {
                    "control": {"path": source.name, "sha256": hashlib.sha256(content).hexdigest()}
                },
            }
        ]
    }
    manifest.write_text(json.dumps(doc))
    output = tmp_path / "prepared"
    report = prepare(manifest, output)
    assert report["complete"] and len(report["episodes"]) == 4
    assert source.read_bytes() == content and source.stat().st_mtime_ns == mtime
    assert all(e["max_target_roundtrip_error_deg"] == 0 for e in report["episodes"])
    with pytest.raises(ValueError, match="Missing versioned contact reset"):
        prepare(manifest, tmp_path / "new-policy", supervision=HANDOFF_CONTRACT)
    with pytest.raises(FileExistsError):
        prepare(manifest, output)
    source.write_text("{}\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        prepare(manifest, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_prepare_writes_explicit_post_reset_cache_and_preserves_unlabelled_rows(tmp_path):
    import hashlib
    import json

    from lerobot.force_student.prepare_teleop import prepare

    reset = sample(1) | {
        "handoff_contract": HANDOFF_CONTRACT,
        "feedback_stage": "reset",
        "transition": "FOLLOW->FORCE_TRACK",
        "gripper_action_source": "transition",
        "delta_contact_deg": 0,
        "delta_i_deg": 0,
        "delta_p_deg": 0,
        "delta_setpoint_deg": 0,
        "q_sent_deg": 3,
        "u_label_deg_s": 0,
    }
    feedback = sample(2) | {
        "handoff_contract": HANDOFF_CONTRACT,
        "feedback_stage": "force_feedback",
        "phase_before": "FORCE_TRACK",
        "label_valid": True,
        "delta_contact_deg": 0,
    }
    raw = tmp_path / "raw"
    raw.mkdir()
    source = raw / "control.jsonl"
    source.write_text("\n".join(map(json.dumps, (reset, feedback))), encoding="utf-8")
    content, mtime = source.read_bytes(), source.stat().st_mtime_ns
    manifest = tmp_path / "source.json"
    manifest.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "episode_uid": "abc",
                        "root": str(raw),
                        "run_uids": ["run"],
                        "input_evidence": {
                            "control": {"path": source.name, "sha256": hashlib.sha256(content).hexdigest()}
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Use --supervision"):
        prepare(manifest, tmp_path / "legacy")
    prepared = tmp_path / "prepared"
    report = prepare(manifest, prepared, supervision=HANDOFF_CONTRACT)
    for contract in report["contracts"]:
        assert contract["supervision"] == HANDOFF_CONTRACT
        with np.load(prepared / contract["name"] / "abc.npz", allow_pickle=False) as cache:
            assert cache["supervised"].tolist() == [False, True]
            assert cache["windows"][:, :, -1].sum(axis=1).tolist() == [1, 2]
            assert np.isnan(cache["labels"][0])
    assert all(e["alignment_rows"] == 1 and e["supervised_alignment"] == 0 for e in report["episodes"])
    assert (source.read_bytes(), source.stat().st_mtime_ns) == (content, mtime)
