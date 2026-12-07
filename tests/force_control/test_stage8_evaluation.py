"""Force, motion, action source and trial denominators for formal evaluation."""

import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from examples.force_teacher.stage8.evaluation import OUTCOMES, compare, evaluate, score
from examples.force_teacher.stage8.evaluation_inputs import (
    LEGACY_RECEIPT,
    collection_trial,
    main as evaluate_campaign,
    motion,
    point,
    synthetic_examples,
    target,
    trial_base,
)
from lerobot.force_student.pilot_data import sha256_file


def complete(id="one", n=15, force=5.0):
    r = trial_base(
        id,
        "session",
        "simulation",
        "hold at 5 N",
        {"name": "same", "backbone": "V0", "feedback": "B2", "tactile_history": "100ms"},
    )
    r.update(
        force_max_age_ms=50.0,
        completion_status="finished",
        force_window_complete=True,
        regrasp_verified=True,
        expected_sample_range=[0, n],
        outcome_source="synthetic verified outcomes",
        outcomes={k: (k in OUTCOMES[:4]) for k in OUTCOMES},
    )
    r["targets"] = [target(1, 1, "first", 5.0, 5.0, "instruction", "local Owner")]
    r["samples"] = [
        point(i, 1 + i * 20_000_000, "transport", True, 1 + i * 20_000_000, 1 + i * 20_000_000, force, force)
        for i in range(n)
    ]
    return r


def test_wrong_effective_target_and_missing_head_are_distinct():
    r = complete(force=3.0)
    r["targets"][0].update(predicted_N=3.0, prediction_source="model/head", effective_N=3.0)
    x = score(r, required_band_fraction=0.95)
    assert x["trial_force_mae_N"] == 0 and x["segments"][0]["mae_vs_language_N"] == 2.0
    assert x["manipulation_success"] is True and x["force_task_success"] is False
    r = complete()
    r["targets"][0].update(predicted_N=None, effective_N=None, effective_source=None)
    x = score(r, required_band_fraction=0.95)
    assert x["trial_force_mae_N"] is None and x["requested_force_pass"] is True
    assert x["segments"][0]["source"]["predicted_N"] is None


def test_gap_and_future_force_never_certify_unobserved_dwell_or_task_success():
    r = complete(n=4)
    for p, i in zip(r["samples"], (0, 1, 100, 101), strict=True):
        p.update(
            row_index=i, at_ns=1 + i * 20_000_000, force_ns=1 + i * 20_000_000, arrival_ns=1 + i * 20_000_000
        )
    x = score(r, required_band_fraction=0.95)
    assert x["requested_force_pass"] is None and x["force_task_success"] is None
    assert x["segments"][0]["settling_entry_s"] is None
    r = complete()
    r["samples"][8]["arrival_ns"] += 50_000_000
    x = score(r, required_band_fraction=0.95)
    assert x["segments"][0]["valid_measurement_ticks"] == 14
    assert x["segments"][0]["settling_dwell_confirmed_s"] is None and x["force_task_success"] is None


def test_physical_task_requires_independent_outcomes_and_force_rule():
    r = complete()
    assert score(r)["force_task_success"] is None
    assert score(r, required_band_fraction=0.95)["force_task_success"] is True
    r["outcomes"]["released_correctly"] = None
    assert score(r, required_band_fraction=0.95)["force_task_success"] is None
    r["outcomes"]["protective_stop"] = True
    assert score(r, required_band_fraction=0.95)["force_task_success"] is False


def test_force_setpoint_decrease_has_its_own_overshoot_and_settling_origin():
    r = complete(n=28)
    at = r["samples"][10]["at_ns"]
    r["targets"].append(target(at, 2, "first", 3.0, 3.0, "updated speech", "Owner v2"))
    for i, p in enumerate(r["samples"][10:]):
        p["left_N"] = p["right_N"] = 2.0 if i < 3 else 3.0
    a, b = score(r)["segments"]
    assert b["step_overshoot_N"] == 1.0 and b["overforce_N"] == 0.0
    assert b["settling_entry_s"] == pytest.approx(0.06) and b["settling_dwell_confirmed_s"] == pytest.approx(
        0.26
    )


def test_confirmed_return_is_different_from_effective_recovery_and_from_additional_regrasps():
    x = evaluate(synthetic_examples(), band_N=0.5, dwell_s=0.2, max_gap_s=0.06)
    g = x["groups"][0]
    ev = x["trials"][0]["recovery_events"]
    assert g["attempts"] == g["verified_regrasps"] == 1 and g["independent_markers"] == 2
    assert g["effective_recoveries"] == 1 and [e["return_confirmation_s"] for e in ev] == pytest.approx(
        [0.32, 0.30]
    )
    assert x["trials"][0]["force_task_success"] is False


def test_group_equal_weights_per_attempt_and_aborted_attempt_retained():
    small, large = complete(n=4, force=3.0), complete("two", n=40)
    nomedia = collection_trial(
        {"trial_id": "interrupted", "session_id": "S", "state": "unsaved", "reason": "encoder lost"}
    )
    r = evaluate([small, large, nomedia])
    assert r["groups"][0]["force_mae_trial_mean_N"] == 1.0
    assert r["trials"][-1]["force_task_success"] is False
    assert r["trials"][-1]["native_peak_N"] == {"left": None, "right": None}
    large["independent_id"] = small["independent_id"]
    with pytest.raises(ValueError, match="same grasp"):
        evaluate([small, large])


def test_equal_length_reverse_trajectory_does_not_isolate_feedback():
    a = complete()
    b = deepcopy(a)
    b["trial_id"] = "two"
    b["independent_id"] = "two"
    a["match"] = dict.fromkeys(a["match"], "matched")
    b["match"] = a["match"].copy()
    path = [[float(i)] + [0.0] * 5 for i in range(5)]
    a["arm_motion"] = motion(list(range(5)), path)
    b["arm_motion"] = motion(list(range(5)), list(reversed(path)))
    x = compare(
        score(a),
        score(b),
        allowed_path_fraction=0.01,
        allowed_duration_fraction=0.01,
        allowed_profile_peak_deg=0.2,
    )
    assert (
        x["matched_path_and_duration"]
        and not x["matched_measured_motion"]
        and not x["eligible_for_matched_feedback_contrast"]
    )
    b["arm_motion"] = a["arm_motion"]
    b["method"]["backbone"] = "V1"
    assert not compare(score(a), score(b))["eligible_for_matched_feedback_contrast"]


def test_feedback_contrast_requires_the_same_observed_effective_setpoints_and_transition_times():
    a = complete(n=28)
    a["targets"].append(
        target(a["samples"][8]["at_ns"], 2, "first", 3.0, 3.0, "updated instruction", "Owner v2")
    )
    a["match"] = dict.fromkeys(a["match"], "controlled")
    a["arm_motion"] = motion(list(range(5)), [[float(i)] + [0.0] * 5 for i in range(5)])
    a = score(a)
    b = deepcopy(a)
    b["trial_id"] = "other"
    b["target_schedule_origin_ns"] += 4_000_000_000
    for segment in b["segments"]:
        segment["source"]["at_ns"] += 4_000_000_000
    assert compare(a, b)["eligible_for_matched_feedback_contrast"]
    updates = [
        {"effective_N": 4.0},
        {"at_ns": b["segments"][1]["source"]["at_ns"] + 400_000_000},
        {"at_ns": None},
        {"effective_N": None},
        {"effective_source": None},
    ]
    for change in updates:
        changed = deepcopy(b)
        changed["segments"][1]["source"].update(change)
        pair = compare(a, changed)
        assert not pair["eligible_for_matched_feedback_contrast"]
        assert pair["unmatched"] == ["effective_target_schedule"]
    b["target_schedule_origin_ns"] = None
    assert compare(a, b)["matched_effective_target_schedule"] is None


def test_real_b4_saved_trial_enters_common_campaign_without_modifying_the_recording(tmp_path):
    if not LEGACY_RECEIPT.is_file():
        pytest.skip("Published Stage 8 B4 historical acceptance receipt is unavailable")
    source = json.loads(LEGACY_RECEIPT.read_bytes())
    root = Path(source["source"])
    if not root.is_dir():
        pytest.skip("The immutable original B601 recording is not mounted")

    def snapshot():
        return {
            p.relative_to(root): (p.stat().st_mtime_ns, sha256_file(p))
            for p in root.rglob("*")
            if p.is_file()
        }

    original = snapshot()
    a = source["evaluation_trial"]
    audit = tmp_path / "b4-campaign.json"
    absent = {"trial_id": "unsaved", "session_id": "offline", "state": "unsaved", "reason": "encoder lost"}
    broken = {
        "trial_id": "invalid",
        "session_id": "offline",
        "state": "saved",
        "technical_valid": False,
        "gaps": ["raw acquisition unreadable"],
    }
    audit.write_text(
        json.dumps(
            {"schema": "stage8_collection_audit_v1", "trials": [a, absent, broken, {"state": "planned"}]}
        )
    )
    evaluate_campaign(audit, tmp_path)
    saved, unsaved, invalid = json.loads((tmp_path / "evaluation.json").read_bytes())["trials"]
    (record, *_) = json.loads((tmp_path / "trial_inputs.json").read_bytes())
    assert record["instruction"] == a["raw_instruction"]
    assert [p["row_index"] for p in record["samples"]] == list(range(414, 1806))
    assert [p["frame_index"] for p in record["samples"]] == list(range(1392))
    assert len(record["native"]) == saved["native_valid_pairs"] == 11136
    assert saved["valid_force_ticks"] == 465 and saved["trial_force_mae_N"] == pytest.approx(
        0.4127063180430109
    )
    assert list(saved["native_peak_N"].values()) == a["native_peak_left_right_N"]
    assert saved["data_reference"]["unlinked_control_rows"] == 1
    assert not saved["data_reference"]["missing_control_ticks_for_saved_frames"]
    assert saved["data_reference"]["recorded_overall_outcome"] == "success"
    assert saved["force_task_success"] is None and saved["recovery_events"] == []
    condition = saved["segments"][0]["source"]
    assert condition["language_N"] == condition["effective_N"] == 5.0 and condition["predicted_N"] is None
    assert unsaved["failure_reason"] == "encoder lost" and unsaved["force_task_success"] is False
    assert invalid["valid_force_ticks"] == 0 and invalid["trial_force_mae_N"] is None
    assert invalid["data_reference"]["collection_quality_gaps"] == ["raw acquisition unreadable"]
    assert invalid["force_task_success"] is None
    with pytest.raises(ValueError, match="original control"):
        collection_trial({**a, "control_sha256": "0" * 64})
    with pytest.raises(ValueError, match="outside"):
        evaluate_campaign(audit, root / "evaluation")
    assert snapshot() == original


def test_collection_keeps_true_missing_cycles_and_null_native_attempts(tmp_path, monkeypatch):
    uid = str(uuid4())
    source = tmp_path / "teacher" / uid
    source.mkdir(parents=True)
    frames, controls = [], []
    for i in range(15):
        tick = 400 + i + (i >= 4)
        at = 1 + i * 20_000_000
        frames.append(
            {"control_tick_id": tick, "frame_index": i, "decision_anchor_ns": at, "state_deg": [0.0] * 7}
        )
        if i != 8:
            controls.append(
                {
                    "tick_id": tick,
                    "run_uid": "offline",
                    "decision_anchor_ns": at,
                    "feedback_stage": "force_feedback",
                    "force_valid": True,
                    "force_left_N": 5.0,
                    "force_right_N": 5.0,
                    "force_timestamp_ns": at,
                    "force_arrival_timestamp_ns": at,
                    "target_version": 1,
                    "force_target_effective_N": 5.0,
                }
            )
    files = {}
    for kind, rows in [("frames", frames), ("control", controls)]:
        path = source / (kind + ".jsonl")
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        files[kind] = {"sha256": sha256_file(path)}
    manifest = tmp_path / "meta/teacher_episodes" / (uid + ".json")
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "episode_uid": uid,
                "files": files,
                "config": {"task": "5 N"},
                "task_result": "unknown",
                "force_instance": "fixture",
                "provenance": {
                    "run_config": {"safety": {"force_max_age_ms": 50}, "runtime": {"control_hz": 50}}
                },
            }
        )
    )
    reader = Mock()
    reader.return_value.read_raw.return_value = [
        {
            "timestamp_ns": 0,
            "is_valid": True,
            "values": {"left.normal_force": 1.0, "right.normal_force": 2.0},
        },
        {"timestamp_ns": 1, "is_valid": False, "values": None},
        {
            "timestamp_ns": 2,
            "is_valid": False,
            "values": {"left.normal_force": 100.0, "right.normal_force": 120.0},
        },
        {"timestamp_ns": 3, "is_valid": True, "values": {"left.normal_force": float("nan")}},
        {"timestamp_ns": 4, "is_valid": True},
    ]
    monkeypatch.setattr("examples.force_teacher.stage8.evaluation_inputs.SensorStreamReader", reader)
    rec = collection_trial(
        {
            "trial_id": "fixture",
            "run_uid": "offline",
            "session_id": "offline",
            "state": "saved",
            "technical_valid": True,
            "dataset": str(tmp_path),
            "episode_uid": uid,
            "raw_instruction": "5 N",
            "bindings": [
                {"start": 0, "stop": 15, "object_targets_N": {"fixture": 5.0}, "active_object": "fixture"}
            ],
            **{k + "_sha256": v["sha256"] for k, v in files.items()},
        }
    )
    json.dumps(rec, allow_nan=False)
    assert rec["data_reference"]["missing_control_ticks_for_saved_frames"] == [409]
    assert not rec["samples"][8]["control_observed"] and rec["samples"][8]["left_N"] is None
    rec.update(force_window_complete=True, expected_sample_range=[400, 416])
    result = score(rec, required_band_fraction=0.95)
    assert result["native_acquisition_attempts"] == 5 and result["native_invalid_or_incomplete_pairs"] == 4
    assert result["native_peak_N"] == {"left": 1.0, "right": 2.0}
    assert result["valid_force_ticks"] == 14 and not result["observed_control_log_contiguous"]
    assert (
        result["requested_force_pass"] is None and result["segments"][0]["settling_dwell_confirmed_s"] is None
    )


def test_planned_only_campaign_has_no_attempt_or_measured_outcome(tmp_path):
    audit = tmp_path / "b4-campaign.json"
    audit.write_text(json.dumps({"schema": "stage8_collection_audit_v1", "trials": [{"state": "planned"}]}))
    evaluate_campaign(audit, tmp_path)
    report = json.loads((tmp_path / "evaluation.json").read_bytes())
    assert report["trials"] == report["groups"] == report["matched_comparisons"] == []
