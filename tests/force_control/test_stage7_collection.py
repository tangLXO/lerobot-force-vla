"""Independent regrasp accounting, source isolation and causal event-quality regression checks."""

import json
import sqlite3
import time
from collections import Counter
from contextlib import closing

import pytest

from examples.force_teacher.stage7 import (
    collection as cli,
    collection_fixture,
    collection_plan,
    collection_qc,
)


@pytest.fixture
def plan():
    return collection_plan.read(cli.DEFAULT_PLAN)


def test_pilot_schedule_uses_two_sessions_and_five_grasps_per_instance(plan):
    settings = collection_plan.read(cli.SETTINGS)
    rows = collection_plan.schedule(plan, settings)
    assert rows == collection_plan.schedule(plan, settings)
    assert Counter(r["object_id"] for r in rows) == {"lookalike-01": 5, "lookalike-02": 5}
    assert Counter(r["family"] for r in rows) == {"A": 4, "B": 6}
    assert {r["session_id"] for r in rows} == {"pilot-01", "pilot-02"}
    assert all(r["role"] == "development" and r["target_N"] is None for r in rows)


@pytest.mark.parametrize(
    "field,value",
    [("target", "outside_limits"), ("object_id", "held-instance"), ("contact_condition_id", "offset")],
)
def test_targets_and_reserved_groups_cannot_leak(plan, field, value):
    if field == "target":
        plan["targets_N"][value] = 20
    plan["tasks"][0][field] = value
    with pytest.raises(ValueError, match="limits|crosses split"):
        collection_plan.schedule(plan, collection_plan.read(cli.SETTINGS))


def test_unset_target_fails_and_existing_ledger_is_preserved(plan, tmp_path):
    db_path = tmp_path / "pilot.db"
    collection_plan.create_log(db_path, cli.DEFAULT_PLAN, cli.SETTINGS)
    first = collection_plan.schedule(plan, collection_plan.read(cli.SETTINGS))[0]["trial_id"]
    with closing(collection_plan.connect(db_path)) as db, db, pytest.raises(ValueError, match="target"):
        collection_plan.begin(db, first, "researcher")
    with pytest.raises(FileExistsError):
        collection_plan.create_log(db_path, cli.DEFAULT_PLAN, cli.SETTINGS)


def test_real_cli_preserves_failed_and_unclosed_attempts(plan, tmp_path):
    plan["targets_N"]["common"] = 5
    plan_path, db_path, report = (tmp_path / n for n in ["sheet.json", "ledger.sqlite", "qc.json"])
    plan_path.write_text(json.dumps(plan), encoding="utf8")
    assert cli.main(["init", "--db", str(db_path), "--plan", str(plan_path)]) == 0
    tasks = collection_plan.schedule(plan, collection_plan.read(cli.SETTINGS))
    session, other = (r["trial_id"] for r in tasks[:2])
    args = ["--db", str(db_path), "--trial", session]
    assert cli.main(["begin", *args, "--operator", "reviewer"]) == 0
    with closing(collection_plan.connect(db_path)) as db:
        with db:
            collection_plan.mark(
                db, session, "1", "this-grasp", 0, "injected disturbance", "under", time.perf_counter_ns()
            )
        with db, pytest.raises(sqlite3.IntegrityError):
            collection_plan.mark(
                db, session, "1", "this-grasp", 0, "duplicate", "under", time.perf_counter_ns()
            )
    assert (
        cli.main(
            [
                "finish",
                *args,
                "--state",
                "unsaved",
                "--reason",
                "encoder stopped",
                "--regrasp-evidence",
                "fixture-session: operator reset #1",
            ]
        )
        == 0
    )
    assert cli.main(["begin", "--db", str(db_path), "--trial", other, "--operator", "reviewer"]) == 0
    assert cli.main(["audit", "--db", str(db_path), "--output", str(report)]) == 0
    summary = collection_plan.read(report)["summary"]
    assert (summary["started"], summary["confirmed_independent_regrasps"], summary["recording_valid"]) == (
        2,
        1,
        0,
    )
    assert summary["states"] == {"unsaved": 1, "started": 1, "planned": 8}
    assert summary["stamped_nonsham_events"] == 1 and summary["effective_recovery_events"] == 0
    assert cli.main(["begin", *args, "--operator", "reviewer"]) == 2


def test_recovery_requires_stable_force_action_and_visual_retention():
    result = collection_fixture.run()
    assert (result["sensor_pairs"], result["action_frames"], result["independent_grasps"]) == (800, 100, 1)
    under, over = result["events"]
    assert under["effective_recovery"] and over["returned_to_band"] and over["adverse_events"] == ["drop"]
    assert not over["effective_recovery"]


@pytest.mark.parametrize(
    "change,status",
    [
        ("no_baseline", "missing_independent_stable_baseline"),
        ("wrong_direction", "no_direction_matched_submitted_correction"),
        ("missing_tick", "missing_contiguous_feedback_or_target_changed"),
        ("wrong_grasp", "marker_and_review_disagree"),
        ("not_reviewed", "missing_reviewed_interval"),
        ("outside", "outside_recording"),
    ],
)
def test_recovery_gaps_exclude_a_plausible_but_unverified_event(change, status):
    frames, rows, labels, markers, rules, host, native = collection_fixture.signals()
    if change == "no_baseline":
        rows[12]["force_mean_N"] = 3
    elif change == "wrong_direction":
        for r in rows[18:24]:
            r["u_label_deg_s"] = -1
    elif change == "missing_tick":
        rows[23]["action_label_valid"] = False
    elif change == "wrong_grasp":
        markers[0]["grasp_id"] = "another-grasp"
    elif change == "not_reviewed":
        labels["recovery"].pop(0)
    else:
        markers[0]["marker_ns"] = frames[0]["decision_anchor_ns"] - 1
    first = collection_qc.recovery_evidence(frames, rows, labels, markers, rules, host, native)[0]
    assert first["status"] == status and not first["eligible"]


def test_short_between_frame_force_excursions_prevent_sustained_return():
    *rest, native = collection_fixture.signals()
    for frame in range(24, 45):
        native[2][frame * 8 + 2] = 7.0
    first = collection_qc.recovery_evidence(*rest, native)[0]
    assert first["eligible"] and not first["returned_to_band"] and not first["effective_recovery"]


def test_disturbances_are_separate_from_control_error_and_cannot_be_counted_twice():
    frames, rows, labels, markers, rules, host, native = collection_fixture.signals()
    scored = collection_qc.recovery_evidence(frames, rows, labels, markers[1:], rules, host, native)
    assert [r["status"] for r in scored] == ["observed_without_verified_recovery", "no_independent_marker"]
    with pytest.raises(ValueError, match="duplicate independent event ID"):
        collection_qc.recovery_evidence(frames, rows, labels, [markers[0], *markers], rules, host, native)
    markers[0]["host"] = "other-clock"
    with pytest.raises(ValueError, match="another workstation"):
        collection_qc.recovery_evidence(frames, rows, labels, markers, rules, host, native)


def test_controlled_dwell_excludes_changing_submitted_or_measured_arm_motion():
    frames, rows, _, _, rules, _, _ = collection_fixture.signals()
    for i, frame in enumerate(frames):
        frame.update(
            tactile_N=[5, 5], state_deg=[1.0] * 7, joint_feedback=[{"receive_timestamp_ns": i + 1}] * 7
        )
    for r in rows:
        r.update(q_measured_deg=0, q_sent_deg=0, close_sign=1)
    span = {
        "start": 0,
        "stop": 30,
        "value": "fixed_dwell",
        "object": "toy",
        "source": "dual_camera_review",
        "evidence": "synthetic immobile fixture",
        "grasp_id": "one",
        "task_version": 0,
    }
    labels = {"stages": [], "events": [], "acquisition_intervals": [span]}
    assigned = {"object_id": "toy"}
    for row in rows:
        row.update(gripper_action_source="teleop", label_valid=False)
    assert collection_qc.motion_phases(frames, rows, labels, assigned, rules) == {"fixed_dwell": [0]}
    rows[10]["q_sent_deg"] = 1
    assert collection_qc.motion_phases(frames, rows, labels, assigned, rules) == {}
    rows[10]["q_sent_deg"] = 0
    frames[10]["state_deg"][2] = -5
    assert collection_qc.motion_phases(frames, rows, labels, assigned, rules) == {}


def test_qc_keeps_corrupt_saved_attempt_and_readonly_dataset_tree(plan, tmp_path):
    plan["targets_N"]["common"] = 5
    plan_path, db_path = tmp_path / "plan.json", tmp_path / "log.db"
    plan_path.write_text(json.dumps(plan))
    collection_plan.create_log(db_path, plan_path, cli.SETTINGS)
    ds, labels = tmp_path / "dataset", tmp_path / "labels.json"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta/info.json").write_text("{}")
    uid = "0ac3c9de-f15f-4f0c-8520-23629c73c002"
    trial = collection_plan.schedule(plan, collection_plan.read(cli.SETTINGS))[0]
    with closing(collection_plan.connect(db_path)) as db, db:
        collection_plan.begin(db, trial["trial_id"], "operator")
        collection_plan.finish(
            db, trial["trial_id"], "saved", "saved by operator", "fresh attempt #1", ds, uid, labels
        )
    before = {p: p.stat().st_mtime_ns for p in ds.rglob("*")}
    report = tmp_path / "audit.json"
    assert cli.main(["audit", "--db", str(db_path), "--output", str(report)]) == 1
    result = collection_plan.read(report)
    assert result["summary"]["started"] == 1 and result["summary"]["recording_valid"] == 0
    failed = [r for r in result["attempts"] if r["state"] == "saved"]
    assert len(failed) == 1 and failed[0]["gaps"]
    assert cli.main(["schedule", "--output", str(ds / "meta/unsafe.json")]) == 2
    assert before == {p: p.stat().st_mtime_ns for p in ds.rglob("*")}


def test_release_before_placement_is_not_a_complete_task():
    found = {"grasp": [5], "carry": [12], "placing": [30], "release": [18]}
    required = ["grasp", "carry", "placing", "release"]
    assert not collection_qc.phases_in_order(found, required)
    found["release"].append(32)
    assert collection_qc.phases_in_order(found, required)


@pytest.mark.parametrize(
    "changed,error",
    [
        (None, None),
        ("source_ns", "source clock"),
        ("permission", "independent permission"),
        ("increment", "reconstruct"),
        ("object", "another grasp"),
    ],
)
def test_official_task_interface_bound_to_source_observation(changed, error):
    from examples.force_teacher.stage7.collection_handoff import compare_example
    from lerobot.force_control.async_plan import Attempt
    from lerobot.force_student.task_condition import TaskCondition, TaskIntent

    m = {"episode_uid": "grasp", "config": {"object_id": "test-object"}}
    f = {"frame_index": 7, "control_tick_id": 17, "decision_anchor_ns": 20, "tactile_N": [2.0, 3.0]}
    c = {
        "run_uid": "run",
        "tick_id": 17,
        "decision_anchor_ns": 20,
        "gripper_action_source": "teacher",
        "feedback_stage": "force_feedback",
        "force_target_effective_N": 3.0,
        "send_status": "submitted",
        "label_valid": True,
        "action_label_valid": True,
        "close_sign": -1,
        "q_prev_sent_deg": -1.0,
        "q_measured_deg": -2.0,
        "q_sent_deg": -1.5,
    }
    intent = TaskIntent(
        Attempt("task", 0, "grasp", 0, "test-object"),
        7,
        20,
        "mocked_teacher",
        TaskCondition("C0", 3.0),
        "force_feedback",
        None,
        None,
    )
    s = {
        "intent": intent.to_payload(),
        "run_uid": "run",
        "tick_id": 17,
        "frame_index": 7,
        "close_sign": -1,
        "previous_submitted_deg": -1.0,
        "current_measured_deg": -2.0,
        "current_tactile_N": [2.0, 3.0],
        "delta_close_deg": 0.5,
        "submitted_deg": -1.5,
    }
    if changed == "source_ns":
        s["intent"]["source_ns"] += 1
    elif changed == "permission":
        s["intent"]["release_probability"] = 1.0
    elif changed == "increment":
        s["delta_close_deg"] *= -1
    elif changed == "object":
        s["intent"]["attempt"]["object_id"] = "other"
    if error:
        with pytest.raises(ValueError, match=error):
            compare_example(s, m, f, c)
    else:
        assert compare_example(s, m, f, c)["submission_reconstruction_error_deg"] == 0.0


def test_grouped_attempt_denominators_and_two_events_in_one_grasp(plan):
    assignment = collection_plan.schedule(plan, collection_plan.read(cli.SETTINGS))[0]
    events = collection_fixture.run()["events"]
    good = {
        **assignment,
        "state": "saved",
        "regrasp_evidence": "job-1/cam-2",
        "technical_valid": True,
        "gaps": [],
        "phases": ["carry"],
        "recovery": events,
        "recorded_task_outcome": "failure",
        "markers": [{"direction": "under"}, {"direction": "over"}],
    }
    failed_save = {
        **good,
        "state": "unsaved",
        "regrasp_evidence": None,
        "technical_valid": False,
        "phases": [],
        "recovery": [],
        "recorded_task_outcome": "unknown",
        "markers": [],
    }
    summary = collection_qc.summarize([good, failed_save])
    assert (
        summary["started"],
        summary["confirmed_independent_regrasps"],
        summary["eligible_recovery_events"],
        summary["effective_recovery_events"],
        summary["regrasps_with_effective_recovery"],
    ) == (2, 1, 2, 1, 1)
    assert summary["successful_demos_with_all_requested_evidence"] == 0
    assert summary["by_condition"][0]["effective_by_direction"] == {"under": 1}


def test_same_regrasp_reference_cannot_be_reused_across_roles(plan, tmp_path):
    plan["targets_N"]["common"] = 5
    plan["tasks"][0]["counts"]["train-future"] = 1
    plan_path, db_path = tmp_path / "plan.json", tmp_path / "ledger.sqlite"
    plan_path.write_text(json.dumps(plan), encoding="utf8")
    collection_plan.create_log(db_path, plan_path, cli.SETTINGS)
    sheet = collection_plan.schedule(plan, collection_plan.read(cli.SETTINGS))
    selected = [next(row for row in sheet if row["role"] == role) for role in ("development", "train")]
    with closing(collection_plan.connect(db_path)) as db:
        for row in selected:
            with db:
                collection_plan.begin(db, row["trial_id"], "reviewer")
                collection_plan.finish(
                    db,
                    row["trial_id"],
                    "unsaved",
                    "no frames",
                    "same log: same physical attempt",
                    None,
                    None,
                    None,
                    "failure",
                    "dropped at camera marker x",
                )
        campaign = collection_qc.campaign(db)
    assert campaign["summary"]["confirmed_independent_regrasps"] == 0
    assert campaign["summary"]["observed_task_outcomes"] == {"failure": 2}
    assert all(r["duplicate_recording"] for r in campaign["attempts"] if r["state"] == "unsaved")


def test_complete_registered_skill_trial_through_cli_with_injected_sensor_data(plan, tmp_path, monkeypatch):
    frames, rows, review, markers, _, _, native = collection_fixture.signals()
    plan["targets_N"]["common"] = 5
    task = next(t for t in plan["tasks"] if t["id"] == "hard-under")
    task["required_recovery"] = ["under", "over"]
    plan["tasks"] = [task]
    plan_path, db_path, root, note, report = (
        tmp_path / n for n in ("plan.json", "ledger", "input", "labels", "report")
    )
    plan_path.write_text(json.dumps(plan))
    assert cli.main(["init", "--plan", str(plan_path), "--db", str(db_path)]) == 0
    assignment = collection_plan.schedule(plan, collection_plan.read(cli.SETTINGS))[0]
    trial_id, obj = assignment["trial_id"], assignment["object_id"]
    uid = "0ac3c9de-f15f-4f0c-8520-23629c73c002"
    args = ["--db", str(db_path), "--trial", trial_id]
    clock = [frames[0]["decision_anchor_ns"] - 1]
    monkeypatch.setattr(collection_plan.time, "perf_counter_ns", lambda: clock[0])
    assert cli.main(["begin", *args, "--operator", "synthetic operator"]) == 0
    for ev in markers:
        clock[0] = ev["marker_ns"]
        with closing(collection_plan.connect(db_path)) as db, db:
            collection_plan.mark(
                db,
                trial_id,
                ev["event_id"],
                ev["grasp_id"],
                ev["task_version"],
                ev["cause"],
                ev["direction"],
                clock[0],
            )
    context = {
        "schema": "b601_collection_companion_v1",
        "episode_uid": uid,
        "run_uid": "sim-run",
        "control_sha256": "1" * 64,
        "frames_sha256": "2" * 64,
        "raw_instruction": "synthetic hold",
        "task_outcome": "failure",
        "force_claim": "none",
        "bindings": [],
        "stages": [],
        "authorization": [],
        "release": [],
        "events": [],
        "recovery": [],
    }
    monkeypatch.setattr(collection_qc, "recording", lambda *unused: ({}, [], [], context.copy()))
    assert (
        cli.main(["companion", *args, "--dataset", str(root), "--episode-uid", uid, "--output", str(note)])
        == 0
    )
    labels = collection_plan.read(note)
    assert labels["role"] == "development" and labels["purposes"] == ["recovery"]
    for event in [*review["recovery"], *review["events"]]:
        event["object"] = obj
    labels.update(recovery=review["recovery"], events=review["events"])
    labels["acquisition_contact_review"] = {
        **assignment["contact"],
        "object": obj,
        "contact_condition_id": assignment["contact_condition_id"],
        "source": "dual_camera_review",
        "evidence": "synthetic grasp-point confirmation",
    }
    labels["acquisition_intervals"] = [
        {
            "start": 35,
            "stop": 50,
            "value": "steady_hold",
            "object": obj,
            "grasp_id": "one-grasp",
            "task_version": 2,
            "source": "dual_camera_review",
            "evidence": "synthetic hold",
        }
    ]
    note.write_text(json.dumps(labels))
    for i, (f, r) in enumerate(zip(frames, rows, strict=True)):
        f.update(control_tick_id=i, tactile_N=[r["force_mean_N"]] * 2, state_deg=[1.0] * 7)
        r.update(q_measured_deg=0, q_sent_deg=0, close_sign=1)
    info = {k: assignment[k] for k in ("object_id", "contact_condition_id", "teacher", "target_N")}
    info.update(
        technical_valid=True,
        observed_effective_targets_N=[5],
        native_peak_left_right_N=[6, 6],
        submitted_axes_outside_recorded_limits=[],
        largest_native_interval_ms=2.5,
        recorded_task_outcome="failure",
        episode_uid=uid,
        run_uid=context["run_uid"],
        frames_sha256=context["frames_sha256"],
        control_sha256=context["control_sha256"],
    )
    run = {
        "safety": {"hard_force_limit_left_N": 10, "hard_force_limit_right_N": 10, "force_max_age_ms": 50},
        "teacher": {"target_min_N": 0, "target_max_N": 10},
    }
    monkeypatch.setattr(collection_qc, "capture", lambda *unused: (info, frames, rows, context, run, native))
    clock[0] = frames[-1]["decision_anchor_ns"] + 1
    assert (
        cli.main(
            [
                "finish",
                *args,
                "--state",
                "saved",
                "--dataset",
                str(root),
                "--episode-uid",
                uid,
                "--labels",
                str(note),
                "--reason",
                "saved fixture",
                "--regrasp-evidence",
                "mock1",
                "--operator-outcome",
                "failure",
                "--outcome-note",
                "fixture drop",
            ]
        )
        == 0
    )
    assert cli.main(["audit", "--db", str(db_path), "--output", str(report)]) == 0
    summary = collection_plan.read(report)["summary"]
    assert summary["coverage_status"] == "all_registered_trials_have_requested_evidence"
    assert summary["phase_coverage_regrasps"]["steady_hold"] == 1
    assert summary["effective_recovery_events"] == 1 and summary["eligible_recovery_events"] == 2
    assert summary["successful_demos_with_all_requested_evidence"] == 0
    # The same genuine-looking record outside the capture time cannot be rebound to the attempt.
    frames[0]["decision_anchor_ns"] -= 2
    assert cli.main(["audit", "--db", str(db_path), "--output", str(report)]) == 1
    assert "outside registered attempt" in collection_plan.read(report)["attempts"][0]["gaps"][0]
