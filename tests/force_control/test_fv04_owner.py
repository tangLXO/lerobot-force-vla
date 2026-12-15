"""Receipt integrity and fault injections use only the pure CPU FV04 fixture."""

import copy
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from lerobot.force_control.async_plan import Attempt
from lerobot.force_student.fv04 import SHARED, WIDTH, FeedbackNet, Scales, specification
from lerobot.force_student.fv04_scoring import score_attempt
from lerobot.force_student.portable_feedback import (
    FORCE_DEFINITION,
    FeedbackContract,
    PortableCondition,
    PortableTask,
    SourceStamp,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("dt", [0.02, 0.014, 0.027])
def test_rate_and_displacement_go_through_exactly_one_conversion(sign, dt):
    attempt = Attempt("grasp", 1, "test", 1, "cup")
    stamp = SourceStamp(attempt, 1, 10, 110, "oracle")
    task = PortableTask(
        stamp,
        "lift",
        "carry",
        "force_feedback",
        1.0,
        0.0,
        PortableCondition("C0", "external", 3.0, FORCE_DEFINITION),
    )

    def reference(unit, value):
        return (
            FeedbackContract("fixture", unit)
            .propose(task, None, active=attempt, now_ns=45, dt_s=dt, predict=lambda *_: value)
            .absolute_target(-214.0, sign)
        )

    assert reference("delta_deg_per_decision", 0.01) == pytest.approx(-214 + sign * 0.01)
    assert reference("velocity_deg_s", 0.5) == pytest.approx(-214 + sign * 0.5 * dt)
    assert reference("velocity_deg_s", 0.01 / dt) == reference("delta_deg_per_decision", 0.01)


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    base = tmp_path_factory.mktemp("fv04")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.syspath_prepend(str(ROOT / "examples/force_student"))
    entry = importlib.import_module("fv04_owner")
    # The unit fixture uses synthetic weights and must run from a source archive without Git.
    monkeypatch.setattr(entry, "revision", lambda: "unit-test")
    spec = json.loads((ROOT / "research/tasks/FV-04-TRAIN-EVAL/classics/classics.json").read_bytes())
    entry.save_json(base / "classics.json", spec)
    method = "MLP-Summary"
    net = FeedbackNet(method, Scales(torch.zeros(WIDTH), torch.ones(WIDTH), 0.01, 1.0), normalization=SHARED)
    for param in net.parameters():
        param.data.zero_()
    checkpoint = base / "fixture.pt"
    torch.save(
        {
            "specification": specification(method, SHARED),
            "model": net.state_dict(),
            "provenance": {"source": "unit-test", "epoch": 1, "seed": 1},
        },
        checkpoint,
    )
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        runs = {
            case: entry.exercise(base, base / "results", method, checkpoint, case) for case in entry.CASES
        }
        yield entry, base / "results" / method, runs
    finally:
        torch.set_num_threads(threads)
        monkeypatch.undo()


def read_run(directory, case):
    path = directory / case
    return (
        [json.loads(line) for line in (path / "control.jsonl").read_text().splitlines()],
        list(pd.read_csv(path / "raw.csv", float_precision="round_trip").itertuples(index=False, name=None)),
    )


def test_permission_before_contact_and_before_commit(fixture):
    _, directory, results = fixture
    for case in ("no_authorization", "late_authorization", "invalid_contact", "expired_start", "no_contact"):
        assert results[case]["score"]["status"] == "not_started"
    assert "authorization expired" in str(results["expired_start"]["score"]["failures"])
    assert results["reset_unknown"]["score"]["status"] == "reset_failed"
    for case in ("revoked", "no_submit", "expired_before_write", "unknown", "late_write", "late_return"):
        score = results[case]["score"]
        assert score["control_granted_ns"] and score["first_submit_ns"] is None
        assert score["diagnostic"]["observed_mae_N"] is None and not score["intervention"]
        injection = results[case]["injection"]
        assert injection["reference_before"] == injection["reference_after"]
        assert injection["position_calls"] == int(case in ("unknown", "late_write", "late_return"))
    for case in ("unknown", "late_write", "expired_before_write", "late_return"):
        item = results[case]["injection"]
        assert item["deadline"] == item["deadline_passed"]
    assert results["unknown"]["injection"]["receipt"][0]["write_completed_ns"] is None
    late = results["late_write"]["injection"]
    assert late["receipt"][0]["write_completed_ns"] > late["deadline"]
    assert results["shadow"]["score"]["first_submit_ns"] is None
    assert results["shadow"]["score"]["intervention"]
    assert results["peak_between"]["score"]["status"] == "incomplete"
    assert results["interrupted"]["score"]["diagnostic"]["coverage"] < 0.4
    assert all(s["shutdown"]["transport_closed"] for s in results.values())
    rows, _ = read_run(directory, "normal")
    score = results["normal"]["score"]
    row = rows[score["first_tick"]]
    assert score["complete"] and score["accepted"] == 99 and results["normal"]["input_agreement"] == 99
    assert score["primary"]["end_ns"] == score["diagnostic"]["end_ns"]
    assert (
        score["contact_ns"] < score["contact_available_ns"] < score["reset_decision_ns"] <= score["reset_ns"]
    )
    assert (
        score["reset_ns"]
        < score["first_submit_ns"]
        < min(score["first_angle_ns"], score["diagnostic"]["first_force_ns"])
    )
    assert row["q_sent_deg"] - row["q_prev_sent_deg"] == pytest.approx(0.01)
    assert row["student_prediction"]["rate_deg_s"] == pytest.approx(0.5)
    assert not any(r.get("teacher_active") for r in rows)


def test_complete_arm_submission_and_release(fixture):
    _, directory, results = fixture
    for case in (
        "missing_support",
        "missing_intent",
        "missing_release_permission",
        "circular_support",
        "driver_reverses_release",
    ):
        score = results[case]["score"]
        assert score["complete"] and not score["within_window_fault"]
        assert score["failures"] and not score["events"].get("release_submitted_ns")
    assert not results["partial_arm"]["score"]["first_submit_ns"]
    arm = results["seven_axes"]["score"]
    assert arm["complete"] and arm["events"]["release_submitted_ns"] and arm["task_success"] is None
    rows, _ = read_run(directory, "seven_axes")
    assert all(len(row["per_joint_results"]) == 7 for row in rows if row["send_status"] == "submitted")
    assert rows[-1]["q_sent_deg"] < rows[-1]["q_prev_sent_deg"]
    assert rows[-1]["gripper_action_source"] == "policy"


def test_falsified_or_incomplete_evidence_cannot_pass(fixture):
    entry, directory, results = fixture
    original, raw = read_run(directory, "seven_axes")
    ident = results["seven_axes"]["identity"]
    assert score_attempt(original, raw, entry.WINDOW, ident)["complete"]

    def cannot_pass(rows, samples=raw):
        assert not score_attempt(rows, samples, entry.WINDOW, ident)["complete"]

    cannot_pass(original[:11] + original[-2:])
    cannot_pass(original, raw[:360] + raw[412:])
    cannot_pass(original, [(seq, t, a, lft + 1, rgt) for seq, t, a, lft, rgt in raw])
    for tick, key, value in [
        (10, "prev_successful_tick_id", 2),
        (10, "student_mode", "shadow"),
        (9, "delta_i_deg", 1),
        (6, "force_target_effective_N", 1.8),
        (10, "action_sources", {}),
        (10, "per_joint_results", original[10]["per_joint_results"][-1:]),
    ]:
        rows = copy.deepcopy(original)
        rows[tick][key] = value
        cannot_pass(rows)
    for key, value in [("write_entered_ns", 10**12), ("write_deadline_ns", 1)]:
        rows = copy.deepcopy(original)
        rows[10]["per_joint_results"][-1][key] = value
        cannot_pass(rows)
    rows = copy.deepcopy(original)
    rows[10]["student_prediction"]["normalization"] = "fv04.masked_train_std/1"
    cannot_pass(rows)


def test_shared_scale_ignores_the_number_of_packets_in_the_last_bin():
    x = np.zeros((128, WIDTH))
    x[:, 23:] = np.random.default_rng(77).normal(size=x[:, 23:].shape)
    for j in range(8):
        x[:, 23 + 7 * j + np.array([2, 4, 6])] = 1
    x[:, [75, 77]] = 0
    std = Scales.fit(x, np.ones(len(x)), normalization=SHARED).std
    assert std[75] == std[68] and std[75] > 0.5
    assert std[77] == std[70] and std[77] > 0.5


def test_expiring_grant_and_multitick_release(fixture):
    _, _, items = fixture
    assert items["consumed_grant"]["score"]["complete"]
    assert items["consumed_grant"]["score"]["events"]["release_submitted_ns"]
    assert items["wrong_arm_scope"]["score"]["failures"]
    assert "release_submitted_ns" not in items["wrong_arm_scope"]["score"]["events"]
    for case in ("withdraw_release", "loss_of_support"):
        score = items[case]["score"]
        events = score["events"]
        assert score["failures"] and score["complete"] and not score["within_window_fault"]
        assert events["release_submitted_ns"] and events["withdrawal_status"] != "submitted"
        assert events["before_withdrawal_deg"] == events["after_withdrawal_deg"]


def test_unselected_native_swaps_and_changed_clock(fixture):
    entry, directory, results = fixture
    original, raw = read_run(directory, "normal")
    ident = results["normal"]["identity"]
    used = {r.get("force_sequence") for r in original}
    unused = [(seq, t, a, left if seq in used or seq < 90 else 5.0, right) for seq, t, a, left, right in raw]
    assert not score_attempt(original, unused, entry.WINDOW, ident)["complete"]
    assert not score_attempt(
        original, raw, entry.WINDOW, {"method": ident["method"], "sha256": ident["sha256"]}
    )["complete"]

    def rescore(rows):
        # Even if corruption happened at acquisition, cross-check independent clocks and sources.
        current = {**ident, "evidence": entry.bind_evidence(rows, raw, entry.WINDOW)}
        return score_attempt(rows, raw, entry.WINDOW, current)

    for tick, key, value in [
        (3, "delta_i_deg", 0.2),
        (8, "send_status", "unknown"),
        (10, "effective_send_deadline_ns", None),
        (10, "adapter_return_ns", 1_240_000_001),
        (11, "q_measured_deg", -99.0),
        (11, "feedback_received_ns", 1_239_999_999),
        (10, "force_mean_N", 3.0),
    ]:
        rows = copy.deepcopy(original)
        rows[tick][key] = value
        assert not rescore(rows)["complete"], key
    rows = copy.deepcopy(original)
    rows[11]["joint_snapshot"]["joints"][0]["is_valid"] = False
    assert not rescore(rows)["complete"]
    for tick, key, value in [
        (10, "control_granted_ns", None),
        (3, "grant_until_ns", 0),
        (9, "expires_ns", 1_199_999_991),
    ]:
        rows = copy.deepcopy(original)
        rows[tick]["fv04"][key] = value
        assert not rescore(rows)["complete"]
    rows = copy.deepcopy(original)
    edge = raw[79]
    rows[9]["fv04"].update(
        contact_sequence=edge[0],
        contact_source_ns=edge[1],
        contact_arrival_ns=edge[2],
        joint_start_ns=edge[2],
    )
    assert not rescore(rows)["complete"]
    rows = copy.deepcopy(original)
    rows[41]["teacher_active"] = True
    changed = rescore(rows)
    assert changed["intervention"] and not changed["complete"]
    assert changed["diagnostic"]["coverage"] < 0.4


def test_bounded_approach_ends_at_first_contact_and_latches_loss():
    from types import SimpleNamespace

    from lerobot.force_student.fv04_online import SingleTarget, SupportedWindow

    w = SupportedWindow(3_000_000_000, 0.1, 8.0, "0" * 64, approach_ns=6_000_000_000)
    controller = SingleTarget()
    controller.context = SimpleNamespace(supported=w)
    controller.end_ns = 6_000_000_000
    owner = SimpleNamespace(
        config=SimpleNamespace(left_feature="l", right_feature="r"),
        safety=SimpleNamespace(
            config=SimpleNamespace(hard_force_limit_left_N=6.0, hard_force_limit_right_N=6.0)
        ),
    )

    def sample(t, v):
        return SimpleNamespace(
            sequence=t, timestamp_ns=t, arrival_timestamp_ns=t + 1, is_valid=True, values={"l": v, "r": v}
        )

    controller.guard_native(sample(100, 0.0), owner)
    assert controller.first_touch is None
    controller.guard_native(sample(200, 0.12), owner)
    assert controller.end_ns == 3_000_000_201
    controller.guard_native(sample(300, 4.6), owner)
    assert controller.first_touch == (201, 200, 200) and controller.deadline_ns == 3_000_000_201
    with pytest.raises(ValueError, match="below supported"):
        controller.guard_native(sample(400, 0.01), owner)
    assert controller.ended and controller.native_fault["sequence"] == 400
    assert controller.native_fault["physical_detachment"] is None
    for value in (0.12, 0.01, 6.0):
        with pytest.raises(ValueError, match="below supported"):
            controller.guard_native(sample(401, value), owner)
        assert controller.native_fault["sequence"] == 400
    for later, reason in (
        (sample(402, 6.0), "native force"),
        (SimpleNamespace(is_valid=False), "Invalid force"),
    ):
        other = SingleTarget()
        other.context = controller.context
        with pytest.raises(ValueError, match=reason):
            other.guard_native(later, owner)
        assert other.ended and other.native_fault is not None


def test_relative_checkpoint_is_qualified_but_unknown_scales_are_not(fixture, tmp_path):
    from lerobot.force_student.fv04 import RELATIVE

    entry, directory, _ = fixture
    net = FeedbackNet(
        "MLP-Summary", Scales(torch.zeros(WIDTH), torch.ones(WIDTH), 0.01, 1.0), normalization=RELATIVE
    )
    for p in net.parameters():
        p.data.zero_()
    path = tmp_path / "relative.pt"
    torch.save(
        {
            "specification": specification("MLP-Summary", RELATIVE),
            "model": net.state_dict(),
            "provenance": {"source": "unit-test", "epoch": 1, "seed": 42},
        },
        path,
    )
    trial = entry.exercise(
        directory.parents[1], tmp_path / "trial", "MLP-Summary", path, "normal", position_age_ms=3.0
    )
    assert trial["identity"]["normalization"] == RELATIVE
    assert trial["score"]["complete"] and trial["score"]["accepted"] == trial["input_agreement"] == 99
    rows, raw = read_run(tmp_path / "trial/MLP-Summary", "normal")
    wrong = "fv04.future_unregistered/9"
    for row in rows:
        if "fv04" in row:
            row["fv04"]["normalization"] = wrong
        if row.get("student_prediction"):
            row["student_prediction"]["normalization"] = wrong
    identity = {
        **trial["identity"],
        "normalization": wrong,
        "evidence": entry.bind_evidence(rows, raw, entry.WINDOW),
    }
    score = score_attempt(rows, raw, entry.WINDOW, identity)
    assert "unrecognized student normalization" in score["evidence_errors"]
    assert score["accepted"] == 0 and not score["complete"]


@pytest.mark.parametrize("kind", ["peak", "disengaged", "invalid", "early_stop", "clean"])
def test_protection_in_last_unselected_native_interval(fixture, kind):
    entry, directory, results = fixture
    rows, raw = read_run(directory, "normal")
    end = results["normal"]["score"]["primary"]["end_ns"]
    used = {r.get("force_sequence") for r in rows}
    k = max(i for i, s in enumerate(raw) if s[2] < end and s[0] not in used)
    seq, t, a, *_ = raw[k]
    guard = {"minimum": 0.01, "approach": True, "left_limit": 6.0, "right_limit": 6.0, "invalid_arrivals": []}
    if kind == "peak":
        raw[k] = (seq, t, a, 6.1, 4.9)
    if kind == "disengaged":
        raw[k] = (seq, t, a, 0.001, 0.001)
    if kind == "invalid":
        guard["invalid_arrivals"] = [a]
    if kind == "early_stop":
        rows[-1]["fv04_stop_request_ns"] = a
    identity = {
        **results["normal"]["identity"],
        "native_guard": guard,
        "evidence": entry.bind_evidence(rows, raw, entry.WINDOW, native_guard=guard),
    }
    result = score_attempt(rows, raw, entry.WINDOW, identity)
    assert result["evidence_errors"] == []
    assert result["complete"] == (kind == "clean")
    assert result["within_window_fault"] == (kind != "clean")


@pytest.mark.parametrize("target", [2.0, 3.0])
def test_stationary_duration_in_owner_fixture(fixture, target):
    entry, directory, _ = fixture
    base = directory.parents[1]
    window = entry.Window(target, 3000 * entry.MS, 400 * entry.MS, 0.25, 10 * entry.MS, 0.1, 40 * entry.MS)
    run = entry.exercise(
        base, base / f"test-{target}N", directory.name, base / "fixture.pt", "normal", window=window
    )
    result = run["score"]
    assert result["window"]["target_n"] == target
    assert result["complete"] and result["accepted"] == 149
    assert run["input_agreement"] == 149
    assert result["primary"]["end_ns"] - result["primary"]["start_ns"] == 3000 * entry.MS
    assert result["first_submit_ns"] < result["first_angle_ns"] and run["software_only"]
    assert entry.WINDOW.duration_ns == 2000 * entry.MS and entry.WINDOW.target_n == 5
