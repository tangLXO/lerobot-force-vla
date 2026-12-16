"""Non-actuating tests for the delegated Q series and the boundary between two bottles."""

import hashlib
import importlib
import json
from pathlib import Path

import pytest

from lerobot.force_student import fv04_station as st
from lerobot.force_student.fv04_ds42 import Q_PURPOSE


@pytest.fixture
def cycles(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_cycles")


def fixture(cycles, site, segment):
    first, last, slot = segment
    lock = {**st.q_contract("AB", fixed=True), "code": "test"}
    rows = lock["order"][first - 1 : last]
    launch = {"batch": "unit", "slot": slot, "lock": "file", "prior_sha256": "prior"}
    cycles.exclusive(site / "start.json", launch)
    batch = {
        "purpose": Q_PURPOSE,
        "mode": st.FIXED_PLACEMENT,
        "site_ready": True,
        "prior_unloaded": True,
        "independent_reposition": False,
        "path": site.resolve().as_posix(),
        "first": first,
        "last": last,
        "fixed_slot": slot,
        "unit_id": "test",
        "load_history": "unit test only",
        "through": 48,
        "authorization_source": "test",
        "opening_authorization": "test",
        "authority_id": "unit",
        "prior_sha256": "prior",
        "max_cycles": len(rows),
        "order": rows,
        "code": "test",
        "lock": "file",
        "run_sha256": cycles.sha256_file(site / "start.json"),
        "safety_scope": dict.fromkeys(
            (
                "fixed_supported",
                "hands_clear",
                "emergency_stop_staffed",
                "operator_present",
                "stationary",
                "automatic_return_on_normal",
            ),
            True,
        ),
    }
    cycles.exclusive(site / "running.json", {"scope": st.digest(batch), "launch": batch["run_sha256"]})
    return lock, batch


@pytest.mark.parametrize("segment", st.Q_SEGMENTS)
def test_no_conversion_or_crossing(cycles, tmp_path, segment):
    lock, batch = fixture(cycles, tmp_path, segment)
    row = batch["order"][0]
    assert st.cycle_index(tmp_path, batch, lock, row) == 0
    with pytest.raises(ValueError):
        st.check_q_batch(batch, st.q_contract("AB"))
    with pytest.raises(ValueError):
        st.check_q_batch({**batch, "last": batch["last"] + 1}, lock)
    with pytest.raises(ValueError):
        st.check_q_batch({**batch, "order": batch["order"][1:]}, lock)
    with pytest.raises(ValueError):
        st.cycle_index(tmp_path, batch, lock, lock["order"][0])
    with pytest.raises(ValueError):
        st.check_cycle_return(tmp_path, batch, lock, {"trigger": "explicit_local_click"}, row)
    sup = cycles.Supervisor(None, None, None, tmp_path, batch)
    event = sup.decision(row, 0)
    st.check_cycle_decision(tmp_path, batch, lock, event, row)
    assert event["independent_reposition"] is False
    sup.stop()
    with pytest.raises(ValueError):
        st.cycle_index(tmp_path, batch, lock, row)


@pytest.mark.parametrize(
    "segment,fault",
    [
        (st.Q_SEGMENTS[0], None),
        (st.Q_SEGMENTS[0], "hold"),
        (st.Q_SEGMENTS[0], "return"),
        (st.Q_SEGMENTS[2], None),
    ],
)
def test_automatic_verified_return_without_retries(cycles, tmp_path, segment, fault, monkeypatch):
    lock, batch = fixture(cycles, tmp_path, segment)
    sup = cycles.Supervisor(None, None, None, tmp_path, batch)
    calls = []
    monkeypatch.setattr(sup.abort, "wait", lambda _: False)
    monkeypatch.setattr(st, "opening_manifest", lambda _: "test")
    monkeypatch.setattr(cycles, "opening_manifest", lambda _: "test")
    monkeypatch.setattr(cycles, "inspect", lambda *_: None)

    def hold(desktop, root, frozen, base, item, event, notify, live):
        st.check_cycle_decision(tmp_path, batch, lock, event, item)
        p = tmp_path / item["station"]
        p.mkdir()
        calls.append(("hold", item["number"]))
        result = {"item": item, "force": False, "reviewed": fault != "hold", "closed": True, "disabled": True}
        cycles.exclusive(p / "closed.json", result)
        return result

    def request(site, row, auth, ordinal):
        return {"trigger": st.FIXED_PLACEMENT, "ordinal": ordinal, "scope": st.digest(auth)}

    def opening(desktop, root, frozen, base, item, event, notify, live):
        st.check_cycle_return(tmp_path, batch, lock, event, item)
        calls.append(("return", item["number"]))
        if fault == "return":
            raise RuntimeError("failed return")
        return {"deg": -252.0, "mean_N": 0.0}

    def audit(root, base, scope, n):
        calls.append(("audit", n))
        if n == 32:
            cycles.exclusive(
                base / "interim.json",
                {
                    "total": 32,
                    "prior_sha256": "prior",
                    "scope": st.digest(scope),
                    "receipts": [
                        cycles.sha256_file(base / r["station"] / "reviewed.json") for r in scope["order"][:8]
                    ],
                },
            )
        return {"total": n}

    monkeypatch.setattr(cycles, "one_attended", hold)
    monkeypatch.setattr(cycles, "return_after_grasp", opening)
    monkeypatch.setattr(cycles, "local_return_request", request)
    monkeypatch.setattr(cycles, "checkpoint", audit)
    sup.run()
    assert (tmp_path / "STOP").exists() == bool(fault)
    if fault:
        assert calls == ([("hold", 2)] if fault == "hold" else [("hold", 2), ("return", 2)])
    else:
        expected = []
        for n in range(segment[0], segment[1] + 1):
            expected.extend([("hold", n), ("return", n)])
            if n == 32:
                expected.append(("audit", 32))
        assert calls == [*expected, ("audit", segment[1])]


def test_q06_cannot_start_without_verified_unload(cycles, tmp_path):
    segment = st.Q_REMAINING[0]
    lock, batch = fixture(cycles, tmp_path, segment)
    with pytest.raises(ValueError, match="Unknown Q segment"):
        st.check_q_batch(batch, lock)
    batch.update(after_stop=st.Q05_FAILURE, low_force_rule=st.Q_LOW_RULE, release_sha256="prior")
    st.check_q_batch(batch, lock)
    with pytest.raises(FileNotFoundError):
        st.cycle_index(tmp_path, batch, lock, batch["order"][0])
    with pytest.raises(ValueError):
        st.check_q_batch({**batch, "first": 5}, lock)


def test_unloaded_placement_requires_two_distinct_readbacks_and_no_inward_return():
    from tests.force_control.test_fv04_unload import reading

    assert st.empty_start(reading(-251.86), "fixture")[0] is False
    assert st.empty_start(reading(-244.61193), "fixture")[0] is True
    for angle in (-253.1, -225.9):
        with pytest.raises(ValueError):
            st.empty_start(reading(angle), "fixture")
    for finger in ("left", "right"):
        changed = reading(-244.61193)
        changed["raw_force"][5]["values"][finger + ".normal_force"] = 0.1
        with pytest.raises(ValueError):
            st.empty_start(changed, "fixture")
    with pytest.raises(ValueError):
        st.check_return_read(reading(-244.61193), "fixture", ending=True)


@pytest.mark.parametrize("problem", [None, "force", "invalid", "timing", "operator", "transport", "no_low"])
def test_timed_low_does_not_erase_failures_or_relax_safety(tmp_path, problem):
    path = tmp_path / "physical-01/trace"
    path.mkdir(parents=True)
    start, end = 1, 3000000001
    safety = {"hard_force_limit_left_N": 14, "hard_force_limit_right_N": 14}
    guard = {"left_limit": 14, "right_limit": 14, "approach": True, "invalid_arrivals": [], "minimum": 0.1}
    hold = {
        "physical": True,
        "window_pass": False,
        "force_pass": False,
        "validation": {"valid": True},
        "identity": {"native_guard": guard},
        "controller": {"safety": safety},
        "shutdown": {
            "transport_closed": problem != "transport",
            "fault_disposition": {"disabled_feedback_observed": True, "reason": "fv04_supported_window_end"},
        },
        "score": {
            "complete": False,
            "within_window_fault": True,
            "intervention": False,
            "evidence_errors": [],
            "accepted": 149,
            "first_angle_ns": 5,
            "reset_ns": 3,
            "primary": {"start_ns": start, "end_ns": end},
            "window": {"max_gap_ns": 10000000, "max_control_gap_ns": 40000000},
        },
        "stream_sha256": {},
    }
    rows = [
        {
            "phase": "FORCE_TRACK",
            "feedback_stage": "force_feedback",
            "send_status": "submitted",
            "send_end_ns": i * 20000000 + 1,
            "decision_anchor_ns": i * 20000000,
        }
        for i in range(1, 150)
    ]
    rows.append(
        {
            "phase": "FAULT",
            "decision_anchor_ns": end,
            "fv04_first_stop_cause": "operator" if problem == "operator" else "fv04_supported_window_end",
        }
    )
    raw = [
        {
            "is_valid": True,
            "sequence": i,
            "timestamp_ns": i * 10000000 + 1,
            "arrival_timestamp_ns": i * 10000000 + 1,
            "values": {"left.normal_force": 2, "right.normal_force": 2},
        }
        for i in range(301)
    ]
    if problem != "no_low":
        raw[45]["values"]["left.normal_force"] = 0
    if problem == "force":
        raw[120]["values"]["right.normal_force"] = 14
    if problem == "invalid":
        raw[70]["is_valid"] = False
    if problem == "timing":
        rows[93]["submission_deadline_miss"] = True
    for name, lines in [("control.jsonl", rows), ("raw_force.jsonl", raw)]:
        data = "\n".join(map(json.dumps, lines)).encode()
        (path / name).write_bytes(data)
        hold["stream_sha256"][name] = hashlib.sha256(data).hexdigest()
    assert st.timed_low_only(tmp_path, hold) is (problem is None)
    assert not hold["force_pass"] and not hold["window_pass"]
    if problem == "no_low":
        safety["force_max_age_ms"] = 50
        hold["score"]["within_window_fault"] = False
        hold["score"]["primary"]["longest_gap_ns"] = 15_000_000
        hold["score"]["diagnostic"] = {"longest_gap_ns": 15_000_000}
        raw[45]["arrival_timestamp_ns"] += 5_000_000
        data = "\n".join(map(json.dumps, raw)).encode()
        (path / "raw_force.jsonl").write_bytes(data)
        hold["stream_sha256"]["raw_force.jsonl"] = hashlib.sha256(data).hexdigest()
        assert not st.timed_low_only(tmp_path, hold)
        assert st.timed_low_only(tmp_path, hold, score_gap=True)
        safety["force_max_age_ms"] = 14
        assert not st.timed_low_only(tmp_path, hold, score_gap=True)
