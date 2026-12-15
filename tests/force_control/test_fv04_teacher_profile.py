"""Test the same typed Teacher limits on a synthetic device with no dependency on local calibration."""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from lerobot.force_student.fv04_online import SingleTarget, SupportedWindow, TeacherApproachWindow
from lerobot.force_student.fv04_scoring import first_interruption


def standalone(cls=TeacherApproachWindow):
    service = SingleTarget()
    window = cls(3_000_000_000, 0.1, 3000.0, "c" * 64, approach_ns=6_000_000_000)
    service.context = SimpleNamespace(supported=window)
    service.end_ns = 6_000_000_000
    fake = SimpleNamespace(
        config=SimpleNamespace(left_feature="left", right_feature="right"),
        safety=SimpleNamespace(
            config=SimpleNamespace(hard_force_limit_left_N=12.1, hard_force_limit_right_N=13.2)
        ),
    )
    return service, fake


def point(seq, left, right):
    return SimpleNamespace(
        is_valid=True,
        sequence=seq,
        timestamp_ns=10 * seq,
        arrival_timestamp_ns=10 * seq + 1,
        values={"left": left, "right": right},
    )


def test_threshold_on_entry_only_and_original_score():
    with pytest.raises(ValueError):
        TeacherApproachWindow(3, 0.1, 8.0, "f" * 64)
    a, owner = standalone()
    with pytest.raises(ValueError):
        replace(a.context.supported, contact_policy="anything_else")
    plain, _ = standalone(SupportedWindow)
    for state in (a, plain):
        state.guard_native(point(330, 0.001, 0.02), owner)
        assert state.first_touch is None
        state.guard_native(point(331, 0.11, 0.1028), owner)
        assert state.first_touch == (3311, 3310, 331)
        state.aligned = 3340
    with pytest.raises(ValueError, match="below supported"):
        plain.guard_native(point(336, 0.099047, 0.099047), owner)
    a.guard_native(point(336, 0.099047, 0.099047), owner)
    a.guard_native(point(337, 0.101989, 0.101989), owner)
    assert a.first_touch == (3311, 3310, 331) and a.end_ns == 3_000_003_311
    assert not a.ended and a.aligned == 3340
    # Score never gains time through a low pair even when the original Teacher would keep tracking.
    guard = {
        "invalid_arrivals": [],
        "minimum": 0.1,
        "approach": True,
        "left_limit": 12.1,
        "right_limit": 13.2,
    }
    assert first_interruption([], [(336, 3360, 3361, 0.099047, 0.099047)], guard, 3311, 4000, 3340) == (
        3361,
        False,
    )


@pytest.mark.parametrize("event", ["left", "right", "invalid", "noncausal", "infinite"])
@pytest.mark.parametrize("tracking", [True, False])
def test_hard_limits_remain_latched_without_a_second_try(event, tracking):
    a, owner = standalone()
    if tracking:
        a.guard_native(point(331, 0.12, 0.132), owner)
        a.aligned = 3340
    record = point(336, 1.0, 1.0)
    if event == "invalid":
        record.is_valid = False
    elif event == "noncausal":
        record.arrival_timestamp_ns = 300
    elif event == "infinite":
        record.values["left"] = float("inf")
    else:
        record.values[event] = 12.1 if event == "left" else 13.2
    with pytest.raises(ValueError):
        a.guard_native(record, owner)
    with pytest.raises(ValueError):
        a.guard_native(point(340, 5.0, 5.0), owner)
    assert a.ended and a.native_fault["sequence"] == 336


def test_prior_single_attempt_scope_never_covers_teacher_limits(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    verify = importlib.import_module("fv04_approach").verify_scope
    doc = {
        "profile": "bottle_body_supported_5N_original_teacher",
        "safety": {"hard_force_limit_left_N": 11.2, "hard_force_limit_right_N": 11.2},
        "settings_sha256": "a" * 64,
    }
    fields = {
        "teacher_limits": True,
        "monitor_tail": True,
        "onsite_clear_after_unload": True,
        "single_finger_limit_N": 11.2,
        "teacher_contact_entry": True,
        "settings_sha256": "a" * 64,
        "approved_profile": doc["profile"],
    }
    verify(fields, doc, teacher_limits=True, monitor_tail=True)
    for key in fields:
        with pytest.raises(ValueError):
            verify({k: v for k, v in fields.items() if k != key}, doc, teacher_limits=True, monitor_tail=True)
    with pytest.raises(ValueError):
        verify(fields, doc, teacher_limits=False, monitor_tail=True)
    with pytest.raises(ValueError):
        verify(fields, doc, teacher_limits=True, monitor_tail=False)
    verify({}, {"profile": "bottle_body_supported_5N_single_v1"}, teacher_limits=False, monitor_tail=False)


@pytest.mark.parametrize("key", ["open_fixed", "open_b"])
def test_sources_must_not_share_site_scope(monkeypatch, key):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    entry = importlib.import_module("fv04_approach")
    selector = importlib.import_module("fv04_station_model")
    doc = {
        "profile": "bottle_body_supported_5N_original_teacher",
        "safety": {"hard_force_limit_left_N": 11.2, "hard_force_limit_right_N": 11.2},
        "settings_sha256": "c" * 64,
        "policy": {"training_source": key, "sha256": "1" * 64},
    }
    approval = {
        "teacher_limits": True,
        "monitor_tail": True,
        "onsite_clear_after_unload": True,
        "single_finger_limit_N": 11.2,
        "teacher_contact_entry": True,
        "settings_sha256": "c" * 64,
        "approved_profile": doc["profile"],
        "sha256": "1" * 64,
        "training_source": key,
        "authorize_synthetic_summary": True,
    }
    entry.verify_scope(approval, doc, teacher_limits=True, monitor_tail=True)
    for k in ("authorize_synthetic_summary", "training_source", "sha256"):
        with pytest.raises(ValueError):
            entry.verify_scope(
                {i: v for i, v in approval.items() if i != k}, doc, teacher_limits=True, monitor_tail=True
            )
    with pytest.raises(ValueError):
        entry.verify_scope(
            approval, {**doc, "policy": {"training_source": "pilot"}}, teacher_limits=True, monitor_tail=True
        )
    with pytest.raises(ValueError):
        selector.station_model(None, "unknown")
    monkeypatch.setattr(selector, "checkpoint", lambda *a: (None, "unexpected"))
    for other in (*selector.SIMULATED, "absent"):
        if other != key:
            with pytest.raises(ValueError):
                entry.verify_scope(
                    approval,
                    {**doc, "policy": {**doc["policy"], "training_source": other}},
                    teacher_limits=True,
                    monitor_tail=True,
                )
    for name in selector.PROFILES:
        with pytest.raises(ValueError, match="Different model"):
            selector.station_model(Path("not_used"), name)


def test_open_host_roster_keeps_previous_six_fixtures(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    host = importlib.import_module("fv04_open_host")
    old = host.allocation()
    pairs = host.allocation(low_gain=True)
    assert len(old) == 42 and len(pairs) == 36
    assert pairs == host.allocation(low_gain=True)
    assert {t["group"] for t in pairs} == {"aligned/open_b", "aligned/open_fixed"}
    for k in ("open_fixed", "open_b"):
        new = {(t["contact"], t["slope"], t["seed"]) for t in pairs if t["group"] == "aligned/" + k}
        original = {(t["contact"], t["slope"], t["seed"]) for t in old if t["group"] == "aligned/open_fixed"}
        assert new == original and len(new) == 18
