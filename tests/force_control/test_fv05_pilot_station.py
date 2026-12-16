"""Offline authority, receipt and policy boundaries for the first FV05 pilot."""

import json
import uuid
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.force_rl import fv05_retest as retest
from lerobot.force_rl.fv05_data import MS, Exposure
from lerobot.force_rl.fv05_pilot import PILOT, pilot_plan
from lerobot.force_student import fv04_station, fv05_station as station
from lerobot.force_student.fv04_ds42 import DS_ID, SOURCE_IP
from lerobot.force_student.fv04_station import RETURN_LIMITS, digest
from lerobot.force_student.fv05_cycle import HOLD_NS, VERSION, cycle_for
from lerobot.force_student.fv05_online import PilotWindow
from lerobot.force_student.pilot_data import sha256_file


def write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return sha256_file(path)


@pytest.fixture
def batch(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    previous = root / "F24-01"
    last = previous / "F024"
    last.mkdir(parents=True)
    profile = {
        "safety": "s",
        "settings_sha256": "settings",
        "calibration_sha256": "calibration",
        "retention": "r",
    }
    monkeypatch.setattr(station, "F24_LOCK", write(previous / "lock.json", profile))
    record = {
        "slot": asdict(retest.retest_plan()[-1]),
        "reason": "timed",
        "evidence": "physical",
        "opening": "opened",
    }
    review = {
        "through": 24,
        "totals": {"unloaded": 24},
        "records": ["unused"] * 23 + [write(last / "record.json", record)],
    }
    monkeypatch.setattr(retest, "F24_REVIEW", write(previous / "review-24.json", review))
    monkeypatch.setattr(fv04_station, "opening_manifest", lambda path: "opened" if path == last else None)
    site = tmp_path / "pilot"
    site.mkdir()
    conditions = {
        key: {"bottle": "B", "target_N": goal, "program": VERSION} for key, goal in (("X", 2.0), ("Y", 3.0))
    }
    slots = pilot_plan()
    lock = {
        "study": PILOT,
        "purpose": station.PURPOSE,
        "mode": station.FIXED,
        "code": "a" * 40,
        "physical": False,
        "history": root.as_posix(),
        "schedule": digest([asdict(s) for s in slots]),
        "order": [station.planned(s, conditions) for s in slots],
        "conditions": conditions,
        "s0": DS_ID["sha256"],
        "teacher": list(SOURCE_IP),
        "template": asdict(Exposure(0.2, 5, 650, 0.04, 0.85)),
        "configs": {r: {"route": r} for r in "AR"},
        "return_limits": RETURN_LIMITS,
        **profile,
    }
    grant = {
        "study": PILOT,
        "purpose": station.PURPOSE,
        "mode": station.FIXED,
        "code": lock["code"],
        "path": site.resolve().as_posix(),
        "lock": write(site / "lock.json", lock),
        "opening_rehearsal": write(site / "opening.json", {"fixture": True}),
        "first": 1,
        "through": 8,
        "approved_order": lock["order"],
        "approved_exposure": lock["template"],
        "approved_configs": digest(lock["configs"]),
        "unit_id": "原瓶 B",
        "units": {"B": ["原瓶 B"]},
        "fixed_placement": "body",
        "independent_reposition": False,
        "session": "fixture",
        "authority_id": uuid.uuid4().hex,
        "authorization_source": "test",
        "opening_authorization": "test",
        "version_switch": False,
        **dict.fromkeys(
            (
                "prior_unloaded",
                "site_ready",
                "independent_support",
                "stationary_arm",
                "hands_clear",
                "stop_ready",
                "separate_return",
                "exploration",
                "training",
                "attended_fixed_authorized",
            ),
            True,
        ),
    }
    return site, root, lock, grant


def test_fixed_eight_only_with_pinned_parent(batch):
    site, _, lock, grant = batch
    assert station.check_scope(site, grant, lock, 1) == lock["order"][0]
    assert retest.schedule(lock) == pilot_plan()
    for slot in retest.schedule(lock):
        assert slot.learn == slot.method and slot.version == "S0"
        with pytest.raises(ValueError, match="registered S0"):
            retest.select_actor(site, lock, replace(slot, version="A6"))
    for width in (0.1, 0.2, 0.4):
        station.validate_lock({**lock, "template": {**lock["template"], "half_width": width}})
    for field, change in (
        ("order", lock["order"][:4]),
        ("mode", "attended_reposition"),
        ("history", "relative"),
        ("configs", {"A": {"route": "R"}, "R": {"route": "A"}}),
        ("template", {**lock["template"], "half_width": 0.5}),
        ("template", {**lock["template"], "ticks": 6}),
        ("s0", "wrong"),
    ):
        with pytest.raises(ValueError):
            station.validate_lock({**lock, field: change})
    with pytest.raises(ValueError):
        station.check_scope(site, grant, lock, 9)


def test_no_previous_review_recovery_or_implicit_approval(batch):
    site, history, lock, grant = batch
    assert retest.pilot_opening(history) == "opened"
    for key, value in (
        ("study", retest.RETEST),
        ("recovered", station.OBSERVED_OPEN),
        ("training", False),
        ("version_switch", True),
        ("exploration", False),
        ("first", 2),
        ("through", 7),
        ("prior_unloaded", False),
        ("separate_return", False),
        ("hands_clear", False),
        ("approved_exposure", None),
        ("approved_configs", "changed"),
        ("unit_id", "other"),
        ("opening_rehearsal", "opened"),
        ("path", history.as_posix()),
    ):
        with pytest.raises(ValueError):
            station.check_scope(site, {**grant, key: value}, lock, 1)
    (site / "STOP").touch()
    with pytest.raises(ValueError):
        station.check_scope(site, grant, lock, 1)
    (history / "F24-01/STOP").touch()
    with pytest.raises(ValueError, match="F24 final unload"):
        retest.pilot_opening(history)


def test_changed_archive_profile_or_receipt_rejected(batch):
    site, history, lock, grant = batch
    lock["safety"] = "changed"
    grant["lock"] = write(site / "lock.json", lock)
    with pytest.raises(ValueError, match="original stationary profile"):
        station.check_scope(site, grant, lock, 1)
    write(history / "F24-01/F024/record.json", {"opening": "not verified"})
    with pytest.raises(ValueError, match="missing FV05 evidence"):
        retest.pilot_opening(history)


def test_cannot_resume_with_new_grant_or_change_pair_placement(batch, monkeypatch):
    site, _, lock, grant = batch
    first = site / "F001"
    first.mkdir()
    placement = {
        "session": "fixture",
        "unit_id": "原瓶 B",
        "grasp_point": "body",
        "placement_id": "body",
        "bottle": "B",
        "number": 1,
        "target_N": 2,
        "repositioned": False,
        "load_history": "first",
    }
    write(
        first / "record.json",
        {
            "slot": lock["order"][0]["plan"],
            "evidence": "physical",
            "reason": "timed",
            "opening": "fresh",
            "placement": placement,
        },
    )
    write(first / "batch.json", grant)
    monkeypatch.setattr(station, "opening_manifest", lambda path: "fresh" if path == first else None)
    item = station.check_scope(site, grant, lock, 2)
    station.verify_placement(site, item, grant, {**placement, "number": 2})
    with pytest.raises(ValueError, match="pair changed"):
        station.verify_placement(site, item, grant, {**placement, "number": 2, "grasp_point": "neck"})
    with pytest.raises(ValueError):
        station.check_scope(site, {**grant, "authority_id": uuid.uuid4().hex}, lock, 2)


def test_preflight_replays_only_pinned_history_and_registered_contract(batch, monkeypatch):
    site, history, lock, _ = batch
    values = np.zeros((424, 79))
    values[:, 8] = 2
    values[1, 8] = 3
    path = history / "F001_live_features.npy"
    np.save(path, values)
    monkeypatch.setattr(station, "OBSERVED_INPUTS", sha256_file(path))
    win = PilotWindow(
        HOLD_NS,
        0.1,
        3000.0,
        "b" * 64,
        approach_ns=6_000_000_000,
        last_slot_min_ns=10 * MS,
        number=1,
        actual_version="S0",
        parent_sha256=DS_ID["sha256"],
        evidence="physical",
        exposure=Exposure(**lock["template"]),
        cycle=cycle_for(pilot_plan()[0], 2.0),
    )
    policy = SimpleNamespace(
        identity=DS_ID,
        window=win,
        ended=False,
        aligned=None,
        accepted_feedback=0,
        history=SimpleNamespace(last_tick=None),
        context=None,
        learned=True,
        net=SimpleNamespace(predict=lambda x: x[:, 8]),
    )
    info = {"policy": DS_ID, "supported": asdict(win), "plan": asdict(win.slot), "revision": lock["code"]}
    receipt = station.observed_preflight(site / "F001", policy, info)
    assert receipt["recovered"] == "opened" and receipt["inputs"] == station.OBSERVED_INPUTS
    with pytest.raises(ValueError, match="pilot controller"):
        station.observed_preflight(site / "F002", policy, info)
    np.save(path, values[:-1])
    with pytest.raises(ValueError, match="missing FV05 evidence"):
        station.observed_preflight(site / "F001", policy, info)
