"""Disconnected tests for the timed Owner handoff and sticky operator stops."""

import importlib
import threading
from pathlib import Path

import pytest


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv05_v3b_screen")


def terminal():
    return {
        "shutdown": {
            "transport_closed": True,
            "fault_disposition": {
                "reason": "fv04_supported_window_end",
                "action": "disable_gripper",
                "status": "submitted",
                "disabled_feedback_observed": True,
                "error": None,
            },
        },
        "last_fault": ["RuntimeError('fv04_supported_window_end')"],
        "window_pass": True,
        "validation": {"valid": True},
        "replay_equal": 248,
        "score": {
            "complete": True,
            "within_window_fault": False,
            "intervention": False,
            "evidence_errors": [],
            "accepted": 248,
        },
    }


def finished(tmp_path):
    channel = importlib.import_module("fv04_approach").StopChannel
    site = tmp_path / "V3B-01"
    site.mkdir()
    live = channel(site / "STOP", batch_stop=tmp_path / "STOP")
    live.resources_released = True
    live.abort = threading.Event()
    live.stop.set()  # The runtime shares this event on the normal timed endpoint.
    return live, {"observed_seven_disabled": True, "transport_released": True}


def test_duration_is_not_an_operator_stop(screen, tmp_path):
    live, after = finished(tmp_path)
    assert live.check_site_stop()
    assert screen.release_received(terminal(), live, after) == (True, True, True)
    assert not screen.external_stop(live)
    assert live.stop.is_set()
    with pytest.raises(RuntimeError):
        screen.stop_pending(tmp_path, live.stopfile.parent, live)


@pytest.mark.parametrize("source", ["file", "batch", "operator", "abort", "channel_lost"])
def test_external_stop_wins_even_after_normal_completion(screen, tmp_path, source):
    live, after = finished(tmp_path)
    if source == "file":
        live.stopfile.touch()
    elif source == "batch":
        live.batch_stop.touch()
    elif source == "operator":
        live.request_local_stop()
    elif source == "abort":
        live.abort.set()
    else:
        live.stopfile.parent.rmdir()
    assert screen.external_stop(live)
    assert screen.release_received(terminal(), live, after) == (True, True, False)


@pytest.mark.parametrize("source", ["timeout", "open", "stop", "error", "intervention", "replay", "invalid"])
def test_no_handoff_when_receipts_are_incomplete(screen, tmp_path, source):
    live, after = finished(tmp_path)
    result = terminal()
    if source == "timeout":
        result["last_fault"].append("timeout")
    elif source == "open":
        after["transport_released"] = False
    elif source == "stop":
        result["shutdown"]["fault_disposition"]["reason"] = "operator_local_stop"
    elif source == "error":
        result["shutdown"]["fault_disposition"]["error"] = "no ack"
    elif source == "intervention":
        result["score"]["intervention"] = True
    elif source == "replay":
        result["replay_equal"] -= 1
    else:
        result["validation"]["valid"] = False
    assert not screen.release_received(result, live, after)[-1]


def test_no_implicit_reposition_or_old_slot(screen):
    from lerobot.force_student.fv05_screen_fixed import SLOTS

    fixed = screen.order(screen.schedule(screen.WEIGHTS), fixed=True)
    assert len(SLOTS["B"]) == 11 and len(SLOTS["A"]) == 11
    assert sorted((*SLOTS["A"], *SLOTS["B"])) == [2, *range(4, 25)]
    for slot, numbers in SLOTS.items():
        for n in numbers:
            row = fixed[n - 1]
            assert row["slot"] == slot and not row["plan"]["reposition_each"]
            assert not any(row["plan"][k] for k in ("exploration", "update", "allow_replay"))
    with pytest.raises(ValueError):
        screen.order(list(reversed(screen.schedule(screen.WEIGHTS))), fixed=True)


def test_supervised_handoff_keeps_operator_abort(screen, tmp_path):
    module = importlib.import_module("fv05_v3b_supervised")
    supervisor = module.Supervisor(tmp_path)
    site = tmp_path / "V3B-03"
    site.mkdir()
    current = supervisor.channel(site)
    current.stop.set()
    outward = supervisor.channel(site)
    assert not outward.stop.is_set() and outward.abort is current.abort
    supervisor.stop()
    assert screen.external_stop(outward)
    with pytest.raises(RuntimeError):
        supervisor.channel(site)


def test_failed_screen_does_not_erase_completed_force_window(screen, tmp_path):
    folder = tmp_path / "V3B-01" / "physical-01"
    folder.mkdir(parents=True)
    screen.exclusive(tmp_path / "lock.json", {"order": screen.order(screen.schedule(screen.WEIGHTS))})
    screen.exclusive(folder / "execution.json", {"window_pass": True, "physical": True, "force_pass": True})
    (tmp_path / "STOP").touch()
    counts = screen.summarize(tmp_path)
    assert counts["windows"] == counts["physical"] == 1
    assert counts["confirmed_unloaded"] == counts["machine_checked_unloaded"] == 0
    assert counts["stopped"]


def test_follow_order_is_disjoint_and_reverse_balanced(screen):
    from lerobot.force_student.fv05_v3b_learning import CAPTURE, EVALUATE, PARENT, follow_order

    holds = [x["plan"] for x in follow_order(CAPTURE)]
    candidate = "e" * 64
    trials = [x["plan"] for x in follow_order(EVALUATE, candidate)]
    assert all(p["role"] == "learning" and p["update"] and p["allow_replay"] for p in holds)
    assert all(p["role"] == "screen" and not p["update"] and not p["allow_replay"] for p in trials)
    assert all(p["slot"] == "A" and p["goal"] == 3 and not p["exploration"] for p in holds + trials)
    assert [p["sha256"] for p in trials] == [PARENT, candidate, candidate, PARENT]
    for bad in (None, "bad", PARENT):
        with pytest.raises(ValueError):
            follow_order(EVALUATE, bad)
    with pytest.raises(ValueError):
        follow_order(CAPTURE, candidate)


@pytest.mark.parametrize(
    "change", ["model", "role", "exploration", "allow_replay", "goal", "slot", "seconds", "update"]
)
def test_separate_learning_scope_rejects_changes(screen, change):
    from lerobot.force_student.fv05_screen_fixed import FIXED
    from lerobot.force_student.fv05_v3b_learning import ADAPT, CAPTURE, PARENT, follow_order

    lock = {
        "purpose": ADAPT,
        "mode": FIXED,
        "study": screen.STUDY,
        "code": "test",
        "order": follow_order(CAPTURE),
        "phase": CAPTURE,
        "fixtures": ["test"] * 4,
        "parent": PARENT,
        "child": None,
        "return_limits": screen.LIMITS,
        "settings_sha256": screen.SETTINGS,
        "calibration_sha256": screen.CALIBRATION,
    }
    screen.check_lock(lock)
    plan = lock["order"][1]["plan"]
    plan[change] = not plan[change] if type(plan[change]) is bool else "changed"
    with pytest.raises(ValueError):
        screen.check_lock(lock)


def test_learning_phase_stop_is_shared_across_owners(screen, monkeypatch, tmp_path):
    m = importlib.import_module("fv05_v3b_learning_block")
    monkeypatch.setattr(m, "ROOT", tmp_path)
    d = tmp_path / "collect" / "V3B-01"
    d.mkdir(parents=True)
    s = m.Study(tmp_path)
    live = s.channel(d)
    assert not live.check_site_stop()
    (tmp_path / "STOP").touch()
    assert live.check_site_stop() and live.observed_stop_ns
    with pytest.raises(RuntimeError):
        s.channel(d)
