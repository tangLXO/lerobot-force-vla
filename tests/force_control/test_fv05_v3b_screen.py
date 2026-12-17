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
