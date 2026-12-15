"""Test bounded fixed-placement sequencing without loading transports or creating a physical session."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from lerobot.force_student import fv04_station as station


@pytest.fixture
def prog(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_cycles")


def fixture(prog, base, slot):
    lock = {
        "order": prog.plan(),
        "series_allowed": station.FIXED_PLACEMENT,
        "code": "test",
        "return_limits": station.RETURN_LIMITS,
    }
    rows = station.cycle_order(lock, slot)
    start = {"batch": "only-unit", "slot": slot, "lock": "abc"}
    prog.exclusive(base / "start.json", start)
    batch = {
        "mode": station.FIXED_PLACEMENT,
        "code": "test",
        "fixed_slot": slot,
        "order": rows,
        "max_cycles": len(rows),
        "path": base.resolve().as_posix(),
        "authorization_source": "unit test only",
        "opening_authorization": "unit test only",
        "through": 48,
        "authority_id": "only-unit",
        "lock": "abc",
        "run_sha256": prog.sha256_file(base / "start.json"),
        "safety_scope": {
            "fixed_supported": True,
            "hands_clear": True,
            "emergency_stop_staffed": True,
            "operator_present": True,
            "stationary": True,
            "automatic_return_on_normal": True,
        },
        "prior_sha256": "fixture",
    }
    prog.exclusive(base / "running.json", {"scope": station.digest(batch), "launch": batch["run_sha256"]})
    return lock, batch


@pytest.mark.parametrize("slot,n,first", [("B", 23, "V02"), ("A", 24, "V05")])
def test_order_is_only_one_bottle(prog, tmp_path, slot, n, first):
    lock, batch = fixture(prog, tmp_path, slot)
    rows = batch["order"]
    assert len(rows) == n and rows[0]["station"] == first and all(x["slot"] == slot for x in rows)
    assert len({x["station"] for x in rows}) == n
    assert [r["number"] for r in rows] == sorted(r["number"] for r in rows)
    assert station.cycle_index(tmp_path, batch, lock, rows[0]) == 0
    with pytest.raises(ValueError):
        station.cycle_index(tmp_path, batch, lock, prog.plan()[0])
    with pytest.raises((ValueError, FileNotFoundError)):
        station.cycle_index(tmp_path, batch, lock, rows[1])
    with pytest.raises(ValueError):
        station.cycle_index(tmp_path, {**batch, "max_cycles": 24 + n}, lock, rows[0])
    s = prog.Supervisor(None, None, None, tmp_path, batch)
    doc = s.decision(rows[0], 0)
    station.check_cycle_decision(tmp_path, batch, lock, doc, rows[0])
    assert doc["independent_reposition"] is False
    with pytest.raises(ValueError):
        station.check_cycle_decision(
            tmp_path, batch, lock, {**doc, "decision": "explicit_local_click"}, rows[0]
        )
    with pytest.raises(ValueError):
        station.check_cycle_return(tmp_path, batch, lock, {"trigger": "explicit_local_click"}, rows[0])
    s.stop()
    with pytest.raises(ValueError):
        station.cycle_index(tmp_path, batch, lock, rows[0])
    with pytest.raises(RuntimeError):
        s.decision(rows[0], 0)


@pytest.mark.parametrize(
    "slot,fault", [("B", None), ("A", None), ("B", "hold"), ("B", "opening"), ("B", "stop"), ("A", "review")]
)
def test_worker_aborts_without_automatic_retry(prog, tmp_path, monkeypatch, slot, fault):
    lock, batch = fixture(prog, tmp_path, slot)
    s = prog.Supervisor(None, None, None, tmp_path, batch)
    calls = []
    monkeypatch.setattr(s.abort, "wait", lambda dt: False)

    def hold(desktop, root, frozen, base, item, event, notify, live):
        d = base / item["station"]
        assert station.cycle_index(base, batch, lock, item) == event["ordinal"] - 1
        d.mkdir()
        calls.append(("hold", item["station"]))
        c = {"disabled": True, "reviewed": fault != "hold", "closed": True, "item": item}
        prog.exclusive(d / "closed.json", c)
        if fault == "stop":
            s.stop()
        return c

    def release(desktop, root, frozen, base, item, event, notify, live):
        calls.append(("open", item["station"]))
        if fault == "opening":
            raise RuntimeError("stop on fixture")
        return {"deg": -252, "mean_N": 0.0}

    def audit(root, base, batch, count):
        calls.append(("audit", count))
        if fault == "review":
            raise ValueError("incomplete")
        if count == 32:
            prog.exclusive(
                base / "interim.json",
                {
                    "total": 32,
                    "scope": station.digest(batch),
                    "prior_24": "fixture",
                    "receipts": [
                        prog.sha256_file(base / r["station"] / "reviewed.json") for r in batch["order"][:8]
                    ],
                },
            )
        return {"total": count}

    monkeypatch.setattr(station, "opening_manifest", lambda p: "receipt")
    monkeypatch.setattr(prog, "opening_manifest", lambda p: "receipt")
    monkeypatch.setattr(prog, "local_return_request", lambda *a, **kw: {"trigger": station.FIXED_PLACEMENT})
    monkeypatch.setattr(prog, "one_attended", hold)
    monkeypatch.setattr(prog, "return_after_grasp", release)
    monkeypatch.setattr(prog, "inspect", lambda *a: None)
    monkeypatch.setattr(prog, "checkpoint", audit)
    s.run()
    assert (tmp_path / "STOP").is_file() == bool(fault)
    if fault in ("hold", "stop"):
        assert calls == [("hold", "V02")]
    elif fault == "opening":
        assert calls == [("hold", "V02"), ("open", "V02")]
    elif fault == "review":
        assert len(calls) == 17 and calls[-1] == ("audit", 32)
    else:
        assert [q for q in calls if q[0] == "audit"] == (
            [("audit", 24)] if slot == "B" else [("audit", 32), ("audit", 48)]
        )
        assert [q for q in calls if q[0] != "audit"] == [
            (role, r["station"]) for r in batch["order"] for role in ("hold", "open")
        ]


def test_specific_restart_requires_new_read_and_excludes_interrupted_row(prog, tmp_path):
    lock, batch = fixture(prog, tmp_path, "B")
    lock.update(preceding_stop=station.V02_STOP)
    order = station.cycle_order(lock, "B")
    assert len(order) == 22 and order == batch["order"][1:] and order[0]["station"] == "V03"
    assert len(station.cycle_order(lock, "A")) == 24
    new = station.cycle_order({**lock, "preceding_stop": station.V14_STOP}, "B")
    assert len(new) == 18 and new == order[4:] and new[0]["station"] == "V15"
    with pytest.raises(ValueError):
        station.cycle_order({**lock, "preceding_stop": "unrecognized"}, "B")
    with pytest.raises(ValueError):
        station.validate_recheck(tmp_path, batch)
    with pytest.raises(ValueError):
        station.cycle_index(tmp_path, batch, lock, batch["order"][0])


def test_recheck_failure_never_rearms_or_starts_a_row(prog, tmp_path, monkeypatch):
    _, batch = fixture(prog, tmp_path, "B")
    batch.update(prior_sha256=station.V02_STOP, readback_authorized=True)
    s = prog.Supervisor(None, None, None, tmp_path, batch)
    attempts = []
    monkeypatch.setattr(prog, "one_attended", lambda *a: attempts.append("motion"))

    def read_error(*args):
        attempts.append("read")
        raise ValueError("no samples")

    monkeypatch.setattr(prog, "recheck", read_error)
    s.run()
    assert attempts == ["read"] and (tmp_path / "STOP").exists()
    assert prog.read(tmp_path / "fault.json")["stage"] == "recheck"
    assert not list(tmp_path.glob("V??"))


@pytest.mark.parametrize(
    "force,deg,before,expected",
    [
        (2.77529496, -233.8146, False, "停后读回均力 2.775 N"),
        (2.05660331, -233.8146, True, "启动前只读均力 2.057 N"),
        (0.00266, -251.8902, False, "停后读回均力 0.003 N"),
        (None, -233.81, True, "按现场规程核实"),
        (float("nan"), -233.81, False, "按现场规程核实"),
        (2.43, float("inf"), True, "按现场规程核实"),
    ],
)
def test_stop_feedback_is_display_only(prog, force, deg, before, expected):
    cause = ValueError("original evidence")
    prog.annotate_force(cause, before=before, angle=deg, force=force)
    msg = prog.interruption_text(cause)
    assert str(cause) == "original evidence" and repr(cause) == "ValueError('original evidence')"
    assert "未确认卸载" in msg and expected in msg
    assert "已卸载" not in msg and "已失能" not in msg


def test_loaded_stop_is_shown_and_never_reopens(prog, tmp_path, monkeypatch):
    _, batch = fixture(prog, tmp_path, "B")
    worker = prog.Supervisor(None, None, None, tmp_path, batch)
    calls = []

    def closed(*args):
        calls.append("grasp")
        return {
            "reviewed": False,
            "disabled": True,
            "closed": True,
            "after_deg": -233.8146,
            "after_N": 2.775295,
        }

    monkeypatch.setattr(prog, "one_attended", closed)
    monkeypatch.setattr(prog, "local_return_request", lambda *a, **kw: calls.append("return_request"))
    monkeypatch.setattr(prog, "return_after_grasp", lambda *a: calls.append("return"))
    worker.run()
    assert calls == ["grasp"] and (tmp_path / "STOP").is_file()
    assert (
        prog.read(tmp_path / "fault.json")["error"]
        == "RuntimeError('Hold ended without a normal verified stop')"
    )
    events = []
    while not worker.events.empty():
        events.append(worker.events.get_nowait())
    assert events[-1][0] == "error" and "2.775 N" in events[-1][1]
    assert "未确认卸载" in events[-1][1] and "不补抓" in events[-1][1]


def test_precheck_keeps_original_result_and_exception(prog, monkeypatch):
    pre = importlib.import_module("fv04_regrasp")
    cause = ValueError("Unconfirmed bilateral unload")

    def reject(*args):
        raise cause

    observation = {"gripper_last_deg": -233.815, "mean_N": 2.05660331}
    monkeypatch.setattr(pre, "check_start_read", reject)
    with pytest.raises(ValueError, match="Unconfirmed bilateral unload") as err:
        pre.check_start_with_observation({}, None, None, None, observation)
    assert err.value is cause and "启动前只读均力 2.057 N" in prog.interruption_text(err.value)
    response = object()
    monkeypatch.setattr(pre, "check_start_read", lambda *args: response)
    assert pre.check_start_with_observation({}, None, None, None, observation) is response
