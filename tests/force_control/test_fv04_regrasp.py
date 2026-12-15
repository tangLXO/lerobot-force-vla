"""Exercise the single-row handoff, evidence binding and stop latch. All runs are in memory."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from lerobot.force_student.fv04_station import check_development


@pytest.fixture
def program(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_regrasp")


def test_allocation_and_entry(program, tmp_path):
    rows = program.plan()
    assert len(rows) == 48 and rows[0]["slot"] == "B" and rows[0]["target_N"] == 2
    assert [q["number"] for q in rows] == list(range(1, 49))
    for i in range(0, 48, 4):
        block = rows[i : i + 4]
        assert {q["method"] for q in block} == {"fixed", "adaptive", "MLP-Summary", "MLP-History"}
        assert len({(q["block"], q["target_N"], q["slot"]) for q in block}) == 1
    for i in range(0, 48, 16):
        assert {(q["slot"], q["target_N"]) for q in rows[i : i + 16]} == {
            ("A", 2),
            ("A", 3),
            ("B", 2),
            ("B", 3),
        }
    assert program.next_row(tmp_path, 32) == rows[0]
    with pytest.raises(FileNotFoundError):
        program.verify_ready(tmp_path, tmp_path, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="unregistered"):
        program.next_row(tmp_path, 49)
    (tmp_path / "V02").mkdir()
    with pytest.raises(ValueError, match="Hole"):
        program.next_row(tmp_path, 48)
    (tmp_path / "V01").mkdir()
    with pytest.raises(ValueError, match="incomplete"):
        program.next_row(tmp_path, 48)


def test_two_explicit_handoffs_required(program, tmp_path):
    for row in program.plan()[:32]:
        d = tmp_path / row["station"]
        d.mkdir()
        program.exclusive(
            d / "closed.json", {"item": row, "disabled": True, "closed": True, "reviewed": True}
        )
        if row["number"] == 1:
            with pytest.raises(ValueError, match="incomplete"):
                program.next_row(tmp_path, 48)
        assert program.report_unload(tmp_path, row, True, True, intervention=False)
        if row["number"] == 1:
            with pytest.raises(FileExistsError):
                program.report_unload(tmp_path, row, True, True, intervention=False)
            assert program.next_row(tmp_path, 48) == program.plan()[1]
    with pytest.raises(ValueError, match="32-row"):
        program.next_row(tmp_path, 32)
    with pytest.raises(ValueError, match="32-row"):
        program.next_row(tmp_path, 48)
    program.exclusive(tmp_path / "interim.json", {"test_only": True})
    with pytest.raises((ValueError, FileNotFoundError)):
        program.next_row(tmp_path, 48)
    (tmp_path / "V01/closed.json").write_text('{"item": null}', encoding="utf8")
    with pytest.raises(ValueError, match="Unresolved"):
        program.next_row(tmp_path, 48)


@pytest.mark.parametrize("case", ["no_unload", "unknown", "intervention", "timing", "disabled", "port"])
def test_stop_is_sticky(program, tmp_path, case):
    item = program.plan()[0]
    d = tmp_path / item["station"]
    d.mkdir()
    program.exclusive(
        d / "closed.json",
        {
            "item": item,
            "disabled": case != "disabled",
            "closed": case != "port",
            "reviewed": case != "timing",
        },
    )
    normal = case != "intervention"
    unloaded = None if case == "unknown" else case != "no_unload"
    program.report_unload(tmp_path, item, normal, unloaded, intervention=case == "intervention")
    with pytest.raises(ValueError):
        program.next_row(tmp_path, 48)
    assert program.read(d / "observed.json")["unloaded"] is unloaded


def test_batch_stop_during_active_session(program, tmp_path):
    d = tmp_path / "V01"
    d.mkdir()
    live = program.StopChannel(d / "STOP", batch_stop=tmp_path / "STOP")
    calls = []
    live.start_site_monitor(calls.append)
    try:
        assert not live.stop.is_set()
        (tmp_path / "STOP").touch()
        assert live.stop.wait(2)
        assert live.check_site_stop()
        assert calls == ["operator_stop_file"]
    finally:
        live.close_site_monitor()


@pytest.mark.parametrize("case", ["wrong_row", "expired", "foreign", "missing", "future"])
def test_fresh_touch(program, tmp_path, case):
    item = program.plan()[0]
    doc = program.operator_record(tmp_path, item)
    program.verify_operator(doc, item, tmp_path)
    if case == "wrong_row":
        doc["item"] = program.plan()[1]
    if case == "expired":
        doc["when"] -= 31_000_000_000
    if case == "future":
        doc["when"] += 31_000_000_000
    if case == "foreign":
        doc["site"] = "elsewhere"
    if case == "missing":
        doc["safety_confirmed"] = False
    with pytest.raises(ValueError, match="fresh"):
        program.verify_operator(doc, item, tmp_path)


def test_plan_digest_is_the_actual_table(program):
    import csv

    with (program.TASK / "next/evaluation.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for a, b in zip(rows, program.plan(), strict=True):
        assert a["attempt"] == b["station"] and int(a["number"]) == b["number"]
        assert a["method"] == b["method"] and a["object_slot"] == b["slot"]
        assert program.GOALS[a["target_slot"]] == b["target_N"]


def test_immediate_foreground_latch_while_worker_waits_for_disk(program, tmp_path, monkeypatch):
    import threading

    d = tmp_path / "V01"
    d.mkdir()
    live = program.StopChannel(d / "STOP", batch_stop=tmp_path / "STOP")
    lock = threading.Event()
    entered = threading.Event()
    signals = []
    native = Path.lstat

    def blocking(path):
        if path == d / "STOP":
            entered.set()
            assert lock.wait(2)
            raise OSError("I/O")
        return native(path)

    live.start_site_monitor(signals.append)
    try:
        monkeypatch.setattr(Path, "lstat", blocking)
        assert entered.wait(2)
        event = threading.Thread(target=live.request_local_stop)
        event.start()
        assert live.stop.wait(0.6)
        assert signals == ["operator_local_stop"]
        event.join(1)
    finally:
        lock.set()
        live.close_site_monitor()
    assert live.observed_reason == "operator_local_stop"


def test_no_startup_if_operator_changed_mind(program, tmp_path):
    live = program.StopChannel(tmp_path / "STOP")
    live.request_local_stop()
    assert live.stop.is_set()
    with pytest.raises(RuntimeError, match="Stop requested"):
        program.stop_pending(tmp_path, tmp_path / "V01", live)


def test_preview_advances_only_on_local_decisions(program, tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    try:
        win = tk.Tk()
    except tk.TclError:
        pytest.skip("No graphical display")
    win.withdraw()
    ui_mod = importlib.import_module("fv04_regrasp_ui")
    monkeypatch.setattr(
        ui_mod, "one_attended", lambda *args: pytest.fail("Preview requested a physical session")
    )
    try:
        ui = ui_mod.Station(tk, win, tmp_path, tmp_path, tmp_path, tmp_path, preview=True)
        win.update_idletasks()
        assert ui.stage == "ready" and ui.primary["state"] == "disabled"
        ui.trigger()
        assert not ui.busy
        for _, box in ui.checks:
            box.invoke()
        assert ui.primary["state"] == "normal"
        ui.trigger()
        ui.trigger()
        assert ui.busy
        win.after(380, win.quit)
        win.mainloop()
        assert ui.pending and ui.stage == "opening_ready"
        ui.primary.invoke()
        assert ui.stage == "opening_ready"
        ui.open_button.invoke()
        ui.open_button.invoke()
        assert ui.busy and ui.stage == "opening"
        win.after(370, win.quit)
        win.mainloop()
        assert ui.pending and ui.stage == "observe"
        ui.trigger()
        assert ui.item["number"] == 2 and ui.primary["state"] == "disabled"
        assert not any(x.get() for x, _ in ui.checks)
        ui.stop()
        ui.trigger()
        assert ui.finished and not ui.busy
        assert not list(tmp_path.iterdir())
    finally:
        win.destroy()


@pytest.mark.parametrize(
    "wrong",
    [
        "time",
        "operator",
        "activation",
        "limit",
        "stop",
        "scope",
        "parameters",
        "target",
        "wrong_id",
        "profile",
        "order",
        None,
    ],
)
def test_development_eligibility_only_uses_local_fixture(program, tmp_path, wrong):
    batch_id = "unit-test"
    rows = program.plan()
    row = rows[0]
    d = tmp_path / "V01"
    d.mkdir()
    click = program.operator_record(tmp_path, row)
    program.exclusive(d / "local-ready.json", click)
    test = {
        "code": "unittest",
        "purpose": program.SCOPE,
        "tune": "test",
        "physical": False,
        "order": rows,
        "methods": {"fixed": [0.5, 18]},
    }
    if wrong == "activation":
        test["physical"] = True
    if wrong == "order":
        test["order"] = list(reversed(rows))
    program.exclusive(tmp_path / "lock.json", test)
    batch = {
        "purpose": program.SCOPE,
        "code": "unittest",
        "authority_id": batch_id,
        "authorization_source": "unit-test-only",
        "path": tmp_path.resolve().as_posix(),
        "through": 48,
        "lock": program.sha256_file(tmp_path / "lock.json"),
    }
    if wrong == "limit":
        batch["through"] = 1
    program.exclusive(tmp_path / "onsite.json", batch)
    a = {
        "purpose": program.SCOPE,
        "number": 1,
        "batch": batch_id,
        "authority_id": click["id"],
        "operator_sha256": program.sha256_file(d / "local-ready.json"),
        "authorization_source": "unit-test-only",
        "batch_lock": batch["lock"],
    }
    if wrong == "operator":
        a["authority_id"] = "mismatch"
    if wrong == "scope":
        a["authorization_source"] = "altered"
    if wrong == "stop":
        (tmp_path / "STOP").touch()
    info = {
        "revision": "unittest",
        "profile": program.SERIES,
        "tune_sha256": "test",
        "method": "fixed",
        "target_N": 2.0,
        "slot": "B",
    }
    if wrong == "target":
        info["target_N"] = 3.0
    if wrong == "profile":
        info["profile"] = "calibration"
    cfg = SimpleNamespace(
        runtime=SimpleNamespace(
            object_id="development_bottle_A" if wrong == "wrong_id" else "development_bottle_B"
        ),
        teacher=SimpleNamespace(kp_deg_per_N=0.5, ki_deg_per_N_s=12 if wrong == "parameters" else 18),
    )
    policy = SimpleNamespace(learned=False, source="fixed_ip", adaptive=None)
    at = click["when"] + (30_000_000_000 if wrong == "time" else 1)
    if wrong is None:
        check_development(d, a, info, cfg, policy, at)
    else:
        with pytest.raises(ValueError):
            check_development(d, a, info, cfg, policy, at)


def test_immutable_interim_stage(program, tmp_path):
    import hashlib

    lock = {"order": program.plan(), "code": "unit"}
    program.exclusive(tmp_path / "lock.json", lock)
    batch = {
        "path": tmp_path.resolve().as_posix(),
        "through": 48,
        "lock": program.sha256_file(tmp_path / "lock.json"),
        "code": "unit",
    }
    program.exclusive(tmp_path / "onsite.json", batch)
    for row in lock["order"][:32]:
        d = tmp_path / row["station"]
        (d / "physical-01/trace").mkdir(parents=True)
        (d / "isolated-mock").mkdir()
        for name in [
            "local-ready.json",
            "physical-consumed.json",
            "approval.json",
            "owner-claimed.json",
            "open-passive.json",
            "post-stop.json",
            "physical-01/preflight.json",
            "isolated-mock/execution.json",
            "physical-01/trace/manifest.json",
        ]:
            program.exclusive(d / name, {"unit_test_only": row["station"]})
        path = d / "physical-01/execution.json"
        program.exclusive(
            path,
            {
                "code": "unit",
                "physical": True,
                "window_pass": True,
                "score": {"accepted": 4},
                "unit_test_only": True,
            },
        )
        program.exclusive(
            d / "closed.json",
            {
                "receipt": hashlib.sha256(path.read_bytes()).hexdigest(),
                "item": row,
                "version": "unit",
                "closed": True,
                "disabled": True,
                "reviewed": True,
            },
        )
        program.report_unload(tmp_path, row, True, True, intervention=False)
    result = program.stage_binding(tmp_path, 32)
    program.exclusive(tmp_path / "interim.json", {**result, "adaptive_effective_by_slot": {"A": 1, "B": 0}})
    assert program.next_row(tmp_path, 48)["number"] == 33
    (tmp_path / "V12/open-passive.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="Unbound"):
        program.next_row(tmp_path, 48)
