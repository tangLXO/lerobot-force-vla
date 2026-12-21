"""No-device checks for operator gating and stop propagation, including burst commands."""

import importlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests.force_control.test_fv05_pilot_station import batch as mock_batch

batch = mock_batch


def test_acquisition_child_does_not_load_training():
    entry = Path(__file__).resolve().parents[2] / "examples/force_student/fv05_pilot_entry.py"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy,sys;runpy.run_path(sys.argv[1],run_name='__mp_main__');"
            "assert not set(sys.modules).intersection({'torch','fv05_pilot_run','fv05_between','PySide6'})",
            str(entry),
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "cause,expected",
    [
        ("ValueError('Grant shorter than approach and hold')", "采集启动超时"),
        ("TimeoutError('no sample')", "no sample"),
    ],
)
def test_missing_window_keeps_start_failure(pilot, tmp_path, cause, expected):
    from fv05_owner import verify

    folder = tmp_path / "F003/physical-01"
    (folder / "trace").mkdir(parents=True)
    (folder / "trace/manifest.json").write_text(json.dumps({"metadata": {}}))
    (folder / "execution.json").write_text(json.dumps({"failure": cause, "rows": 0}))
    with pytest.raises(ValueError, match="F003.*" + expected):
        verify(folder, (None,) * 5, physical=True)


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv05_pilot_run")


def test_interrupted_force_gap_on_resume(pilot, tmp_path):
    from fv05_sources import interrupted_hold, resume_warning

    folder = tmp_path / "F034"
    (folder / "physical-01").mkdir(parents=True)
    closed = {"closed": True, "reviewed": False, "after_N": 3.23385, "operator_stop": False}
    score = {
        "status": "incomplete",
        "window": {"max_gap_ns": 10_000_000},
        "primary": {"longest_gap_ns": 10_362_300, "segments": [{}, {}, {}, {"longest_gap_ns": 10_362_300}]},
        "diagnostic": {"longest_gap_ns": 10_362_300},
    }
    (folder / "closed.json").write_text(json.dumps(closed))
    (folder / "physical-01/execution.json").write_text(json.dumps({"score": score}))
    assert not resume_warning(tmp_path, 34)
    (folder / "interrupted.json").touch()
    message = resume_warning(tmp_path, 34)
    assert message == interrupted_hold(34, closed, score)
    assert "第 34 抓第 4 段" in message and "10.3623 ms，超过 10 ms" in message
    assert "未执行回开" in message and "3.23 N" in message
    assert "停止请求" in interrupted_hold(34, dict(closed, operator_stop=True), score)
    assert "间隔" not in interrupted_hold(34, closed, dict(score, within_window_fault=True))
    transport = dict(
        score,
        within_window_fault=True,
        failures=["gripper: TimeoutError: B601 read has less than one millisecond remaining"],
    )
    detail = interrupted_hold(99, closed, transport)
    assert "B601" in detail and "不足 1 ms" in detail and "执行结果未确认" in detail
    assert "间隔" not in detail and "未执行回开" in detail
    score["window"]["max_gap_ns"] = 10_362_300
    assert "超过" not in interrupted_hold(34, closed, score)
    (folder / "physical-01/execution.json").write_text("{")
    assert "请现场确认卸载" in resume_warning(tmp_path, 34)


def test_click_bound_to_current_plan_and_opens_no_transport(batch, pilot, monkeypatch):
    site, _, lock, grant = batch
    monkeypatch.setattr(pilot, "verify_fixtures", lambda _site: grant["opening_rehearsal"])
    decision = {
        "action": "start",
        "challenge": "token",
        "lock": grant["lock"],
        "study": pilot.PILOT,
        "operator": "fixture",
        "history": "mock",
        "when": time.perf_counter_ns(),
        "ready": True,
        "supervised": True,
        "return": True,
        "training": True,
    }
    for k in (
        "ready",
        "supervised",
        "return",
        "training",
        "history",
        "operator",
        "lock",
        "challenge",
        "when",
    ):
        with pytest.raises(ValueError):
            pilot.authorization(site, lock, {**decision, k: False}, "token")
    auth, placements = pilot.authorization(site, lock, decision, "token")
    assert auth["version_switch"] is False and auth["training"] is True
    assert [x["number"] for x in placements] == list(range(1, 9))
    assert not (site / "grant.json").exists()
    (site / "STOP").touch()
    with pytest.raises(InterruptedError):
        pilot.authorization(site, lock, decision, "token")


def test_pipe_stop_or_eof_cannot_be_swallowed_by_start(pilot, monkeypatch, tmp_path):
    import supervisor_pipe

    for suffix in (b"STOP\n", b""):
        data = iter(bytes([c]) for c in b'{"action":"start"}\n' + suffix)
        with monkeypatch.context() as patch:
            patch.setattr(supervisor_pipe.os, "read", lambda _fd, n, data=data: next(data, b""))
            patch.setattr(supervisor_pipe, "connected_after_empty_read", lambda: False)
            event = threading.Event()
            assert json.loads(pilot.read_command()) == {"action": "start"}
            folder = tmp_path / ("stop" if suffix else "eof")
            folder.mkdir()
            pilot.guard_pipe(folder, event)
            assert event.is_set() and (folder / "STOP").is_file()
            assert json.loads((folder / "stop-source.json").read_bytes())["reason"] == (
                "stop_command" if suffix else "channel_closed"
            )


@pytest.mark.parametrize("result", ["stop_command", "channel_closed", "channel_error"])
def test_spawn_empty_pipe_read_is_ignored_only_while_connected(pilot, monkeypatch, tmp_path, result):
    import supervisor_pipe

    abort = threading.Event()
    messages = iter([b"", b"", b"S" if result == "stop_command" else b""])
    probes = iter([True, True, False])

    def receive(fd, size):
        assert fd == 0 and size == 1
        assert not abort.is_set() and not (tmp_path / "STOP").exists()
        return next(messages)

    def connected():
        if not (status := next(probes)) and result == "channel_error":
            raise OSError("channel probe failed")
        return status

    monkeypatch.setattr(supervisor_pipe.os, "read", receive)
    monkeypatch.setattr(supervisor_pipe, "connected_after_empty_read", connected)
    pilot.guard_pipe(tmp_path, abort)
    assert abort.is_set() and (tmp_path / "STOP").exists()
    assert json.loads((tmp_path / "stop-source.json").read_bytes())["reason"] == result
    assert not list(messages)


def test_supervisor_stop_latched_during_return_even_without_stop_file(pilot, tmp_path):
    from fv05_field import SupervisedStop, return_channel

    d = tmp_path / "F001"
    d.mkdir()
    abort = threading.Event()
    live = SupervisedStop(tmp_path, d, abort)
    closed = {
        "reviewed": True,
        "disabled": True,
        "resources_released": True,
        "closed": True,
        "operator_stop": False,
    }
    opening = return_channel(tmp_path, d, live, closed)
    abort.set()
    assert live.check_site_stop() and opening.check_site_stop()
    with pytest.raises(RuntimeError):
        return_channel(tmp_path, d, live, closed)


@pytest.mark.parametrize("bad_slot", [None, 3, 6, 8])
def test_grasp_grouping_and_no_retry_after_unconfirmed_unload(batch, pilot, monkeypatch, bad_slot):
    site, _, lock, grant = batch
    calls = []

    def fake_single(_desktop, _root, site, _lock, _grant, slot, _placement, *, abort):
        d = site / f"F{slot.number:03}"
        d.mkdir()
        calls.append(slot.number)
        (d / "record.json").write_text(
            json.dumps(
                {
                    "opening": "missing" if slot.number == bad_slot else "open",
                    "slot": vars(slot),
                    "reason": "timed",
                    "evidence": "physical",
                }
            ),
            encoding="utf8",
        )

    monkeypatch.setattr(pilot, "single", fake_single)
    monkeypatch.setattr(pilot, "opening_manifest", lambda _: "open")
    monkeypatch.setattr(pilot, "train_completed", lambda _, __, route: calls.append(route))

    def run():
        pilot.run_batch(
            site,
            site,
            lock,
            grant,
            [{"target_N": item["target_N"]} for item in lock["order"]],
            threading.Event(),
        )

    if bad_slot is None:
        run()
        assert calls == [1, 2, 3, 4, 5, 6, "R", 7, 8, "A"]
        with pytest.raises(FileExistsError):
            run()
    else:
        with pytest.raises(RuntimeError, match="独立卸载"):
            run()
        assert calls[-1] == bad_slot and "A" not in calls and ("R" in calls) == (bad_slot > 6)
        assert not (site / "summary.json").exists()


def test_panel_load_and_reset_never_authorize(pilot, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    ui = importlib.import_module("fv05_pilot_ui")
    app = ui.W.QApplication.instance() or ui.W.QApplication([])
    p = ui.Panel(tmp_path)
    app.processEvents()
    assert not p.launch.isEnabled() and not p.proof.isEnabled()
    p.start()
    assert p.worker.state() == ui.QtCore.QProcess.ProcessState.NotRunning
    p.edits["actor_lr"].setText("nan")
    p.prepare()
    assert not p.site
    p.token = ("mock", "hash")
    p.person.setText("fixture")
    p.history.setText("fixture")
    for box in p.boxes.values():
        assert not p.launch.isEnabled()
        box.setChecked(True)
    assert p.launch.isEnabled()
    p.ready_state("cancelled")
    assert not p.launch.isEnabled() and not any(b.isChecked() for b in p.boxes.values())
    p.close()
