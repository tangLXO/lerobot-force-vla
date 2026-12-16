"""The FV05 operator panel with an in-memory worker. No process, device or transport."""

import importlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from lerobot.force_rl.fv05_continuous import CONTINUOUS, Program


class Worker:
    """Capture command vectors and stop messages without ever starting a program."""

    def __init__(self, ui):
        self.state_enum = ui.QtCore.QProcess.ProcessState
        self.active = False
        self.writes = []
        self.pending = b""
        self.settings = None

    def state(self):
        return self.state_enum.Running if self.active else self.state_enum.NotRunning

    def start(self, executable, args):
        assert not self.active and not self.writes
        assert Path(args[1]).name == "fv05_pilot_entry.py"
        self.active = True
        self.settings = json.loads(args[args.index("--settings") + 1])
        self.pending = b"READY only-a-test locked-configuration\n"

    def write(self, data):
        self.writes.append(data)
        return len(data)

    def readAllStandardOutput(self):  # noqa: N802 - Qt interface
        data, self.pending = self.pending, b""
        return data

    def closeWriteChannel(self):  # noqa: N802 - Qt interface
        self.active = False


@pytest.fixture
def default_panel(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    ui = importlib.import_module("fv05_pilot_ui")
    app = ui.W.QApplication.instance() or ui.W.QApplication([])
    view = ui.Panel(tmp_path)
    view.worker = Worker(ui)
    view.setAttribute(ui.QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen)
    view.show()
    app.processEvents()
    try:
        yield view, ui
    finally:
        view.worker.active = False
        view.close()
        view.deleteLater()
        app.processEvents()


@pytest.fixture
def panel(default_panel):
    """Exercise the original single-probe workflow explicitly."""
    view, _ = default_panel
    view.probe_mode.setCurrentIndex(0)
    view.burst_fields["budget_deg"].setText("1.2")
    return default_panel


def test_checkpoint_ui_separates_resume_from_weight_start(default_panel, monkeypatch):
    p, ui = default_panel
    p.total.setText("50")
    plan = p.program()
    site = p.desktop / "outputs/fv05_v3/field/example"
    site.mkdir(parents=True)
    config = {"A": {"scope": "B", "steady": 0.1}}
    data = json.dumps({"study": CONTINUOUS, "program": asdict(plan), "configs": config}).encode()
    (site / "lock.json").write_bytes(data)
    (site / "grant.json").write_text(json.dumps({"lock": ui.hashlib.sha256(data).hexdigest()}))
    base = {
        "version": "A4",
        "source": "example",
        "base_epoch": 0,
        "total": 50,
        "through": 4,
        "route": "A",
        "sha256": "a" * 64,
    }
    monkeypatch.setattr(
        ui,
        "list_sources",
        lambda field: [
            {**base, "mode": "resume", "completed": 4},
            {**base, "mode": "weights", "completed": 0},
        ],
    )
    p.refresh_sources()
    p.start_from.setCurrentIndex(2)
    assert p.program().slot(1).version == "A4" and p.table.item(3, 5).text() == "更新为 A8"
    assert p.plan_controls.isEnabled()
    p.start_from.setCurrentIndex(1)
    assert p.group.value() == 2 and p.table.item(0, 0).text() == "5" and p.table.item(0, 1).text() == "A4"
    assert "46" in p.launch.text() and p.plan_controls.isEnabled()
    assert p.probe_controls.isEnabled() and not p.route.isEnabled() and p.params.isEnabled()
    assert p.scope.isEnabled() and not p.edits["r_steps"].isEnabled()
    for name, value in {"actor_lr": "3e-5", "q_lr": "0.0002", "batch": "128", "actor_interval": "2"}.items():
        assert p.edits[name].isEnabled()
        p.edits[name].setText(value)
    p.total.setText("4")
    p.prepare_button.click()
    assert not p.worker.active and "已有 4 抓" in p.status.text()
    p.total.setText("8")
    p.random_fields["max_n"].setText("4")
    p.burst_fields["budget_deg"].setText("50")
    p.burst_fields["amplitudes"].setText("0.08")
    p.burst_fields["ticks"].setText("9")
    p.starts.setText("253,253,255,255")
    assert p.return_settings() == {"max_travel_deg": 50, "max_seconds": 3.5}
    p.return_travel.setText("42")
    p.return_timeout.setText("4.2")
    assert p.program().start_at(5) == -253 and p.program().return_at(6) == -255
    assert p.program().random["max_n"] == 4 and p.program().bursts["ticks"] == [9] * 4
    assert p.group.minimum() == 2 and p.burst_pair.minimum() == 3 and "剩余 4 抓" in p.launch.text()
    p.prepare_button.click()
    assert not p.start_from.isEnabled() and not p.launch.isEnabled() and not p.worker.writes
    assert p.worker.settings["selection"]["mode"] == "resume"
    assert p.worker.settings["return_motion"] == {"max_travel_deg": 42, "max_seconds": 4.2}
    assert not p.return_travel.isEnabled() and not p.return_timeout.isEnabled()
    assert p.worker.settings["actor_lr"] == 3e-5 and p.worker.settings["q_lr"] == 0.0002
    assert p.worker.settings["batch"] == 128 and p.worker.settings["actor_interval"] == 2
    assert not p.params.isEnabled() and p.settings(p.program()) == p.worker.settings


def test_every_group_and_version_preview(panel):
    p, ui = panel
    assert not p.launch.isEnabled() and p.program().total == 20
    assert p.mode.currentData() == "random"
    p.mode.setCurrentIndex(1)
    assert p.program() == Program(20)
    assert p.table.verticalScrollBar().maximum() == 0
    assert p.group.maximum() == 5
    assert "A4" in p.transition.text() and "第 5 抓" in p.transition.text()
    p.next_group.click()
    assert p.group.value() == 2 and p.table.item(0, 1).text() == "A4"
    p.previous.click()
    assert p.group.value() == 1
    p.route.setCurrentIndex(1)
    p.first.setCurrentIndex(1)
    p.second.setCurrentIndex(0)
    p.probe1.setCurrentIndex(1)
    p.probe2.setCurrentIndex(3)
    p.total.setText("13")
    assert p.group.maximum() == 4
    plan = Program(13, "R", "Y", "X", "step", "hold")
    for pos in range(1, 14):
        row = plan.slot(pos)
        p.group.setValue(row.batch)
        assert p.program() == plan
        cells = [p.table.item(row.position - 1, c).text() for c in range(6)]
        assert cells[:4] == [
            str(pos),
            row.version,
            ui.GOALS[row.condition].removesuffix(" N"),
            ui.PROBES[plan.probe(pos)],
        ]
        assert cells[4] == ("+ 闭向" if row.sign == "+" else "− 开向")
    assert p.table.isRowHidden(1) and not p.next_group.isEnabled()
    assert "第 13 抓" in p.transition.text() and "只保存" in p.schedule.text()
    assert not p.scope.isEnabled() and p.edits["r_steps"].isEnabled()
    assert not p.worker.active and not p.worker.writes


@pytest.mark.parametrize("value", ["0", "-3", "2.5", "", "nan"])
def test_invalid_total_blocks_preparation(panel, value):
    p, _ = panel
    p.total.setText(value)
    p.prepare()
    assert not p.worker.active and not p.launch.isEnabled() and "正整数" in p.status.text()


def test_explicit_permission_for_entire_exact_plan_and_stop(panel):
    p, _ = panel
    p.total.setText("337")
    p.route.setCurrentIndex(1)
    p.width.setCurrentIndex(2)
    p.probe2.setCurrentIndex(2)
    p.group.setValue(2)
    p.prepare_button.click()
    plan = Program(337, "R", "X", "Y", "build", "return_step", random=p.program().random)
    assert p.worker.settings["program"] == asdict(plan)
    assert p.worker.settings["half_width"] == 0.1 and not p.worker.writes
    assert not p.proof.isEnabled() and not p.plan_controls.isEnabled()
    p.read()
    p.group.setValue(85)
    assert p.table.item(0, 1).text() == "R336" and p.program() == plan
    p.person.setText("in-memory mock")
    p.history.setText("simulated")
    for k, box in p.boxes.items():
        if k not in ("version_switch", "range_confirmed"):
            box.setChecked(True)
    p.start()
    assert not p.launch.isEnabled() and not p.worker.writes
    p.boxes["version_switch"].setChecked(True)
    assert not p.launch.isEnabled()
    p.boxes["range_confirmed"].setChecked(True)
    assert p.launch.isEnabled()
    p.launch.click()
    p.start()
    assert len(p.worker.writes) == 1
    command = json.loads(p.worker.writes[0])
    assert command["version_switch"] and command["range_confirmed"] and command["study"] == CONTINUOUS
    assert command["challenge"] == "only-a-test" and command["lock"] == "locked-configuration"
    assert not p.params.isEnabled() and not p.launch.isEnabled()
    p.site.mkdir(parents=True)
    p.parent_requested("STOP")
    assert p.worker.writes[-1] == b"STOP\n" and (p.site / "STOP").is_file()
    assert not p.launch.isEnabled()


@pytest.mark.parametrize(
    "count,used,saved", [(1, "S0", "S0"), (4, "S0", "A4"), (8, "A4", "A8"), (11, "A8", "A8")]
)
def test_final_used_and_saved_are_distinct(panel, count, used, saved):
    p, ui = panel
    p.total.setText(str(count))
    p.prepare()
    p.read()
    p.person.setText("offline test")
    p.history.setText("offline test")
    for box in p.boxes.values():
        box.setChecked(True)
    p.start()
    p.site.mkdir(parents=True)
    data = {
        "study": CONTINUOUS,
        "program": asdict(p.program()),
        "evidence": "physical",
        "unloaded": count,
        "last_used": used,
        "last_version": saved,
        "updates": [{"version": f"A{i}"} for i in range(4, count + 1, 4)],
    }
    (p.site / "summary.json").write_text(json.dumps(data), encoding="utf8")
    p.worker.active = False
    p.done(0, ui.QtCore.QProcess.ExitStatus.NormalExit)
    assert f"最后一抓使用 {used}" in p.status.text()
    if count >= 4:
        assert f"最新保存 {saved}" in p.status.text()
    assert not p.launch.isEnabled() and not any(box.isChecked() for box in p.boxes.values())
    assert not p.person.text() and p.plan_controls.isEnabled()


def test_random_preview_matches_both_grasps_and_does_not_resample_on_scroll(panel, monkeypatch):
    p, ui = panel
    assert p.program().random["dwell_s"] == [4.0, 4.0, 5.0, 5.0]
    fields = p.random_fields
    for k, v in {
        "min_n": "1.5",
        "max_n": "3.5",
        "step_n": "0.25",
        "max_jump_n": "0.5",
        "seed": "17",
        "stages": "5",
        "dwell_s": "3，4,5,5.5,6",
    }.items():
        fields[k].setText(v)
    plan = p.program()
    assert plan.random == {
        "min_n": 1.5,
        "max_n": 3.5,
        "step_n": 0.25,
        "max_jump_n": 0.5,
        "seed": 17,
        "dwell_s": [3.0, 4.0, 5.0, 5.5, 6.0],
    }
    for page in (3, 1, 5, 2, 1):
        p.group.setValue(page)
        for i in range(4):
            slot = (page - 1) * 4 + i + 1
            assert p.table.item(i, 2).text() == ui.sequence_text(plan.cycle(slot).goals)
            assert p.table.item(i, 2).text() == p.table.item(i ^ 1, 2).text()
        assert ui.sequence_text(plan.cycle(1).dwell_s) in p.dwell.text()
        assert p.program() == plan
    monkeypatch.setattr(ui.secrets, "randbits", lambda _: 321)
    p.fixed_seed.setChecked(True)
    p.redraw.click()
    assert p.program() == plan
    p.fixed_seed.setChecked(False)
    p.redraw.click()
    assert p.program().random["seed"] == 321
    p.prepare()
    p.redraw.click()
    assert p.worker.settings["program"] == asdict(p.program())
    assert "321" in p.confirmation.text()


@pytest.mark.parametrize(
    "field,value",
    [
        ("min_n", "0"),
        ("max_n", "-2"),
        ("step_n", "0.3"),
        ("max_jump_n", "0.2"),
        ("seed", "-1"),
        ("stages", "0"),
        ("dwell_s", "3,4"),
        ("dwell_s", "2.9"),
        ("dwell_s", "nan"),
        ("stages", "99999999999"),
    ],
)
def test_invalid_range_is_never_sent(panel, field, value):
    p, _ = panel
    p.random_fields[field].setText(value)
    p.prepare()
    assert not p.worker.active and p.site is None
    assert p.schedule.text() == p.status.text()


def test_single_plateau_and_equal_duration_input(panel):
    p, _ = panel
    p.random_fields["dwell_s"].setText("3.5")
    assert p.program().random["dwell_s"] == [3.5] * 4
    p.random_fields["stages"].setText("1")
    p.random_fields["max_n"].setText("2")
    assert p.program().cycle(1).goals == [2.0]
    p.probe1.setCurrentIndex(1)
    p.prepare()
    assert not p.worker.active and "单段" in p.status.text()
    p.probe1.setCurrentIndex(3)
    p.prepare()
    assert p.worker.settings["program"]["random"]["dwell_s"] == [3.5]


def test_fixed_mode_does_not_need_random_range_authorization(panel):
    p, _ = panel
    p.mode.setCurrentIndex(1)
    p.prepare()
    p.read()
    p.person.setText("fixture")
    p.history.setText("fixture")
    for key, box in p.boxes.items():
        if key != "range_confirmed":
            box.setChecked(True)
    assert p.launch.isEnabled() and p.boxes["range_confirmed"].isHidden()
    p.start()
    assert json.loads(p.worker.writes[0])["range_confirmed"] is False


def test_changed_plan_after_preparation_is_cancelled(panel):
    p, _ = panel
    p.prepare()
    p.read()
    p.person.setText("fixture")
    p.history.setText("fixture")
    for box in p.boxes.values():
        box.setChecked(True)
    p.random_fields["seed"].setText(str((p.program().random["seed"] + 1) % 2**32))
    p.start()
    assert p.worker.writes == [b"STOP\n"] and p.stopped
