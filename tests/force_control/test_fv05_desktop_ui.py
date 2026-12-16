"""Exercise both launchers with isolated test processes. No devices or real trainer."""

import importlib
import json
import os
import time

import pytest

from tests.force_control import test_desktop_ui

application = test_desktop_ui.application
desktop = test_desktop_ui.desktop


def wait_for(application, condition):
    deadline = time.monotonic() + 7
    while not condition() and time.monotonic() < deadline:
        application.processEvents()
        test_desktop_ui.QtTest.QTest.qWait(10)
    assert condition()


@pytest.fixture
def page(desktop, monkeypatch, tmp_path):
    window, controller = desktop
    module = importlib.import_module("desktop.fv05_page")
    monkeypatch.setattr(module, "PROJECT", tmp_path)
    (tmp_path / module.TRAIN).parent.mkdir(parents=True)
    settings = module.QtCore.QSettings(
        str(tmp_path / "settings.ini"), module.QtCore.QSettings.Format.IniFormat
    )
    panel = window.fv05
    panel.settings = settings
    panel._restore(settings)
    window.navigation.setCurrentRow(7)
    assert window.pages.currentWidget() == panel.page
    assert window.navigation.currentItem().text() == "FV05 自动训练"
    return panel, window, controller, module


def test_offline_parameters_restore_unique_output_and_check_only(page, tmp_path, application):
    panel, window, controller, module = page
    (tmp_path / module.TRAIN).write_text(
        "import sys, json, os, pathlib\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
        "out.mkdir(parents=True, exist_ok=False)\n"
        "data = [sys.argv[1:], os.environ['PYTHONPATH'], os.getcwd()]\n"
        "(out/'summary.json').write_text(json.dumps(data))\n"
        "print('offline test')\n"
    )
    window.resize(1050, 700)
    application.processEvents()
    assert panel.page.horizontalScrollBar().maximum() == 0
    assert not panel.launch.isEnabled()
    panel.edits["q-lr"].setText("nan")
    panel.run.click()
    assert not panel.job.busy and "Q 学习率" in panel.status.text()
    panel.edits["q-lr"].setText("2e-4")
    panel.ablate.setChecked(True)
    panel.choices["routes"].setCurrentIndex(1)
    panel.check.click()
    assert panel.job.busy and not panel.run.isEnabled() and not panel.controls.isEnabled()
    wait_for(application, lambda: not panel.job.busy)
    assert panel.open_folder.isEnabled() and panel.summary.isEnabled()
    assert "offline test" in panel.log.toPlainText()
    output = panel.output
    args, pythonpath, cwd = json.loads((output / "summary.json").read_text())
    assert cwd == str(tmp_path) and pythonpath.split(os.pathsep) == [str(tmp_path / "src"), str(tmp_path)]
    assert "--check-only" in args and "--ablate" not in args
    assert args[args.index("--q-lr") + 1] == "2e-4"
    assert args[args.index("--scope") + 1] == "B"
    assert args[args.index("--split") + 1] == "shared"
    panel._restore(None)
    assert panel.edits["q-lr"].text() == "1e-4"
    panel._restore(panel.settings)
    assert panel.edits["q-lr"].text() == "2e-4" and panel.choices["routes"].currentData() == "sac"
    panel.run.click()
    wait_for(application, lambda: not panel.job.busy)
    assert panel.output != output and output.is_dir()
    args = json.loads((panel.output / "summary.json").read_text())[0]
    assert "--ablate" in args and "--check-only" not in args
    assert not controller.calls


def test_offline_cancel_and_missing_program(page, application, tmp_path):
    panel, _, controller, module = page
    (tmp_path / module.TRAIN).write_text("import time\ntime.sleep(30)\n")
    panel.run.click()
    assert panel.cancel.isEnabled()
    panel.cancel.click()
    wait_for(application, lambda: not panel.job.busy)
    assert "已取消" in panel.status.text()
    assert not controller.calls


def test_field_requires_disconnected_quiescent_controller_and_no_pending_requests(page, monkeypatch):
    panel, window, controller, _ = page
    monkeypatch.setattr(window, "demo", False)
    window.poll()
    assert panel.launch.isEnabled()
    controller.view.state = "monitoring"
    panel.launch.click()
    assert not panel.launch.isEnabled() and not panel.field_active
    controller.view.state = "disconnected"
    controller.view.exit_confirmed = False
    window.poll()
    assert not panel.launch.isEnabled()
    controller.view.exit_confirmed = True
    window.student_training.job.busy = True
    window.poll()
    assert not panel.launch.isEnabled()
    window.student_training.job.busy = False
    request = window.dispatch("connect")
    window.poll()
    assert not panel.launch.isEnabled()
    controller.view.operation_results = ({"request_id": request},)
    window.poll()
    assert panel.launch.isEnabled()


def test_field_stop_and_close_cooperate_without_killing_child(page, tmp_path, application, monkeypatch):
    panel, window, controller, module = page
    # This child only acknowledges text messages and exits on CLOSE.
    (tmp_path / module.FIELD).write_text(
        "import sys, pathlib\n"
        "assert sys.argv[1:] == ['--desktop', str(pathlib.Path.cwd())]\n"
        "for cmd in sys.stdin:\n"
        "    pathlib.Path(cmd.strip()).touch()\n"
        "    if cmd.strip() == 'CLOSE': break\n"
    )
    monkeypatch.setattr(window, "demo", False)
    window.poll()
    panel.launch.click()
    assert panel.field_active and not window.pages.isEnabled() and not window.navigation.isEnabled()
    assert window.dispatch("connect") is None and not controller.calls
    window.stop_button.click()
    wait_for(application, lambda: (tmp_path / "STOP").exists())
    assert panel.field_active and not controller.calls
    window.demo = True
    window.close()
    assert not controller.closed
    wait_for(application, lambda: not panel.field_active and controller.closed)
    assert (tmp_path / "CLOSE").exists()
    assert window.pages.isEnabled() and window.navigation.isEnabled()
