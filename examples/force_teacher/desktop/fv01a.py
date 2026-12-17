"""One optional stationary demonstration batch on the existing I-P tuning page."""

import json
import os
import sys
from pathlib import Path

from b601_session import PROJECT

from lerobot.utils.import_utils import _pyside6_available

from .widgets import CollapsibleBox

if _pyside6_available:
    from PySide6 import QtCore, QtWidgets


class CaptureBox(CollapsibleBox):
    def __init__(self, window):
        super().__init__("01-A · 静臂夹爪示范采集")
        self.window = window
        self.active = self.running = self.closing = self.stopping = False
        self.telemetry = {}
        self.fields = {}
        grid = QtWidgets.QGridLayout(self.content)
        for i, (key, caption, default) in enumerate(
            (
                ("dataset", "数据集", ""),
                ("object_name", "物体", ""),
                ("placement", "摆位编号", ""),
                ("count", "计划抓数", ""),
                ("low", "最小均力 N", "1.0"),
                ("high", "最大均力 N", "8.0"),
                ("open_deg", "开位 °", "-252"),
                ("return_speed", "回开 °/s", "20"),
                ("hold_s", "控力 s", "3"),
                ("interval_s", "抓间隔 s", "1"),
                ("seed", "种子", ""),
            )
        ):
            row, col = divmod(i, 2)
            grid.addWidget(QtWidgets.QLabel(caption), row, 2 * col)
            edit = self.fields[key] = QtWidgets.QLineEdit(default)
            edit.setAccessibleName(caption)
            grid.addWidget(edit, row, 2 * col + 1)
        self.fields["seed"].setPlaceholderText("留空随机")
        self.fields["open_deg"].setToolTip("首抓空载定位和正常回开共用。250 或 -250 均表示 -250°。")
        self.fields["placement"].setPlaceholderText("重摆后更新")
        self.continuous = QtWidgets.QCheckBox("连续采集")
        grid.addWidget(self.continuous, 5, 2, 1, 2)
        self.plan = QtWidgets.QPushButton("生成并保存目标力列表")
        self.plan.clicked.connect(self.prepare)
        grid.addWidget(self.plan, 6, 0, 1, 4)
        self.preview = QtWidgets.QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setFixedHeight(78)
        self.preview.setPlaceholderText(
            "请保持工作台未连接。沿用下方 I-P 参数和接近速度。目标力按列表执行，首抓自动空载定位。"
        )
        grid.addWidget(self.preview, 7, 0, 1, 4)
        self.checks = []
        if not window.demo:
            for i, caption in enumerate(
                (
                    "物体完好、摆位和承托牢固，已核实力区、增益和行程",
                    "六轴静止、夹爪空载有间隙，手已移开，有人值守急停",
                    "允许首抓空载定位、单轴采集、正常回开及卸载核验",
                )
            ):
                check = QtWidgets.QCheckBox(caption)
                check.setEnabled(False)
                check.toggled.connect(self.selection)
                grid.addWidget(check, 8 + i, 0, 1, 4)
                self.checks.append(check)
        self.start = QtWidgets.QPushButton("开始采集")
        self.start.setObjectName("primary")
        self.start.setEnabled(False)
        self.start.clicked.connect(self.trigger)
        grid.addWidget(self.start, 11, 0, 1, 4)
        self.worker = QtCore.QProcess(self)
        self.worker.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.ForwardedErrorChannel)
        self.worker.readyReadStandardOutput.connect(self.read)
        self.worker.finished.connect(self.finished)
        self.worker.errorOccurred.connect(self.failed)

    @property
    def state(self):
        return "disconnected" if self.stopping else "running"

    def form(self):
        draft = self.window._form_payload()
        return {
            "values": draft["values"],
            "toggles": draft["toggles"],
            "calibration": str(self.window.controller.snapshot().calibration_path),
            "batch": {k: v.text().strip() for k, v in self.fields.items()},
            "continuous": self.continuous.isChecked(),
        }

    def reason(self):
        snapshot = self.window.controller.snapshot()
        if self.window.demo:
            return "" if snapshot.state == "disconnected" else "请先停止演示并断开"
        return self.window.fv05._reason(snapshot)

    def prepare(self):
        if self.active:
            self.stop()
            return
        if reason := self.reason():
            self.window.feedback.setText(reason)
            return
        script = Path("examples/force_student/fv04_teacher_entry.py")
        root = (
            PROJECT
            if (PROJECT / script.with_name("fv01a_ui.py")).is_file()
            else Path.home() / ".codex/worktrees/fv01a/lerobot-force-vla"
        )
        if not (root / script.with_name("fv01a_ui.py")).is_file():
            self.window.feedback.setText("找不到 01-A 采集程序")
            return
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONPATH", os.pathsep.join(map(str, (root / "src", root))))
        env.insert("PYTHONIOENCODING", "utf-8")
        self.worker.setProcessEnvironment(env)
        self.worker.setWorkingDirectory(str(root))
        self.draft = self.form()
        if not all(self.draft["batch"][k] for k in ("dataset", "object_name", "placement", "count")):
            self.window.feedback.setText("请填写数据集、物体、摆位编号和计划抓数。")
            return
        self.active = True
        self.stopping = self.complete = False
        self.error = ""
        self.preview.setPlainText("正在核验参数并生成计划，未连接设备…")
        self.plan.setText("取消本批")
        self.window.navigation.setEnabled(False)
        self.window.confirmed.setChecked(False)
        args = ["-u", str(root / script), "--01-a", "--workbench", json.dumps(self.draft)]
        if not self.window.demo:
            args.append("--b601")
        self.worker.start(sys.executable, args)

    def selection(self):
        self.start.setEnabled(
            self.active
            and not self.running
            and not self.stopping
            and all(c.isEnabled() and c.isChecked() for c in self.checks)
        )

    def trigger(self):
        if not self.start.isEnabled():
            return
        reason = self.reason()
        if reason or self.form() != self.draft:
            self.window.feedback.setText(reason or "参数已变更，请取消本批后重新生成列表。")
            return
        self.running = True
        self.window.pages.setEnabled(False)
        self.start.setEnabled(False)
        self.window.charts.points.clear()
        self.window.feedback.setText("01-A 正在核验，停止请按 Esc")
        if self.worker.write(b"G") != 1:
            self.stop()

    def read(self):
        while self.worker.canReadLine():
            line = bytes(self.worker.readLine()).decode("utf-8", errors="replace")
            if not line.startswith("01A "):
                continue
            try:
                kind, value = json.loads(line[4:])
            except ValueError:
                self.error = "采集进程返回的数据无法解析。"
                self.stop()
                continue
            if kind == "error":
                self.error = value
            elif self.stopping:
                continue
            elif kind == "plan":
                self.preview.setPlainText(value)
            elif kind == "ready":
                self.idle()
                for check in self.checks:
                    check.setChecked(False)
                    check.setEnabled(True)
                n = self.draft["batch"]["count"]
                action = f"连续 {n} 抓" if self.draft["continuous"] else f"第 {value}/{n} 抓"
                self.start.setText(("假设备 · 开始" if self.window.demo else "B601 · 开始") + action)
                self.selection()
                self.window.feedback.setText(
                    "请核对目标列表与开位。首抓空载定位，核实到位和空载后再接近。"
                    if value == 1
                    else f"第 {value - 1} 抓已保存，回位与卸载已核验。请确认下一抓。"
                )
            elif kind == "row":
                self.telemetry = value
                self.window.charts.append(value)
            elif kind in ("phase", "done"):
                self.telemetry = {}
                self.complete = kind == "done"
                self.window.feedback.setText(value)

    def stop(self, closing=False):
        self.closing |= closing
        if self.stopping:
            return
        self.stopping = True
        self.start.setEnabled(False)
        sent = self.worker.write(b"S") == 1
        self.worker.closeWriteChannel()
        self.window.feedback.setText(
            "已请求停止本批，等待退出。请保持承托并核实现场。"
            if sent
            else "停止通信异常，请立即核实现场急停和夹持状态。"
        )

    def failed(self, error):
        if error == QtCore.QProcess.ProcessError.FailedToStart:
            self.error = self.worker.errorString()
            self.finished(-1)

    def idle(self):
        self.running = False
        self.telemetry = {}
        self.window.pages.setEnabled(True)
        self.window.state_badge.setText("未连接")
        self.window._refresh_tuning_force_values(self.window.controller.snapshot())

    def finished(self, code):
        self.read()
        was_running = self.running
        self.active = False
        self.idle()
        self.window.navigation.setEnabled(True)
        self.plan.setText("生成并保存目标力列表")
        self.start.setEnabled(False)
        self.start.setText("开始采集")
        for check in self.checks:
            check.setChecked(False)
            check.setEnabled(False)
        if code or not self.complete:
            if was_running:
                message = (
                    "假设备采集中止。" if self.window.demo else "本批中止，无法确认已失能或卸载，请核实现场。"
                )
                if not self.window.demo:
                    self.window.state_badge.setText("01-A 待现场复核")
            else:
                message = "本批已取消。" if self.stopping else "计划生成失败。"
            if not was_running and self.stopping:
                self.error = ""
            self.window.feedback.setText(message + self.error)
            if was_running:
                self.preview.appendPlainText(message + self.error)
            else:
                self.preview.setPlainText(message + self.error)
        if self.closing:
            QtCore.QTimer.singleShot(0, self.window.close)
