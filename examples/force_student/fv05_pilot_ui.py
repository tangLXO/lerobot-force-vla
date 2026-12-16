"""Supervised first-batch panel. Opening the panel has no connection or motion side effects."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from lerobot.utils.import_utils import _pyside6_available, require_package

if _pyside6_available:
    from PySide6 import QtCore, QtGui, QtWidgets as W

require_package("PySide6", "force-teacher-ui")

from lerobot.force_rl.fv05_pilot import PILOT, pilot_plan  # noqa: E402

FIELDS = {
    "actor_lr": ("策略学习率", "1e-5"),
    "q_lr": ("Q 学习率", "1e-4"),
    "batch": ("批量大小", "64"),
    "q_ratio": ("每条转移 Q 更新数", "0.25"),
    "actor_interval": ("策略更新间隔", "4"),
    "r_steps": ("RWR 更新步数", "64"),
    "A_steady": ("SAC 稳态约束", "0.1"),
    "R_steady": ("RWR 稳态约束", "10"),
    "seed": ("随机种子", "42"),
    "match_n": ("配对力差 (N)", "0.25"),
    "match_deg": ("配对角差 (°)", "0.5"),
    "match_ms": ("配对时差 (ms)", "40"),
}
ACK = {
    "ready": "原 B 瓶完好封闭、独立承托，宽面对夹，机械臂静止。夹爪已卸载，设备就绪。",
    "supervised": "我会全程在场，双手远离夹点，急停可用。允许固定摆位连续执行上表 8 抓。",
    "return": "逐抓正常结束后，允许独立受监控回开至 −252°，核实双指空载后继续。",
    "training": "允许按表施加一次探针并抓间训练。8 抓始终使用 S0，候选只保存，不切换上机。",
}


def parse_settings(values):
    result = {}
    for k, (label, _) in FIELDS.items():
        try:
            v = (int if k in ("batch", "actor_interval", "seed", "r_steps") else float)(values[k])
            if (
                not math.isfinite(v)
                or v < 0
                or (k in ("actor_lr", "q_lr", "q_ratio", "r_steps", "actor_interval") and not v)
                or (k == "batch" and v < 4)
                or (k == "seed" and v >= 2**32)
            ):
                raise ValueError
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"请检查{label}的数值") from exc
        result[k] = v
    if values["half_width"] not in (0.1, 0.2, 0.4) or values["scope"] not in ("A", "B", "C"):
        raise ValueError("请重新选择幅度和策略更新范围")
    return {**result, "half_width": values["half_width"], "scope": values["scope"]}


class Panel(W.QWidget):
    """Keep the GUI responsive, and never terminate a physical worker forcibly."""

    parent_command = QtCore.Signal(str)

    def __init__(self, desktop):
        super().__init__()
        self.desktop = desktop
        self.worker = QtCore.QProcess(self)
        self.worker.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.worker.readyReadStandardOutput.connect(self.read)
        self.worker.finished.connect(self.done)
        self.worker.errorOccurred.connect(self.problem)
        self.parent_command.connect(self.parent_requested)
        self.site = None
        self.started = self.stopped = self.closing = False
        self.token = None
        self.pending = b""
        self.setWindowTitle("Force-VLA · FV05 现场采集与自动训练")
        self.resize(1030, 865)
        self.setStyleSheet(
            """
          QWidget {font: 10pt 'Microsoft YaHei UI'; color:#1d3445; background:#f4f7fa}
          QGroupBox {font-weight:600; background:white; border:1px solid #dce3e9; border-radius:9px;
                     margin-top:10px; padding:14px 9px 7px}
          QGroupBox::title {subcontrol-origin:margin;left:10px; padding:0 6px}
          QLabel,QCheckBox {background:transparent}
          QLineEdit,QComboBox,QPlainTextEdit {background:white;border:1px solid #cdd8e0;border-radius:4px;padding:4px}
          QPushButton {padding:9px 14px;background:white;border:1px solid #b9cbd4;border-radius:6px;font-weight:600}
          QPushButton#start:enabled {background:#067766;color:white}
          QPushButton#stop:enabled {background:#bd343e;color:white}
          QPushButton:disabled,QLineEdit:disabled,QComboBox:disabled {color:#8b9aa5;background:#e7edf1}
          QCheckBox:disabled {color:#728190}
          QCheckBox::indicator {width:16px;height:16px;border:1px solid #718196;background:white;border-radius:3px}
          QCheckBox::indicator:checked {background:#067766;image:url("__CHECKMARK__")}
          QCheckBox::indicator:disabled {background:#e5ebf1;border-color:#bac6d0}
        """.replace(
                "__CHECKMARK__",
                (Path(__file__).resolve().parents[1] / "force_teacher/desktop/checkmark.svg").as_posix(),
            )
        )
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(16, 12, 16, 14)
        top = W.QHBoxLayout()
        top.addWidget(W.QLabel("<b style='font-size:19px'>FV05 现场训练</b>　原 B 瓶 · 静臂 · 单夹爪"))
        top.addStretch()
        self.stop_button = W.QPushButton("停止本批   Esc", objectName="stop")
        self.stop_button.clicked.connect(self.stop)
        top.addWidget(self.stop_button)
        outer.addLayout(top)
        self.esc = QtGui.QShortcut(QtGui.QKeySequence("Esc"), self)
        self.esc.activated.connect(self.stop)
        self.status = W.QLabel()
        self.status.setWordWrap(True)
        self.status.setStyleSheet("background:#e0eef5;border-radius:6px;padding:8px;font-weight:600")
        outer.addWidget(self.status)
        warn = W.QLabel(
            "异常或停止后不自动松开、不重试。若仍夹持或状态不明，请按现场规程处理。软件停止不能代替急停。"
        )
        warn.setStyleSheet("color:#9b391c")
        warn.setWordWrap(True)
        outer.addWidget(warn)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        body = W.QWidget()
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        layout = W.QVBoxLayout(body)
        layout.setContentsMargins(1, 0, 6, 0)
        self.params = W.QGroupBox("1   本批参数　·　每段 5 / 5 / 8 秒，首触建力时最多 1 次探针")
        layout.addWidget(self.params)
        grid = W.QGridLayout(self.params)
        self.scope = W.QComboBox()
        for key, caption in (
            ("B", "B　双向支持的探针和恢复段"),
            ("A", "A　仅探针"),
            ("C", "C　所有双向支持阶段"),
        ):
            self.scope.addItem(caption, key)
        self.width = W.QComboBox()
        for v in (0.4, 0.2, 0.1):
            self.width.addItem(f"峰值 {v:g}° / 拍　5 拍合计 {3 * v:g}°", v)
        grid.addWidget(W.QLabel("实物探针"), 0, 0)
        grid.addWidget(self.width, 0, 1, 1, 2)
        grid.addWidget(W.QLabel("SAC 更新范围"), 0, 3)
        grid.addWidget(self.scope, 0, 4, 1, 2)
        self.edits = {}
        for i, (k, (label, default)) in enumerate(FIELDS.items()):
            edit = W.QLineEdit(default)
            self.edits[k] = edit
            r, c = divmod(i, 3)
            grid.addWidget(W.QLabel(label), r + 1, c * 2)
            grid.addWidget(edit, r + 1, c * 2 + 1)
        self.schedule = W.QLabel()
        self.schedule.setWordWrap(True)
        self.schedule.setStyleSheet("color:#056e61;padding:5px")
        grid.addWidget(self.schedule, 5, 0, 1, 6)
        self.width.currentIndexChanged.connect(self.render)
        self.render()
        self.proof = W.QGroupBox("2   无设备准备通过后，由现场操作者确认本批")
        layout.addWidget(self.proof)
        form = W.QVBoxLayout(self.proof)
        fields = W.QHBoxLayout()
        self.person = W.QLineEdit()
        self.history = W.QLineEdit()
        self.person.setPlaceholderText("操作者姓名或编号")
        self.history.setPlaceholderText("填写当前摆位和此前加载情况")
        fields.addWidget(self.person, 1)
        fields.addWidget(self.history, 3)
        form.addLayout(fields)
        self.boxes = {}
        for k, label in ACK.items():
            box = W.QCheckBox(label)
            self.boxes[k] = box
            form.addWidget(box)
            box.toggled.connect(self.enable)
        self.history.textChanged.connect(self.enable)
        self.person.textChanged.connect(self.enable)
        self.log = W.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1000)
        self.log.setMinimumHeight(115)
        layout.addWidget(self.log, 1)
        actions = W.QHBoxLayout()
        self.files = W.QPushButton("查看本批文件")
        self.files.clicked.connect(self.open_folder)
        actions.addWidget(self.files)
        actions.addStretch()
        self.prepare_button = W.QPushButton("无设备准备")
        self.prepare_button.clicked.connect(self.prepare)
        actions.addWidget(self.prepare_button)
        self.launch = W.QPushButton("现场启动 8 抓并训练", objectName="start")
        self.launch.clicked.connect(self.start)
        actions.addWidget(self.launch)
        outer.addLayout(actions)
        self.ready_state("未连接设备。先核对参数，点击「无设备准备」。")
        screen = self.screen().availableGeometry()
        self.resize(min(1030, screen.width() - 30), min(865, screen.height() - 60))

    def render(self):
        rows = pilot_plan()
        lines = []
        for group in (rows[:4], rows[4:]):
            order = "　".join(f"{s.number}. {'SAC' if s.method == 'A' else 'RWR'} {s.sign}" for s in group)
            target = "2 → 3 → 2" if group[0].condition == "X" else "3 → 2 → 3"
            lines.append(f"{target} N　　{order}")
        self.schedule.setText(
            "\n".join(lines) + "\n+ 闭向，− 开向。每路累计 4 抓完成回开后更新，最多各一次。"
        )

    def ready_state(self, msg):
        self.status.setText(msg)
        self.token = None
        self.params.setEnabled(True)
        self.proof.setEnabled(False)
        self.prepare_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.launch.setEnabled(False)
        self.files.setEnabled(bool(self.site and self.site.is_dir()))
        for box in self.boxes.values():
            box.setChecked(False)
        self.person.clear()
        self.history.clear()

    def prepare(self):
        if self.worker.state() != QtCore.QProcess.ProcessState.NotRunning:
            return
        try:
            settings = parse_settings(
                {
                    **{k: w.text() for k, w in self.edits.items()},
                    "scope": self.scope.currentData(),
                    "half_width": self.width.currentData(),
                }
            )
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.site = (
            self.desktop / "outputs/fv05_v3/field" / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
        )
        self.pending = b""
        self.started = self.stopped = False
        self.token = None
        self.log.setPlainText(str(self.site))
        self.status.setText("仅检查本地文件与模拟回开，尚未连接设备…")
        self.params.setEnabled(False)
        self.proof.setEnabled(False)
        self.prepare_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.files.setEnabled(False)
        self.worker.start(
            sys.executable,
            [
                "-u",
                str(Path(__file__).with_name("fv05_pilot_run.py")),
                "--desktop",
                str(self.desktop),
                "--site",
                str(self.site),
                "--settings",
                json.dumps(settings),
            ],
        )

    def read(self):
        self.pending += bytes(self.worker.readAllStandardOutput())
        while b"\n" in self.pending:
            line, self.pending = self.pending.split(b"\n", 1)
            text = line.decode("utf8", errors="replace").strip()
            if text.startswith("READY ") and not self.stopped and not self.started:
                _, challenge, checksum = text.split()
                self.token = (challenge, checksum)
                self.files.setEnabled(True)
                self.proof.setEnabled(True)
                self.status.setText(f"准备通过，批次 {checksum[:10]}。尚未连接，请逐项确认并手动启动。")
                self.enable()
            elif text.startswith("fixture return ") and "'valid': True" in text:
                self.log.appendPlainText("模拟回开通过，未操作设备。")
            elif text:
                self.log.appendPlainText(text)
                if (
                    self.started
                    and not self.stopped
                    and text.startswith(("第 ", "已完成 ", "正在", "A 路", "R 路"))
                ):
                    self.status.setText(text)

    def enable(self):
        ok = (
            self.token
            and not self.stopped
            and not self.started
            and self.person.text().strip()
            and self.history.text().strip()
            and all(w.isChecked() for w in self.boxes.values())
        )
        self.launch.setEnabled(bool(ok))

    def start(self):
        self.enable()
        if not self.launch.isEnabled():
            return
        challenge, checksum = self.token
        self.token = None
        self.started = True
        self.proof.setEnabled(False)
        self.launch.setEnabled(False)
        self.status.setText("现场启动请求已发送。请全程看护，保持承托，远离夹点。")
        decision = {
            "action": "start",
            "challenge": challenge,
            "study": PILOT,
            "lock": checksum,
            "when": time.perf_counter_ns(),
            "operator": self.person.text().strip(),
            "history": self.history.text().strip(),
            **{k: w.isChecked() for k, w in self.boxes.items()},
        }
        payload = (json.dumps(decision) + "\n").encode()
        if self.worker.write(payload) != len(payload):
            self.stop()

    def stop(self):
        if self.worker.state() == QtCore.QProcess.ProcessState.NotRunning:
            return
        self.stopped = True
        self.token = None
        self.proof.setEnabled(False)
        self.launch.setEnabled(False)
        self.status.setText("已请求停止，正在等待退出。夹爪状态未确认，请现场核实。")
        try:
            if self.site.is_dir():
                (self.site / "STOP").touch(exist_ok=True)
        except OSError as exc:
            self.log.appendPlainText(str(exc))
        self.worker.write(b"STOP\n")
        self.worker.closeWriteChannel()

    def open_folder(self):
        if self.site:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.site)))

    def problem(self, error):
        if error == QtCore.QProcess.ProcessError.FailedToStart:
            self.ready_state(self.worker.errorString())

    def done(self, code, status):
        self.read()
        if self.started:
            if (
                code == 0
                and status == QtCore.QProcess.ExitStatus.NormalExit
                and (self.site / "summary.json").is_file()
            ):
                result = json.loads((self.site / "summary.json").read_bytes())
                trained = [
                    ("SAC" if r == "A" else "RWR")
                    for r, d in result["runs"].items()
                    if d["report"]["candidate"]
                ]
                msg = "8 抓已回开。已保存候选 " + ("、".join(trained) or "无，见训练记录") + "。未部署。"
            else:
                msg = "本批已中断，程序已退出。设备状态及卸载未确认，请现场核实。"
        else:
            msg = "准备已取消，未连接设备。" if self.stopped else "准备未通过，未连接设备。请查看日志。"
        self.ready_state(msg)
        if self.closing:
            QtCore.QTimer.singleShot(0, self.close)

    def parent_requested(self, command):
        if command == "CLOSE":
            self.close()
        else:
            self.stop()

    def closeEvent(self, event):  # noqa: N802
        if self.worker.state() != QtCore.QProcess.ProcessState.NotRunning:
            self.closing = True
            self.stop()
            event.ignore()
        else:
            event.accept()


def watch_parent(panel):
    """The capture UI owns this pipe. Losing that UI also stops the entire batch."""
    pending = b""
    try:
        while data := os.read(0, 256):
            pending += data
            while b"\n" in pending:
                command, pending = pending.split(b"\n", 1)
                panel.parent_command.emit(command.decode().strip())
    finally:
        panel.parent_command.emit("CLOSE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desktop", type=Path, required=True)
    args = parser.parse_args()
    app = W.QApplication(sys.argv[:1])
    panel = Panel(args.desktop.resolve())
    panel.show()
    threading.Thread(target=watch_parent, args=(panel,), daemon=True).start()
    sys.exit(app.exec())
