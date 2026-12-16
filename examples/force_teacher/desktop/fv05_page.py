"""FV05 v3a launch panel. Only the offline process can be cancelled forcibly."""

from __future__ import annotations

import math
import os
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from b601_session import PROJECT

from lerobot.utils.import_utils import _pyside6_available

from .student_pages import OfflineJob, button, path_field, text_view
from .widgets import CollapsibleBox, card, scroll_page

if _pyside6_available:
    from PySide6 import QtCore, QtGui, QtWidgets

TRAIN = Path("examples/force_student/fv05_train_v3.py")
FIELD = Path("examples/force_student/fv05_pilot_ui.py")
FIELDS = {
    "actor-lr": ("策略学习率", "1e-5"),
    "q-lr": ("Q 学习率", "1e-4"),
    "batch": ("批量大小", "64"),
    "q-ratio": ("每条转移 Q 更新数", "0.25"),
    "actor-interval": ("策略更新间隔", "4"),
    "seed": ("随机种子", "42"),
    "sac-steady": ("SAC 稳态约束", "0.1"),
    "rwr-steady": ("RWR 稳态约束", "10"),
    "r-steps": ("RWR 更新步数", "64"),
}
ADVANCED = {
    "noise-scale": ("训练扰动尺度", "0.4"),
    "q-scale": ("Q 动作尺度", "0.4"),
    "retention-scale": ("保留损失尺度", "0.4"),
    "match-n": ("配对力差 (N)", "0.25"),
    "match-deg": ("配对角差 (°)", "0.5"),
    "match-ms": ("配对时差 (ms)", "40"),
}
CHOICES = {
    "routes": ("训练方法", (("SAC 和 RWR", "both"), ("仅 SAC", "sac"), ("仅 RWR", "rwr"))),
    "device": ("计算设备", (("CPU", "cpu"), ("CUDA", "cuda"))),
    "scope": (
        "策略更新范围",
        (("B · 探针与有支持的恢复段", "B"), ("A · 仅探针", "A"), ("C · 所有有支持的阶段", "C")),
    ),
    "split": ("训练数据", (("共享 6 抓，每路留出 4 抓", "shared"), ("共享 6 抓加本路 4 抓", "all"))),
}


def _prepare(process, script):
    root = (
        PROJECT
        if (PROJECT / script).is_file()
        else Path.home() / ".codex/worktrees/fv05-v3/lerobot-force-vla"
    )
    if not (root / script).is_file():
        raise FileNotFoundError(f"找不到 FV05 程序，请检查 {root / script}")
    env = QtCore.QProcessEnvironment.systemEnvironment()
    env.insert("PYTHONPATH", os.pathsep.join(map(str, (root / "src", root))))
    env.insert("PYTHONIOENCODING", "utf-8")
    process.setProcessEnvironment(env)
    process.setWorkingDirectory(str(root))
    return str(root / script)


class FV05Page:
    """Keep offline training independent of the attended field window and desktop controller."""

    def __init__(self, window):
        self.window = window
        self.page, _, layout = scroll_page()
        layout.setSpacing(9)
        self.settings = None if window.demo else QtCore.QSettings("LeRobotLocal", "FV05Training")
        self.output = None
        self.pending = set()
        self.field_active = self._closing = False
        self.field = QtCore.QProcess(self.page)
        self.field.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.field.readyReadStandardOutput.connect(self._field_log)
        self.field.finished.connect(self._field_done)
        self.field.errorOccurred.connect(self._field_error)

        header = QtWidgets.QHBoxLayout()
        header.addWidget(QtWidgets.QLabel("FV05 自动训练", objectName="pageTitle"))
        header.addStretch()
        self.field_hint = QtWidgets.QLabel(objectName="caption")
        header.addWidget(self.field_hint)
        self.launch = button("打开现场训练窗口", self._launch)
        header.addWidget(self.launch)
        layout.addLayout(header)

        self.controls = card("离线训练  ·  FV05 v3a")
        form = QtWidgets.QVBoxLayout(self.controls)
        form.addWidget(
            QtWidgets.QLabel(
                "用 B23 历史记录从 S0 开始训练。冻结复测 F24 始终留出。每次保存到新目录，不接入设备或自动部署。",
                objectName="caption",
                wordWrap=True,
            )
        )
        self.choices, self.edits = {}, {}
        grid = QtWidgets.QGridLayout()
        for i, (key, (label, options)) in enumerate(CHOICES.items()):
            box = QtWidgets.QComboBox()
            box.setAccessibleName(label)
            for text, value in options:
                box.addItem(text, value)
            grid.addWidget(QtWidgets.QLabel(label), i // 2, 2 * (i % 2))
            grid.addWidget(box, i // 2, 2 * (i % 2) + 1)
            self.choices[key] = box
        form.addLayout(grid)
        form.addLayout(self._numbers(FIELDS))
        options = QtWidgets.QHBoxLayout()
        self.ablate = QtWidgets.QCheckBox("附加消融对照（增加训练时间）")
        options.addWidget(self.ablate)
        options.addStretch()
        options.addWidget(button("恢复默认参数", lambda: self._restore(None)))
        form.addLayout(options)
        self.advanced = CollapsibleBox("高级参数 · 训练尺度与配对容差")
        extra = QtWidgets.QVBoxLayout(self.advanced.content)
        extra.setContentsMargins(0, 0, 0, 0)
        extra.addLayout(self._numbers(ADVANCED))
        form.addWidget(self.advanced)
        self.directory = QtWidgets.QLineEdit()
        self.directory.setAccessibleName("输出父目录")
        row = QtWidgets.QFormLayout()
        row.addRow("输出父目录", path_field(self.directory, directory=True))
        form.addLayout(row)
        layout.addWidget(self.controls)

        actions = QtWidgets.QHBoxLayout()
        self.run = button("开始离线训练", lambda: self._start(False))
        self.run.setObjectName("primary")
        self.check = button("仅检查数据", lambda: self._start(True))
        self.cancel = button("停止离线任务", lambda: self.job.cancel())
        self.open_folder = button("打开结果目录", lambda: self._open(False))
        self.summary = button("查看摘要", lambda: self._open(True))
        for widget in (self.run, self.check, self.cancel):
            actions.addWidget(widget)
        actions.addStretch()
        actions.addWidget(self.summary)
        actions.addWidget(self.open_folder)
        layout.addLayout(actions)
        self.status = QtWidgets.QLabel(objectName="caption", wordWrap=True)
        layout.addWidget(self.status)
        self.log = text_view(300)
        self.log.setMinimumHeight(100)
        self.log.document().setMaximumBlockCount(1000)
        layout.addWidget(self.log, 1)
        self.job = OfflineJob(self.log)
        self.job.finished.connect(self._finished)
        self._restore(self.settings)
        self._buttons()

    @property
    def offline_jobs(self):
        w = self.window
        return (self.job, w.student_training.job, w.student_deployment.job, *w.rl_teacher.jobs)

    def _numbers(self, fields):
        grid = QtWidgets.QGridLayout()
        for i, (key, (label, default)) in enumerate(fields.items()):
            edit = QtWidgets.QLineEdit(default)
            edit.setAccessibleName(label)
            grid.addWidget(QtWidgets.QLabel(label), i // 3, 2 * (i % 3))
            grid.addWidget(edit, i // 3, 2 * (i % 3) + 1)
            self.edits[key] = edit
        return grid

    def _restore(self, settings):
        def read(key, default):
            return str(settings.value(key, default)) if settings is not None else default

        for key, box in self.choices.items():
            box.setCurrentIndex(max(0, box.findData(read(key, box.itemData(0)))))
        for key, (_, default) in (FIELDS | ADVANCED).items():
            self.edits[key].setText(read(key, default))
        self.ablate.setChecked(read("ablate", "0") == "1")
        self.directory.setText(read("directory", str(PROJECT / "outputs/fv05_v3/runs")))
        last = read("last", "")
        if last and Path(last).is_dir():
            self.output = Path(last)
            self.status.setText(f"最近一次输出  {last}")
        elif self.output is None:
            self.status.setText("点击开始后自动保存参数。现场训练需在独立窗口另行启动。")

    def _options(self):
        args = {key: box.currentData() for key, box in self.choices.items()}
        for key, edit in self.edits.items():
            raw = edit.text().strip()
            kind = int if key in ("batch", "actor-interval", "r-steps", "seed") else float
            allow_zero = key in ("seed", "sac-steady", "rwr-steady") or key.startswith("match-")
            try:
                value = kind(raw)
                if not math.isfinite(value) or value < 0 or not allow_zero and value == 0:
                    raise ValueError
            except (ValueError, OverflowError) as exc:
                if key in ADVANCED:
                    self.advanced.toggle.setChecked(True)
                edit.setFocus()
                label = ("非负" if allow_zero else "正") + ("整数" if kind is int else "数")
                raise ValueError(f"{edit.accessibleName()}须为{label}") from exc
            if key == "batch" and value < 4:
                raise ValueError("批量大小至少为 4")
            if key == "seed" and value >= 2**32:
                raise ValueError("随机种子须小于 4294967296")
            args[key] = raw
        return args

    def _start(self, check):
        if self.job.busy or self.field_active or self.window._closing:
            return
        try:
            values = self._options()
            if not self.directory.text().strip():
                raise ValueError("请选择输出父目录")
            base = Path(self.directory.text().strip()).expanduser()
            base = (PROJECT / base).resolve()
            if base.exists() and not base.is_dir():
                raise ValueError("输出父目录不能是文件")
            entry = _prepare(self.job.process, TRAIN)
            name = "check" if check else "train"
            self.output = base / f"{name}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
            args = [entry, "--out", str(self.output)]
            for key, value in values.items():
                args.extend((f"--{key}", value))
            if check:
                args.append("--check-only")
            elif self.ablate.isChecked():
                args.append("--ablate")
            if self.settings is not None:
                for key, value in values.items():
                    self.settings.setValue(key, value)
                self.settings.setValue("ablate", str(int(self.ablate.isChecked())))
                self.settings.setValue("directory", str(base))
                self.settings.setValue("last", str(self.output))
            self.check_only = check
            self.status.setText(("正在检查" if check else "正在训练") + f"  {self.output}")
            self.job.start(sys.executable, [args])
            self._buttons()
        except (RuntimeError, OSError, ValueError) as exc:
            self.status.setText(str(exc))

    def _buttons(self):
        self.controls.setEnabled(not self.job.busy)
        self.run.setEnabled(not self.job.busy)
        self.check.setEnabled(not self.job.busy)
        self.cancel.setEnabled(self.job.busy)
        self.summary.setEnabled(bool(self.output and (self.output / "summary.json").is_file()))
        self.open_folder.setEnabled(bool(self.output and self.output.is_dir()))

    def _finished(self, ok):
        if ok:
            state = "检查完成" if self.check_only else "训练完成"
            if not self.check_only and not (self.output / "summary.json").is_file():
                state = "进程退出，未找到训练摘要，请检查日志"
        else:
            state = "离线任务已取消" if self.job.cancelled else "离线任务失败，请检查日志"
        self.status.setText(f"{state}  {self.output}")
        self._buttons()

    def _open(self, summary):
        path = self.output / "summary.json" if summary else self.output
        if not path.exists() or not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path))):
            self.status.setText(f"无法打开  {path}")

    def _reason(self, snapshot):
        if self.field_active:
            return "现场窗口已打开"
        if self.window.demo:
            return "演示模式不接入设备"
        if snapshot.state != "disconnected" or not snapshot.exit_confirmed:
            return "请先停止、断开设备并确认退出"
        if self.window._closing or self.pending or any(job.busy for job in self.offline_jobs):
            return "请等待当前任务结束"
        if snapshot.capabilities.get("verify_dataset", True) or snapshot.capabilities.get("connect", True):
            return "请等待设备和预览资源退出"
        return ""

    def refresh(self, snapshot):
        self.pending.difference_update(r.get("request_id") for r in snapshot.operation_results or ())
        reason = self._reason(snapshot)
        if self.launch.isEnabled() == bool(reason):
            self.launch.setEnabled(not reason)
        hint = reason or "仅打开参数页"
        if self.field_hint.text() != hint:
            self.field_hint.setText(hint)

    def _launch(self):
        snapshot = self.window.controller.snapshot()
        self.refresh(snapshot)
        if self._reason(snapshot):
            return
        try:
            script = _prepare(self.field, FIELD)
        except OSError as exc:
            self.status.setText(str(exc))
            return
        self.field_active = True
        self.window.pages.setEnabled(False)
        self.window.navigation.setEnabled(False)
        self.window.confirmed.setChecked(False)
        self.window.feedback.setText("现场窗口已打开。主工作台暂停操作，停止按钮和 Esc 仍可用。")
        self.field.start(sys.executable, ["-u", script, "--desktop", str(PROJECT)])

    def request_stop(self, *, closing=False):
        command = b"CLOSE\n" if closing else b"STOP\n"
        if self.field.write(command) == len(command):
            self._closing |= closing
            self.window.feedback.setText(
                "已请求停止并关闭，等待现场窗口退出。" if closing else "已请求停止，请在现场窗口核实状态。"
            )
        else:
            self.window.feedback.setText("停止请求发送失败，请在现场窗口核实状态。")

    def _field_log(self):
        chunk = bytes(self.field.readAllStandardOutput())
        if chunk:
            self.log.appendPlainText(chunk.decode("utf-8", errors="replace").rstrip())

    def _field_error(self, error):
        if error == QtCore.QProcess.ProcessError.FailedToStart:
            self.log.appendPlainText(self.field.errorString())
            self._restore_parent("现场窗口启动失败，请检查日志。")

    def _field_done(self, code, status):
        self._field_log()
        normal = code == 0 and status == QtCore.QProcess.ExitStatus.NormalExit
        self._restore_parent(
            "现场窗口已退出，请查看现场记录。" if normal else "现场窗口异常退出，设备状态未确认，请现场核实。"
        )

    def _restore_parent(self, message):
        self.field_active = False
        self.window.pages.setEnabled(True)
        self.window.navigation.setEnabled(True)
        self.status.setText(message)
        self.window.feedback.setText(message)
        if self._closing:
            QtCore.QTimer.singleShot(0, self.window.close)
