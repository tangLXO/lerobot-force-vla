"""Qt pages for the existing offline trainers and the shared seven-axis owner."""

import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from b601_session import PROJECT

from lerobot.utils.import_utils import _pyside6_available

from .widgets import CollapsibleBox, card, scroll_page

if _pyside6_available:
    import pyqtgraph as pg
    from PySide6 import QtCore, QtGui, QtWidgets

OUTPUTS = PROJECT / "outputs/force_student"
DEFAULT_ROOTS = (
    PROJECT / "outputs/teacher_bottle_grasp_3n_home_20261103",
    PROJECT / "outputs/teacher_bottle_grasp_5n_home_20261103",
)
MODES = {"teacher": "Teacher 对照", "shadow": "Shadow", "student": "学生保力"}
SOURCES = {"teacher": "Teacher", "student": "学生", "teleop": "遥操", "transition": "接触对齐"}
MODE_HELP = {
    "teacher": "接触对齐后，Teacher 控制夹爪保力。",
    "shadow": "接触对齐后，Teacher 控制夹爪保力，学生只记录建议。",
    "student": "接触对齐后，学生控制夹爪保力，六轴继续跟随。",
}


def read_json(path):
    """Read a UTF-8 report emitted by a student CLI."""
    return json.loads(path.read_text(encoding="utf-8"))


def run_folder(prefix):
    """Provide a fresh editable output path."""
    return OUTPUTS / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"


def button(text, callback):
    """Connect an ordinary Qt push button."""
    widget = QtWidgets.QPushButton(text)
    widget.clicked.connect(callback)
    return widget


def path_field(edit, *, directory=False, pattern="所有文件 (*)"):
    """Pair an editable path with the corresponding native picker."""
    row = QtWidgets.QHBoxLayout()
    row.addWidget(edit, 1)

    def choose():
        if directory:
            value = QtWidgets.QFileDialog.getExistingDirectory(edit, "选择目录", edit.text())
        else:
            value, _ = QtWidgets.QFileDialog.getOpenFileName(edit, "选择文件", edit.text(), pattern)
        if value:
            edit.setText(value)

    row.addWidget(button("浏览…", choose))
    return row


def text_view(height):
    """Create a compact read-only log or metadata panel."""
    panel = QtWidgets.QPlainTextEdit()
    panel.setReadOnly(True)
    panel.setMaximumHeight(height)
    return panel


class OfflineJob(QtCore.QObject):
    """Run a list of existing CLIs outside Qt and stop the active child on cancel."""

    finished = QtCore.Signal(bool)

    def __init__(self, log):
        super().__init__(log)
        self.log = log
        self.process = QtCore.QProcess(self)
        self.process.setWorkingDirectory(str(PROJECT))
        self.process.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONPATH", str(PROJECT / "src"))
        env.insert("PYTHONIOENCODING", "utf-8")
        self.process.setProcessEnvironment(env)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._exited)
        self.process.errorOccurred.connect(self._error)
        self.steps = []
        self.busy = False
        self.cancelled = False
        self.output = bytearray()

    def start(self, python, steps):
        """Start the first CLI with explicit executable and argument vectors."""
        if self.busy:
            raise ValueError("请等待当前任务结束")
        self.steps = list(steps)
        self.python = python
        self.busy = True
        self.cancelled = False
        self.log.clear()
        self._next()

    def cancel(self):
        """Cancel queued stages and the currently running offline process."""
        if self.busy:
            self.steps.clear()
            self.cancelled = True
            self.process.kill()

    def _next(self):
        if not self.steps:
            self._done(True)
            return
        args = self.steps.pop(0)
        self.output.clear()
        self.log.appendPlainText("运行 " + " ".join(map(str, args[:2])))
        self.process.start(self.python, ["-u", *map(str, args)])

    def _read(self):
        chunk = bytes(self.process.readAllStandardOutput())
        self.output.extend(chunk)
        cursor = self.log.textCursor()
        cursor.movePosition(QtGui.QTextCursor.MoveOperation.End)
        cursor.insertText(chunk.decode("utf-8", errors="replace"))
        self.log.setTextCursor(cursor)

    def _exited(self, code, status):
        self._read()
        if self.cancelled:
            self.log.appendPlainText("已取消")
            self._done(False)
        elif code or status != QtCore.QProcess.ExitStatus.NormalExit:
            self.log.appendPlainText(f"任务退出码 {code}")
            self._done(False)
        else:
            self._next()

    def _error(self, error):
        if error == QtCore.QProcess.ProcessError.FailedToStart:
            self.log.appendPlainText(self.process.errorString())
            self._done(False)

    def _done(self, success):
        self.steps.clear()
        self.busy = False
        self.finished.emit(success)


class StudentArtifacts:
    """View reports, loss and complete episode plots from an output directory."""

    def __init__(self, layout, *, training=False):
        self.folder = QtWidgets.QLineEdit()
        form = QtWidgets.QFormLayout()
        form.addRow("结果目录", path_field(self.folder, directory=True))
        layout.addLayout(form)
        layout.addWidget(button("显示结果", self.show))
        self.summary = text_view(180)
        layout.addWidget(self.summary)
        self.loss = pg.PlotWidget() if training else None
        if self.loss is not None:
            self.loss.setMinimumHeight(185)
            self.loss.setLabel("bottom", "Epoch")
            self.loss.setLabel("left", "训练损失")
            self.loss.hide()
            layout.addWidget(self.loss)
        self.episodes = QtWidgets.QComboBox()
        self.episodes.currentIndexChanged.connect(self._show_plot)
        layout.addWidget(self.episodes)
        self.episode_summary = QtWidgets.QLabel()
        self.episode_summary.setWordWrap(True)
        layout.addWidget(self.episode_summary)
        self.image = QtWidgets.QLabel()
        layout.addWidget(self.image)

    def show(self, folder=None):
        """Read results already written by a completed offline job."""
        if not isinstance(folder, Path):
            folder = Path(self.folder.text())
        self.folder.setText(str(folder))
        self.image.clear()
        self.episodes.clear()
        self.episode_summary.clear()
        if self.loss is not None:
            self.loss.hide()
            self.loss.clear()
        try:
            causal_report = folder / "report.json"
            if causal_report.is_file():
                document = read_json(causal_report)
                if document.get("contract") == "causal_contact_observation_v1":
                    self.report = document
                    self.summary.setPlainText(
                        "因果历史部署日志回放\n"
                        f"完成：{document.get('complete', False)} · 一致：{document.get('matched', False)}\n"
                        f"复算预测：{document.get('reproduced_predictions', 0)}\n"
                        f"最大速率差：{document.get('max_abs_rate_difference_deg_s', '未完成')} °/s\n"
                        f"最大目标差：{document.get('max_abs_candidate_difference_deg', '未完成')} °\n"
                        + (f"错误：{document['error']}\n" if document.get("error") else "")
                        + "此结果验证记录与回放一致，不代表闭环性能验收。"
                    )
                    return
            report = read_json(folder / "metrics.json")
            self.report = report
            label = {"val": "独立验证", "trace": "部署日志回放"}.get(report["split"], "训练集诊断")
            text = [label]
            overall = report.get("overall", {})
            if overall:
                text.extend(self._scores(overall))
            for entry in report.get("sample_composition", {}).get("episodes", []):
                targets = ", ".join(map(str, entry.get("targets_N", [])))
                text.append(
                    f"{entry['split']}  ·  {entry['episode_uid'][:8]}  ·  {targets} N"
                    f"  ·  有效 {entry.get('supervised_rows', 0)} 帧"
                )
            for entry in report.get("sample_composition", {}).get("excluded_episodes", []):
                text.append(f"排除 {entry['episode_uid'][:8]}  ·  {entry['reason']}")
            for name in ("normalization.json", "train_config.json"):
                path = folder / name
                if path.is_file():
                    config = read_json(path)
                    if name == "train_config.json":
                        config = {key: value for key, value in config.items() if key != "split"}
                    text.append(f"{name}\n{json.dumps(config, ensure_ascii=False, indent=2)}")
            if self.loss is not None and (folder / "history.csv").is_file():
                with (folder / "history.csv").open(encoding="utf-8", newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.loss.plot(
                    [int(row["epoch"]) for row in rows], [float(row["train_loss"]) for row in rows]
                )
                self.loss.show()
            for path in sorted((folder / "predictions").glob("*.png")):
                self.episodes.addItem(path.stem, str(path))
            self.summary.setPlainText("\n".join(text))
        except (OSError, ValueError, KeyError) as exc:
            self.summary.setPlainText(f"无法读取结果 · {exc}")

    @staticmethod
    def _scores(scores):
        if not scores.get("samples"):
            return ["无有效监督样本"]
        labels = {
            "teacher_positive_rate": "标签收紧比例",
            "teacher_negative_rate": "标签放松比例",
            "teacher_near_zero_rate": "标签近零比例",
            "prediction_near_zero_rate": "学生输出近零比例",
            "direction_agreement": "学生与标签动作方向一致率",
            "prediction_under_force_close_rate": "学生欠力时收紧比例",
            "teacher_under_force_close_rate": "Teacher 欠力时收紧比例",
            "prediction_over_force_open_rate": "学生过力时放松比例",
            "teacher_over_force_open_rate": "Teacher 过力时放松比例",
        }
        lines = [f"有效样本 {scores['samples']}  ·  MAE {scores['mae_deg_s']:.3f} °/s"]
        lines.append(f"欠力样本 {scores['under_force_samples']}  ·  过力样本 {scores['over_force_samples']}")
        for key, name in labels.items():
            value = scores.get(key)
            lines.append(f"{name}  {value:.1%}" if value is not None else f"{name}  未覆盖")
        if scores.get("prediction_near_zero_rate", 0) >= 0.9:
            lines.append("多数预测接近零。先核对上方样本组成、标签分布和对应原序列。")
        for key, name in (
            ("stable_hold", "稳定保力"),
            ("low_force_recovery", "欠力恢复"),
            ("high_force_recovery", "过力恢复"),
            ("contact_change_recovery", "接触变化恢复"),
        ):
            segment = scores.get("segments", {}).get(key, {})
            if segment.get("samples"):
                lines.append(f"{name}  {segment['samples']} 样本  ·  MAE {segment['mae_deg_s']:.3f} °/s")
            else:
                lines.append(f"{name}  未覆盖")
        return lines

    def _show_plot(self, _index):
        path = self.episodes.currentData()
        if path:
            pixmap = QtGui.QPixmap(path)
            self.image.setPixmap(pixmap.scaledToWidth(800, QtCore.Qt.TransformationMode.SmoothTransformation))
            entry = self.report.get("episodes", {}).get(Path(path).stem, {})
            timing = []
            for key, name in (
                ("model_ms", "模型前向"),
                ("inference_ms", "完整推理"),
                ("recorded_control_ms", "原记录控制"),
            ):
                if entry.get(key):
                    timing.append(f"{name} P95 {entry[key]['p95']:.3f} ms")
            if entry.get("reproduced_predictions"):
                timing.append(f"复现 {entry['reproduced_predictions']} 个建议")
                timing.append(f"最大复现误差 {entry['max_reproduction_error_deg_s']:.3g} °/s")
            self.episode_summary.setText("  ·  ".join(timing))


class StudentTrainingPage:
    """Select Teacher episodes and run either or both existing trainers."""

    def __init__(self, window, deploy):
        self.page, _, layout = scroll_page()
        self.deploy = deploy
        layout.addWidget(QtWidgets.QLabel("学生训练", objectName="pageTitle"))
        layout.addWidget(QtWidgets.QLabel("按示范分配训练与验证。留空验证集时，曲线标为训练集诊断。"))
        self.episodes = QtWidgets.QTableWidget(0, 4)
        self.episodes.setHorizontalHeaderLabels(("分配", "数据目录", "示范", "结果"))
        self.episodes.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        self.episodes.setMinimumHeight(220)
        self.episodes.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.episodes)
        layout.addWidget(button("添加 Teacher 数据目录…", self._choose_root))
        self.entries = {}
        self.config = QtWidgets.QLineEdit()
        self.output = QtWidgets.QLineEdit(str(run_folder("train")))
        self.python = QtWidgets.QLineEdit(str(OUTPUTS / ".venv/Scripts/python.exe"))
        self.device = QtWidgets.QComboBox()
        self.device.addItems(("cuda", "cpu"))
        self.models = QtWidgets.QComboBox()
        for caption, models in (("MLP 和 GRU", ("mlp", "gru")), ("MLP", ("mlp",)), ("GRU", ("gru",))):
            self.models.addItem(caption, models)
        form = QtWidgets.QFormLayout()
        form.addRow("训练模型", self.models)
        form.addRow("训练设备", self.device)
        form.addRow("训练 Python", path_field(self.python, pattern="Python (python.exe python)"))
        form.addRow("训练配置（可选）", path_field(self.config, pattern="JSON (*.json)"))
        form.addRow("新输出目录", self.output)
        layout.addLayout(form)
        actions = QtWidgets.QHBoxLayout()
        self.start = button("开始训练", self._start)
        self.cancel = button("取消训练", lambda: self.job.cancel())
        self.cancel.setEnabled(False)
        actions.addWidget(self.start)
        actions.addWidget(self.cancel)
        layout.addLayout(actions)
        self.log = text_view(140)
        layout.addWidget(self.log)
        self.job = OfflineJob(self.log)
        self.job.finished.connect(self._done)
        self.results = QtWidgets.QComboBox()
        layout.addWidget(self.results)
        self.artifacts = StudentArtifacts(layout, training=True)
        self.results.currentIndexChanged.connect(self._show_selected)
        layout.addWidget(button("将此结果的 checkpoint 带入部署页", self._send_checkpoint))
        for root in DEFAULT_ROOTS:
            if root.is_dir():
                self._add_root(root, "train")
        reports = sorted(
            [*OUTPUTS.glob("*/mlp/metrics.json"), *OUTPUTS.glob("*/gru/metrics.json")], reverse=True
        )
        for report in reports:
            folder = report.parent
            self.results.addItem(f"{folder.name.upper()} · {folder.parent.name}", str(folder))
        window.pages.addWidget(self.page)

    def _add_root(self, root, split):
        for manifest in sorted((root / "meta/teacher_episodes").glob("*.json")):
            key = (root.resolve(), manifest.stem)
            if key in self.entries:
                continue
            try:
                metadata = read_json(manifest)
            except (OSError, ValueError) as exc:
                self.log.appendPlainText(f"{manifest.name} · {exc}")
                continue
            row = self.episodes.rowCount()
            self.episodes.insertRow(row)
            select = QtWidgets.QComboBox()
            for caption, value in (("训练", "train"), ("验证", "val"), ("不使用", "")):
                select.addItem(caption, value)
            select.setCurrentIndex(select.findData(split))
            self.episodes.setCellWidget(row, 0, select)
            for column, value in enumerate((root.name, manifest.stem, metadata.get("task_result", "")), 1):
                self.episodes.setItem(row, column, QtWidgets.QTableWidgetItem(str(value)))
            self.entries[key] = select

    def _choose_root(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self.page, "选择 Teacher 数据目录", str(OUTPUTS.parent)
        )
        if folder:
            root = Path(folder)
            if not (root / "meta/teacher_episodes").is_dir():
                self.log.appendPlainText(f"找不到 Teacher 示范 · {root}")
            else:
                self._add_root(root, "train")

    def _start(self):
        try:
            entries = [
                {"root": str(root), "episode_uid": uid, "split": select.currentData()}
                for (root, uid), select in self.entries.items()
                if select.currentData()
            ]
            if not any(entry["split"] == "train" for entry in entries):
                raise ValueError("请至少选择一条训练示范")
            folder = Path(self.output.text()).resolve()
            if any(folder.is_relative_to(Path(entry["root"])) for entry in entries):
                raise ValueError("输出目录须在示范数据之外")
            self.python_path = self.python.text().strip()
            if not Path(self.python_path).is_file():
                raise ValueError("请选择可用的训练环境 Python")
            folder.mkdir(parents=True)
            manifest = folder / "selection.json"
            manifest.write_text(
                json.dumps({"episodes": entries}, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self.run = folder
            self.selected = self.models.currentData()
            prepared = folder / "prepared"
            steps = [["-m", "lerobot.force_student.prepare", "--manifest", manifest, "--output", prepared]]
            for model in self.selected:
                args = [
                    "-m",
                    f"lerobot.force_student.train_{model}",
                    "--prepared",
                    prepared,
                    "--output",
                    folder / model,
                    "--device",
                    self.device.currentText(),
                ]
                if self.config.text().strip():
                    args += ["--config", Path(self.config.text()).resolve()]
                steps.append(args)
            self.start.setEnabled(False)
            self.cancel.setEnabled(True)
            self.job.start(self.python_path, steps)
        except (OSError, ValueError) as exc:
            self.log.appendPlainText(str(exc))

    def _done(self, _success):
        self.start.setEnabled(True)
        self.cancel.setEnabled(False)
        self.output.setText(str(run_folder("train")))
        for model in self.selected:
            folder = self.run / model
            if (folder / "metrics.json").is_file():
                self.results.addItem(f"{model.upper()} · {self.run.name}", str(folder))
                self.results.setCurrentIndex(self.results.count() - 1)

    def _show_selected(self, _index):
        if self.results.currentData():
            self.artifacts.show(Path(self.results.currentData()))

    def _send_checkpoint(self):
        try:
            folder = Path(self.artifacts.folder.text())
            report = read_json(folder / "metrics.json")
            checkpoint = folder / report["checkpoint"]
            if not checkpoint.is_file():
                raise ValueError(f"找不到 checkpoint · {checkpoint}")
            self.deploy(checkpoint, self.python.text().strip())
        except (OSError, ValueError, KeyError) as exc:
            self.log.appendPlainText(str(exc))


class StudentDeploymentPage:
    """Start the existing operator session and choose its force action source."""

    def __init__(self, window):
        self.window = window
        self.page, _, layout = scroll_page()
        layout.addWidget(QtWidgets.QLabel("学生部署", objectName="pageTitle"))
        overview = card("运行状态")
        overview_layout = QtWidgets.QVBoxLayout(overview)
        readouts = QtWidgets.QHBoxLayout()
        self.device_state = self._readout(readouts, "设备")
        self.active_mode = self._readout(readouts, "当前模式")
        self.active_source = self._readout(readouts, "夹爪动作来源")
        overview_layout.addLayout(readouts)
        self.status = QtWidgets.QLabel(objectName="subtitle", wordWrap=True)
        overview_layout.addWidget(self.status)
        layout.addWidget(overview)

        controls = card("下一步")
        actions = QtWidgets.QVBoxLayout(controls)
        self.next_step = QtWidgets.QLabel("正在加载配置…", objectName="deploymentNextStep", wordWrap=True)
        actions.addWidget(self.next_step)
        self.checkpoint = QtWidgets.QLineEdit()
        self.prepared = QtWidgets.QLineEdit()
        self.replay_output = QtWidgets.QLineEdit(str(run_folder("replay")))
        self.mode = QtWidgets.QComboBox()
        for mode, caption in MODES.items():
            self.mode.addItem(caption, mode)
        self.replay_split = QtWidgets.QComboBox()
        for caption, value in (("自动选择", "auto"), ("验证集", "val"), ("训练集", "train")):
            self.replay_split.addItem(caption, value)
        self.python = str(OUTPUTS / ".venv/Scripts/python.exe")
        self.mode_caption = QtWidgets.QLabel("拟启动模式")
        self.apply_mode = window._button(
            "应用所选模式", "student_mode", payload=lambda: {"value": self.mode.currentData()}, update=False
        )
        self.apply_target = window._button(
            "应用目标", "target", payload=lambda: {"value": self.target.text()}
        )
        self.target = window._new_field("target_N")
        settings = QtWidgets.QGridLayout()
        settings.addWidget(self.mode_caption, 0, 0)
        settings.addWidget(self.mode, 0, 1)
        settings.addWidget(self.apply_mode, 0, 2)
        settings.addWidget(QtWidgets.QLabel("目标力 (N)"), 0, 4)
        settings.addWidget(self.target, 0, 5)
        settings.addWidget(self.apply_target, 0, 6)
        settings.setColumnStretch(3, 1)
        actions.addLayout(settings)
        self.mode_help = QtWidgets.QLabel(objectName="subtitle", wordWrap=True)
        actions.addWidget(self.mode_help)
        model_row = QtWidgets.QHBoxLayout()
        self.model_summary = QtWidgets.QLabel("模型：未选择", wordWrap=True)
        self.choose_model = button("选择模型…", self._choose_checkpoint)
        model_row.addWidget(self.model_summary, 1)
        model_row.addWidget(self.choose_model)
        actions.addLayout(model_row)
        self.confirmed = QtWidgets.QCheckBox(window.confirmed.text().replace("\n", " "))
        self.confirmed.toggled.connect(window.confirmed.setChecked)
        window.confirmed.toggled.connect(self.confirmed.setChecked)
        actions.addWidget(self.confirmed)
        live = QtWidgets.QHBoxLayout()
        self.connect = window._button("连接只读", "connect", primary=True)
        self.start_caption = "启动夹爪部署" if window.gripper_only else "启动七轴部署"
        self.start = window._button(self.start_caption, "start", payload=self._payload, primary=True)
        self.takeover = window._button(
            "切回 Teacher", "student_mode", payload=lambda: {"value": "teacher"}, update=False
        )
        for item in (self.connect, self.start, self.takeover):
            live.addWidget(item)
        live.addStretch()
        actions.addLayout(live)
        layout.addWidget(controls)

        self.record_box = CollapsibleBox("示范录制")
        record = QtWidgets.QHBoxLayout(self.record_box.content)
        self.recording = QtWidgets.QCheckBox(window.recording_enabled.text())
        self.recording.toggled.connect(window.recording_enabled.setChecked)
        window.recording_enabled.toggled.connect(self.recording.setChecked)
        record.addWidget(self.recording, 1)
        record.addWidget(window._button("开始录制", "record_start", update=False))
        record.addWidget(window._button("结束并保存", "record_finish", update=False))
        layout.addWidget(self.record_box)

        self.replay_box = CollapsibleBox("离线回放与模型详情")
        replay = QtWidgets.QVBoxLayout(self.replay_box.content)
        form = QtWidgets.QFormLayout()
        form.addRow("模型文件", path_field(self.checkpoint, pattern="PyTorch (*.pt)"))
        form.addRow("回放数据目录", path_field(self.prepared, directory=True))
        form.addRow("回放分组", self.replay_split)
        form.addRow("新回放目录", self.replay_output)
        replay.addLayout(form)
        offline = QtWidgets.QHBoxLayout()
        self.inspect_button = button("加载模型信息", self._inspect)
        self.replay_button = button("运行离线回放", self._replay)
        self.cancel = button("取消离线任务", lambda: self.job.cancel())
        self.cancel.setEnabled(False)
        for item in (self.inspect_button, self.replay_button, self.cancel):
            offline.addWidget(item)
        replay.addLayout(offline)
        self.log = text_view(165)
        replay.addWidget(self.log)
        self.job = OfflineJob(self.log)
        self.job.finished.connect(self._done)
        self.artifacts = StudentArtifacts(replay)
        layout.addWidget(self.replay_box)
        logs = CollapsibleBox("会话日志与部署报告")
        log_layout = QtWidgets.QVBoxLayout(logs.content)
        links = QtWidgets.QHBoxLayout()
        links.addWidget(button("打开会话日志", window.open_log_directory))
        links.addWidget(button("读取最近部署报告", self._show_live_result))
        log_layout.addLayout(links)
        self.live_result = text_view(220)
        log_layout.addWidget(self.live_result)
        layout.addWidget(logs)
        layout.addStretch()
        self._model_info = None
        self._model_error = None
        self._inspection_path = None
        self.mode.currentIndexChanged.connect(self._refresh_page)
        self.confirmed.toggled.connect(self._refresh_page)
        self.checkpoint.textChanged.connect(self._refresh_page)

    @staticmethod
    def _readout(layout, title):
        column = QtWidgets.QVBoxLayout()
        column.addWidget(QtWidgets.QLabel(title, objectName="caption"))
        value = QtWidgets.QLabel("—", objectName="deploymentReadout", wordWrap=True)
        column.addWidget(value)
        layout.addLayout(column, 1)
        return value

    def _refresh_page(self, *_):
        if self.window._snapshot is not None:
            self.refresh(self.window._snapshot)

    def _choose_checkpoint(self):
        value, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.page, "选择学生模型", self.checkpoint.text(), "PyTorch (*.pt)"
        )
        if value:
            self.set_checkpoint(Path(value), self.python)

    def refresh(self, snapshot):
        """Render actual mode, source and timing from the owner snapshot."""
        state = snapshot.state
        running = state == "running"
        ready = state in ("monitoring", "ready")
        selected = self.mode.currentData()
        row = snapshot.telemetry
        active = row.get("student_mode") if running else None
        phase = row.get("phase") if running else None
        evidence = row.get("student_prediction") if running else None
        self.device_state.setText(self.window.state_badge.text())
        self.active_mode.setText(MODES.get(active, "等待控制反馈" if running else "尚未启动"))
        source = (
            SOURCES.get(row.get("gripper_action_source"))
            if running and phase != "FAULT" and row.get("send_status", "submitted") == "submitted"
            else None
        )
        self.active_source.setText(source or ("等待动作" if running and phase != "FAULT" else "无"))
        self.mode_caption.setText("切换至" if running else "拟启动模式")
        self.mode_help.setText(
            MODE_HELP[selected].replace("，六轴继续跟随", "")
            if self.window.gripper_only
            else MODE_HELP[selected]
        )
        self.connect.setVisible(state in ("disconnected", "recovery_required", "connecting"))
        self.start.setVisible(ready or state == "starting")
        self.apply_mode.setVisible(running)
        self.apply_target.setVisible(running)
        self.takeover.setVisible(running and active in ("shadow", "student"))
        self.confirmed.setVisible(ready)
        self.confirmed.setEnabled(self.window.confirmed.isEnabled())
        self.recording.setEnabled(self.window.recording_enabled.isEnabled())
        self.record_box.toggle.setText("示范录制 · " + self.window.record_badge.text().removeprefix("录制："))
        path = self.checkpoint.text().strip()
        info = self._selected_model_info()
        model_caption = "下次启动模型" if running else "模型"
        self.model_summary.setText(
            f"{model_caption}：{info['model'].upper()} · {Path(path).name} · 已加载"
            if info
            else f"{model_caption}：{Path(path).name if path else '未选择'}"
        )
        if self._model_error and path == self._model_error:
            self.model_summary.setText(self.model_summary.text() + " · 加载失败，请展开模型详情")
        start_reason = snapshot.capabilities.get("start", "")
        if not self.confirmed.isChecked():
            start_reason = start_reason or "请先完成机械和力通道确认"
        if selected != "teacher" and not path:
            start_reason = start_reason or "请先选择学生模型"
        elif path and info is None:
            start_reason = start_reason or "请先加载并检查所选模型"
        self.start.setEnabled(ready and not start_reason and not self.window._closing)
        self.start.setToolTip(start_reason or self.start_caption)
        if running:
            reason = snapshot.capabilities.get("student_mode", "等待控制反馈")
            self.apply_mode.setEnabled(not reason and selected != active and not self.window._closing)
        status = []
        if running and row.get("force_valid") and row.get("force_mean_N") is not None:
            target = row.get("force_target_effective_N")
            text = f"实测平均力 {row['force_mean_N']:.2f} N"
            status.append(f"{text} / 生效目标 {target:g} N" if target is not None else text)
        position = row.get("q_measured_deg") if ready and row.get("joint_valid") else None
        limits = row.get("gripper_calibration_range_deg") if position is not None else None
        if position is not None:
            status.append(f"只读夹爪位置 {position:+.3f}°")
        if evidence:
            status.append(f"学生建议 {evidence['rate_deg_s']:+.3f} °/s · 前向 {evidence['model_ms']:.3f} ms")
        if running and row.get("loop_elapsed_s") is not None:
            status.append(f"控制 {row['loop_elapsed_s'] * 1000:.3f} ms")
        self.status.setText("  ·  ".join(status))
        self.status.setVisible(bool(status))
        self.window._set_tone(
            self.next_step,
            "guideTone",
            "attention"
            if snapshot.error or (limits and not limits[0] <= position <= limits[1])
            else "normal",
        )
        self.next_step.setText(self._next_step(snapshot, selected, active, phase, position, limits, path))

    def _next_step(self, snapshot, selected, active, phase, position, limits, path):
        state, row = snapshot.state, snapshot.telemetry
        if snapshot.error or phase == "FAULT":
            return "会话异常。打开顶部「问题详情」查看原因。"
        if state == "running":
            if row.get("student_shadow_error"):
                return "Shadow 推理已停止，Teacher 继续控制。请查看会话日志。"
            if active is None:
                return "等待控制循环确认模式和动作来源。"
            if phase == "FORCE_TRACK" and row.get("gripper_action_source") != "transition":
                if row.get("contact_event") == "contact_lost":
                    return "检测到接触丢失。观察夹爪与力读数，必要时使用顶部停止。"
                return {
                    "shadow": "正在做 Shadow。查看学生建议方向和控制耗时。",
                    "student": "学生正在保力。需要接管时点「切回 Teacher」。",
                    "teacher": "Teacher 正在保力。可查看实测力和生效目标。",
                }.get(active, "等待控制循环确认保力模式。")
            if phase == "FOLLOW_WAIT_CLEAR":
                return "夹爪已退出保力，等待重新接触。"
            if phase == "FORCE_TRACK":
                return "正在做接触对齐，完成后进入保力。"
            if phase == "FOLLOW":
                return "六轴和夹爪正在跟随主端。建立接触后进入保力。"
            return "查看当前夹爪动作来源。需要结束时使用顶部停止。"
        if state in ("monitoring", "ready"):
            if limits and not limits[0] <= position <= limits[1]:
                return (
                    f"夹爪读数 {position:+.3f}° 超出校准范围 {limits[0]:g}° 至 {limits[1]:g}°。"
                    "请先核对夹爪姿态与编码器零点。"
                )
            if selected != "teacher" and not path:
                return "选择学生模型，再完成机械和力通道确认。"
            if path and self._selected_model_info() is None:
                return "请先加载并检查所选模型。"
            if not self.confirmed.isChecked():
                return "现场确认机械支撑、校准与力通道，双手移开后勾选确认。"
            return (
                snapshot.capabilities.get("start")
                or f"点击「{self.start_caption}」，进入 {MODES[selected]}。"
            )
        if state in ("disconnected", "recovery_required"):
            return "点击「连接只读」，检查设备反馈。"
        return snapshot.message or "等待当前操作完成。"

    def set_checkpoint(self, checkpoint, python):
        """Use the selected training artifact and its associated prepared data."""
        self.checkpoint.setText(str(checkpoint))
        self.python = python
        self._fill_prepared(checkpoint)
        self.window.navigation.setCurrentRow(5)
        if not self.job.busy:
            self._inspect()

    def _fill_prepared(self, checkpoint):
        config = checkpoint.parent / "train_config.json"
        if config.is_file():
            prepared = read_json(config).get("prepared")
            if prepared:
                self.prepared.setText(prepared)

    def _selected_model_info(self):
        path = self.checkpoint.text().strip()
        return (
            self._model_info
            if path and self._model_info and self._model_info["path"] == str(Path(path).resolve())
            else None
        )

    def _payload(self):
        path = self.checkpoint.text().strip()
        info = self._selected_model_info()
        if path and info is None:
            raise ValueError("请先加载并检查所选模型")
        default_pin = getattr(self, "default_model_pin", None)
        if info and default_pin and info["path"] == default_pin[0] and info.get("sha256") != default_pin[1]:
            raise ValueError("默认部署模型已改变，请恢复已验证权重")
        deployment = {"checkpoint": path, "mode": self.mode.currentData()}
        if info and info.get("contract"):
            deployment["history_contract"] = info["contract"]
        if info and info.get("sha256"):
            deployment["checkpoint_sha256"] = info["sha256"]
        return {
            "mode": "approach" if self.window.gripper_only else "hybrid",
            "confirmed": self.window.confirmed.isChecked(),
            "deployment": deployment,
        }

    def _start_job(self, python, args):
        self.inspect_button.setEnabled(False)
        self.replay_button.setEnabled(False)
        self.cancel.setEnabled(True)
        self.job.start(python, [args])

    def _checkpoint_path(self):
        path = Path(self.checkpoint.text().strip()).resolve()
        if not path.is_file():
            raise ValueError("请选择 checkpoint 文件")
        return path

    def _inspect(self):
        try:
            checkpoint = self._checkpoint_path()
            if not self.prepared.text().strip():
                self._fill_prepared(checkpoint)
            self._inspection_path = str(checkpoint)
            self._model_info = None
            self._model_error = None
            self.replay_run = None
            self._start_job(
                sys.executable,
                ["-m", "lerobot.force_student.inference", checkpoint, "--history-contract", "auto"],
            )
        except (OSError, ValueError) as exc:
            self._model_error = self.checkpoint.text().strip()
            self.log.appendPlainText(str(exc))
            self._refresh_page()

    def _replay(self):
        try:
            checkpoint = self._checkpoint_path()
            info = self._selected_model_info()
            if info is None:
                raise ValueError("请先加载并检查所选模型")
            contract = info.get("contract", "legacy")
            prepared = Path(self.prepared.text()).resolve()
            if not (prepared / "manifest.json").is_file():
                raise ValueError("请选择 prepared 数据目录或部署日志的 stream 目录")
            control = prepared / "control.jsonl"
            if contract != "legacy" and not control.is_file():
                raise ValueError("因果历史模型请选择包含 control.jsonl 的完整部署日志目录")
            source = ["--control", control] if control.is_file() else ["--prepared", prepared]
            output = Path(self.replay_output.text()).resolve()
            self.replay_run = output
            python = self.python if Path(self.python).is_file() else sys.executable
            self._start_job(
                python,
                [
                    "-m",
                    "lerobot.force_student.replay",
                    "--checkpoint",
                    checkpoint,
                    "--history-contract",
                    contract,
                    *source,
                    "--split",
                    self.replay_split.currentData(),
                    "--output",
                    output,
                ],
            )
        except (OSError, ValueError) as exc:
            self.log.appendPlainText(str(exc))

    def _done(self, success):
        self.inspect_button.setEnabled(True)
        self.replay_button.setEnabled(True)
        self.cancel.setEnabled(False)
        if success and self.replay_run is not None:
            self.artifacts.show(self.replay_run)
            self.replay_output.setText(str(run_folder("replay")))
        elif success:
            try:
                model = json.loads(self.job.output)
                self.log.setPlainText(json.dumps(model, ensure_ascii=False, indent=2))
                self._model_info = model
            except ValueError:
                pass
        elif self._inspection_path is not None and not self.job.cancelled:
            self._model_error = self._inspection_path
        self._inspection_path = None
        self._refresh_page()

    def _show_live_result(self):
        snapshot = self.window.controller.snapshot()
        try:
            report = read_json(Path(snapshot.log_path))
            self.live_result.setPlainText(json.dumps(report["deployment"], ensure_ascii=False, indent=2))
        except (OSError, ValueError, KeyError):
            self.live_result.setPlainText("最近一次会话没有可读取的部署报告。")
