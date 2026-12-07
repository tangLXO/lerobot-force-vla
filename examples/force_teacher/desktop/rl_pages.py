"""Six-tab RL Teacher workbench using the shared desktop session controller."""

from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from b601_session import PROJECT

from lerobot.force_rl.config import RLConfig
from lerobot.utils.import_utils import _pyside6_available

from .charts import TelemetryCharts
from .student_pages import DEFAULT_ROOTS, OfflineJob, button, path_field, read_json, text_view
from .widgets import CollapsibleBox, card, scroll_page

if _pyside6_available:
    import pyqtgraph as pg
    from PySide6 import QtCore, QtGui, QtWidgets

_OUTPUT = PROJECT / "outputs/force_rl"
_TABS = ("数据与预训练", "准备与配置", "在线微调", "评估对比", "模型与部署", "记录与诊断")
_GROUPS = {
    "observation": "原生输入",
    "model": "网络",
    "action": "动作映射",
    "bc": "BC 训练",
    "sac": "SAC 优化",
    "reward": "奖励与终止",
    "session": "调度、Replay 与进程",
}
_STAGES = {
    "ip": "I-P 保力",
    "shadow": "Shadow",
    "shadow_bc": "BC Shadow",
    "bc": "BC 接管",
    "critic_warmup": "Critic 预热 / 采样",
    "enable_actor": "启用 Actor 更新",
    "train": "SAC 微调",
    "pause": "暂停 · I-P 保力",
    "finished": "结束 · 停机保存",
    "deploy": "确定性部署",
    "evaluate_ip": "I-P 对照",
    "evaluate_bc": "冻结 BC 对照",
    "evaluate_sac": "冻结 SAC 对照",
}
_SOURCES = {"teacher": "I-P", "force_rl": "网络", "transition": "接触对齐"}
_TERMS = {
    "band": "带内",
    "error": "误差",
    "overshoot": "过冲",
    "late": "超时",
    "action": "动作幅度",
    "smoothness": "动作变化",
    "damping": "近目标力变化",
    "safety": "Safety",
    "hold": "首次保持",
    "fault": "故障覆盖",
    "clip_adjustment": "限幅修正",
}
_ACTION_FIELDS = {"opening_deg_s": "max_open_speed_deg_s", "closing_deg_s": "max_close_speed_deg_s"}


def _caption(text):
    return QtWidgets.QLabel(text, objectName="caption", wordWrap=True)


def _new_output(prefix):
    return _OUTPUT / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"


def _scalar(value, digits=4):
    if isinstance(value, bool):
        return "是" if value else "否"
    return f"{value:.{digits}g}" if isinstance(value, (int, float)) else "—" if value is None else str(value)


def _unit(name):
    if name.endswith("_deg_s"):
        return "°/s"
    if name.endswith("_ms"):
        return "ms"
    if name.endswith("_s"):
        return "s"
    if name.lower().endswith(("_n", "_targets_n")):
        return "N"
    if name.endswith("_hz"):
        return "Hz"
    return "—"


def _button_row(layout, *widgets):
    row = QtWidgets.QHBoxLayout()
    for widget in widgets:
        row.addWidget(widget)
    row.addStretch(1)
    layout.addLayout(row)


def _json_value(value):
    return json.dumps(value, ensure_ascii=False)


class RLTeacherPage:
    """Configure, observe and export RL runs without owning devices on the Qt thread."""

    def __init__(self, window):
        self.window = window
        self.page = QtWidgets.QWidget(objectName="rlTeacherPage")
        shell = QtWidgets.QVBoxLayout(self.page)
        shell.setContentsMargins(16, 10, 16, 9)
        shell.setSpacing(7)
        shell.addWidget(QtWidgets.QLabel("RL Teacher", objectName="pageTitle"))
        self.status = _caption("设备 · 等待状态　　动作来源 · —　　阶段 · —　　模型 · —")
        self.status.setObjectName("rlStatus")
        shell.addWidget(self.status)
        self.tabs = QtWidgets.QTabWidget(objectName="rlTeacherTabs")
        self.tabs.setUsesScrollButtons(True)
        shell.addWidget(self.tabs, 1)
        self.notice = _caption("")
        self.notice.setObjectName("rlFeedback")
        shell.addWidget(self.notice)
        self.draft = json.loads(_json_value(RLConfig().document()))
        self.draft["reward"]["interval_clock"] = "decision_v3"
        self.active = self.bc_effective = None
        self.pending_start = None
        self.follow_ip_limits = True
        self._ip_limits = None
        self._table_busy = False
        self._pending = None
        self._trace_history = []
        self._session_id = None
        self._last_render = 0.0
        self._latest_reward = None
        self._reward_key = None
        self._data_output = self._report_output = self._temporary_config = None
        self._commands = []
        self._data_tab()
        self._prepare_tab()
        self._online_tab()
        self._evaluation_tab()
        self._deployment_tab()
        self._diagnostics_tab()
        self._refresh_fields()
        self.window.confirmed.toggled.connect(self.confirmed.setChecked)
        self.confirmed.toggled.connect(self.window.confirmed.setChecked)
        self.confirmed.toggled.connect(self._local_refresh)
        self.bc_checkpoint.textChanged.connect(self._local_refresh)
        self.tabs.currentChanged.connect(self._local_refresh)

    @property
    def jobs(self):
        """Return child jobs that the desktop waits for when closing."""
        return self.data_job, self.report_job

    def _tab(self, index, hint):
        scroll, _, layout = scroll_page()
        layout.setContentsMargins(13, 10, 13, 14)
        layout.setSpacing(10)
        layout.addWidget(_caption(hint))
        self.tabs.addTab(scroll, _TABS[index])
        return layout

    def _add_root(self, edit):
        value = QtWidgets.QFileDialog.getExistingDirectory(self.page, "选择示教或 BenchTrace 目录")
        if value and value not in edit.toPlainText().splitlines():
            edit.appendPlainText(value)

    def _data_tab(self):
        layout = self._tab(0, "按完整会话分组，每行一个目录。验证组留空时，结果标为训练集诊断。")
        roots = QtWidgets.QHBoxLayout()
        for title, key in (("训练会话", "train_roots"), ("验证会话", "validation_roots")):
            group = card(title)
            column = QtWidgets.QVBoxLayout(group)
            edit = QtWidgets.QPlainTextEdit()
            edit.setMaximumHeight(78)
            edit.setPlaceholderText("每行一个 Sidecar v2 数据集目录")
            column.addWidget(edit)
            _button_row(column, button("添加目录…", lambda _, target=edit: self._add_root(target)))
            roots.addWidget(group, 1)
            setattr(self, key, edit)
        layout.addLayout(roots)
        self.train_roots.setPlainText("\n".join(str(path) for path in DEFAULT_ROOTS if path.is_dir()))
        options = QtWidgets.QFormLayout()
        self.data_output = QtWidgets.QLineEdit(str(_new_output("bc")))
        self.data_output.setAccessibleName("BC 新输出目录")
        self.compute_device = QtWidgets.QComboBox()
        self.compute_device.addItems(("auto", "cpu", "cuda"))
        options.addRow("新输出目录", self.data_output)
        options.addRow("计算设备", self.compute_device)
        layout.addLayout(options)
        self.data_buttons = (
            button("检查数据与速度分布", lambda: self._offline("check")),
            button("开始 BC 预训练", lambda: self._offline("bc")),
            button("合成 BC 演示", lambda: self._offline("synthetic")),
            button("完整离线演练", lambda: self._offline("demo")),
        )
        self.cancel_data = button("取消", lambda: self.data_job.cancel())
        self.cancel_data.setEnabled(False)
        _button_row(layout, *self.data_buttons, self.cancel_data)
        self.data_log = text_view(130)
        self.data_log.document().setMaximumBlockCount(400)
        layout.addWidget(self.data_log)
        self.data_job = OfflineJob(self.data_log)
        self.data_job.finished.connect(self._offline_done)
        self.data_job.process.readyReadStandardOutput.connect(self._offline_progress)
        self.data_results = CollapsibleBox("数据覆盖、BC 损失与速度预测")
        result_layout = QtWidgets.QVBoxLayout(self.data_results.content)
        self.data_summary = text_view(200)
        result_layout.addWidget(self.data_summary)
        self.loss_plot = pg.PlotWidget(background="w", title="BC 损失")
        self.loss_plot.setMinimumHeight(150)
        self.loss_plot.addLegend()
        self.loss_train = self.loss_plot.plot(pen="#087f71", name="训练")
        self.loss_validation = self.loss_plot.plot(pen="#bd562e", name="验证")
        result_layout.addWidget(self.loss_plot)
        self.prediction_episode = QtWidgets.QComboBox()
        self.prediction_episode.currentIndexChanged.connect(self._show_predictions)
        result_layout.addWidget(self.prediction_episode)
        self.prediction_plot = pg.PlotWidget(background="w", title="示教提交与 BC 预测速度 (°/s)")
        self.prediction_plot.setMinimumHeight(160)
        self.prediction_plot.addLegend()
        self.prediction_label_curve = self.prediction_plot.plot(pen="#087f71", name="实际提交")
        self.prediction_curve = self.prediction_plot.plot(pen="#bd562e", name="BC 预测")
        result_layout.addWidget(self.prediction_plot)
        layout.addWidget(self.data_results)
        layout.addStretch(1)
        self._prediction_csv = None
        self._epochs = []
        self._epoch_bytes_read = 0

    def _prepare_tab(self):
        layout = self._tab(
            1, "新会话使用 decision_v3。调度组填写现场确认的 proposal_limit_deg_s。单独做冻结测试时将 frozen_only 设为 true。"
        )
        device = card("只读连接与机械确认")
        controls = QtWidgets.QVBoxLayout(device)
        self.ready_hint = _caption("")
        controls.addWidget(self.ready_hint)
        self.confirmed = QtWidgets.QCheckBox(self.window.confirmed.text().replace("\n", " "))
        controls.addWidget(self.confirmed)
        object_row = QtWidgets.QFormLayout()
        self.object_id = QtWidgets.QLineEdit(objectName="rlObjectId")
        self.object_id.setPlaceholderText("例如 bottle-a；多次使用同一物体时保留同一标识")
        self.object_id.textChanged.connect(self._local_refresh)
        object_row.addRow("物体标识", self.object_id)
        controls.addLayout(object_row)
        self.connect = self.window._button("连接只读", "connect", primary=True)
        self.start = button("启动 RL 夹爪", self._start)
        self.start.setObjectName("primary")
        _button_row(
            controls,
            self.connect,
            self.start,
            button("设备与配置", lambda: self.window.navigation.setCurrentRow(2)),
            button("I-P 与 Safety", lambda: self.window.navigation.setCurrentRow(1)),
        )
        layout.addWidget(device)
        config = card("RL 参数与生效值")
        config_layout = QtWidgets.QVBoxLayout(config)
        self.group = QtWidgets.QComboBox()
        for key, label in _GROUPS.items():
            self.group.addItem(label, key)
        self.group.currentIndexChanged.connect(self._refresh_fields)
        _button_row(
            config_layout,
            self.group,
            button("检查草稿", self._validate),
            button("导入…", self._import),
            button("切换到阶段 10", self._stage10),
            button("导出…", self._export),
            button("读取 I-P 硬件速度上限", self._use_ip_limits),
        )
        self.config_table = QtWidgets.QTableWidget(0, 5, objectName="rlConfigTable")
        self.config_table.setHorizontalHeaderLabels(
            ("字段", "单位", "草稿 (JSON)", "生效 / 上次运行", "生效时机")
        )
        self.config_table.verticalHeader().hide()
        self.config_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.config_table.horizontalHeader().setSectionResizeMode(
            1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        self.config_table.itemChanged.connect(self._edit)
        config_layout.addWidget(self.config_table)
        self.action_caption = _caption("")
        config_layout.addWidget(self.action_caption)
        self.exploration_caption = _caption("")
        config_layout.addWidget(self.exploration_caption)
        self.formula = _caption("")
        config_layout.addWidget(self.formula)
        layout.addWidget(config)
        layout.addStretch(1)

    def _online_tab(self):
        layout = self._tab(
            2,
            "本段固定一份动作权重。先用 BC 初始化的策略采样并更新 Critic，随后可启用 Actor 更新。阶段 10 暂停会结束本段并保存。",
        )
        control = card("阶段控制")
        controls = QtWidgets.QVBoxLayout(control)
        _button_row(
            controls,
            self._command("BC 接管", "bc"),
            self._command("开始 / 继续微调", "train"),
            self._command("启用 Actor 更新", "enable_actor"),
            self._command("暂停微调", "pause"),
            self._command("结束并保存", "finish"),
            self._command("交回 I-P", "ip"),
        )
        self.online_state = _caption("")
        self.online_state.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.window_state = _caption("")
        controls.addWidget(self.online_state)
        controls.addWidget(self.window_state)
        layout.addWidget(control)
        self.charts = TelemetryCharts(seconds=20)
        self.online_plots = (
            self.charts.create(
                "平均力、目标与误差带 (N)",
                (
                    ("force_mean_N", "平均力", "#087f71"),
                    ("force_target_effective_N", "目标", "#374e68"),
                    ("rl_upper_band", "上界", "#a5b4c4"),
                    ("rl_lower_band", "下界", "#a5b4c4"),
                ),
                minimum_height=156,
                legend_columns=4,
            ),
            self.charts.create(
                "网络提议与实际提交速度 (°/s)",
                (
                    ("rl_proposed", "网络提议", "#bd562e"),
                    ("u_label_deg_s", "实际提交", "#087f71"),
                ),
                minimum_height=145,
                legend_columns=2,
            ),
            self.charts.create("SAC 奖励", (("rl_reward_value", "转移奖励", "#087f71"),), minimum_height=137),
            self.charts.create("Critic 损失", (("rl_critic_loss", "Critic", "#5663a2"),), minimum_height=137),
        )
        for plot in self.online_plots:
            plot.setMaximumHeight(plot.minimumHeight() + 24)
            layout.addWidget(plot)
        audit = CollapsibleBox("奖励分项、限幅与故障覆盖")
        audit_layout = QtWidgets.QVBoxLayout(audit.content)
        self.reward_contract = _caption("等待生效奖励配置")
        audit_layout.addWidget(self.reward_contract)
        self.reward_view = text_view(215)
        audit_layout.addWidget(self.reward_view)
        layout.addWidget(audit)
        layout.addStretch(1)

    def _evaluation_tab(self):
        layout = self._tab(3, "对同一物体分别运行冻结 I-P、BC、SAC。目标顺序、保持时间和轮数来自生效配置。")
        _button_row(
            layout,
            self._command("运行 I-P 对照", "evaluate_ip"),
            self._command("运行冻结 BC", "evaluate_bc"),
            self._command("运行冻结 SAC", "evaluate_sac"),
            self._command("标记扰动", "mark_disturbance"),
        )
        self.evaluation_state = _caption("")
        layout.addWidget(self.evaluation_state)
        self.segments = QtWidgets.QTableWidget(0, 8, objectName="rlEvaluationTable")
        self.segments.setHorizontalHeaderLabels(
            ("来源", "目标 N", "入带 s", "稳定入带 s", "保持 s", "过冲 N", "Safety", "故障")
        )
        self.segments.verticalHeader().hide()
        self.segments.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.segments.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.segments.setMinimumHeight(180)
        layout.addWidget(self.segments)
        self.report_image = QtWidgets.QLabel("从「记录与诊断」导出后显示原生力曲线叠加图。", wordWrap=True)
        layout.addWidget(self.report_image)
        layout.addStretch(1)

    def _deployment_tab(self):
        layout = self._tab(4, "模型选择在下次启动生效。Shadow 期间由 I-P 提交动作，确定性部署使用模型均值。")
        models = QtWidgets.QFormLayout()
        self.bc_checkpoint = QtWidgets.QLineEdit(objectName="rlBCCheckpoint")
        self.deployment_checkpoint = QtWidgets.QLineEdit()
        self.resume_checkpoint = QtWidgets.QLineEdit()
        models.addRow("BC checkpoint", path_field(self.bc_checkpoint, pattern="PyTorch (*.pt)"))
        models.addRow("部署 checkpoint", path_field(self.deployment_checkpoint, pattern="PyTorch (*.pt)"))
        models.addRow("恢复 SAC checkpoint", path_field(self.resume_checkpoint, pattern="PyTorch (*.pt)"))
        layout.addLayout(models)
        _button_row(
            layout,
            button("读取模型配置与指标", self._model_details),
            self._command("BC Shadow", "shadow_bc"),
            self._command("训练策略 Shadow", "shadow_training"),
            self._command("部署 Shadow", "shadow"),
            self._command("确定性部署", "deploy"),
            self._command("交回 I-P", "ip"),
        )
        _button_row(layout, button("从 BC 运行目录加载模型与配置…", self._load_bc_run))
        target_row = QtWidgets.QHBoxLayout()
        target_row.addWidget(QtWidgets.QLabel("目标力 (N)"))
        self.target = self.window._new_field("target_N")
        target_row.addWidget(self.target)
        self.apply_target = button("应用目标", self._apply_target)
        target_row.addWidget(self.apply_target)
        target_row.addStretch()
        layout.addLayout(target_row)
        self.model_view = text_view(270)
        layout.addWidget(self.model_view)
        layout.addStretch(1)

    def _diagnostics_tab(self):
        layout = self._tab(
            5, "从已结束会话读取 BenchTrace。导出包含原生峰值、逐段指标、时序分位数和奖励审计。"
        )
        self.trace_history = QtWidgets.QComboBox()
        self.trace_history.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        _button_row(
            layout,
            self.trace_history,
            button("加入所选会话", self._insert_recent),
            button("打开会话日志", self.window.open_log_directory),
        )
        self.trace_inputs = QtWidgets.QPlainTextEdit()
        self.trace_inputs.setMaximumHeight(72)
        self.trace_inputs.setPlaceholderText("每行一个 BenchTrace 目录，可叠加多份报告")
        layout.addWidget(self.trace_inputs)
        form = QtWidgets.QFormLayout()
        self.report_output = QtWidgets.QLineEdit(str(_new_output("comparison")))
        form.addRow("新导出目录", self.report_output)
        layout.addLayout(form)
        self.report_buttons = (
            button("添加会话目录…", lambda: self._add_root(self.trace_inputs)),
            button("导出 JSON / CSV / PNG", lambda: self._report(False)),
            button("按草稿重算奖励", lambda: self._report(True)),
        )
        self.cancel_report = button("取消", lambda: self.report_job.cancel())
        self.cancel_report.setEnabled(False)
        _button_row(layout, *self.report_buttons, self.cancel_report)
        self.report_log = text_view(200)
        self.report_log.document().setMaximumBlockCount(400)
        layout.addWidget(self.report_log)
        self.report_job = OfflineJob(self.report_log)
        self.report_job.finished.connect(self._report_done)
        self.diagnostic_state = _caption("")
        layout.addWidget(self.diagnostic_state)
        layout.addStretch(1)

    def _command(self, title, value):
        widget = button(title, lambda: self._send(value))
        widget.setProperty("rlCommand", value)
        widget.setEnabled(False)
        self._commands.append((widget, value))
        return widget

    def _send(self, value):
        request = self.window.dispatch("rl_command", {"value": value}, update=False)
        if request is not None:
            if value == "mark_disturbance":
                self.notice.setText("已提交扰动时间标记，等待 Owner 确认。")
            anchor = self.window._snapshot.telemetry.get("decision_anchor_ns")
            self._pending = (value, anchor)
            self._local_refresh()

    def _apply_target(self):
        try:
            value = float(self.target.text())
            if self.active is not None:
                RLConfig.from_document(self.active).session.validate_target(value)
            self.window.dispatch("target", {"value": value}, update=False)
        except (ValueError, TypeError) as exc:
            self.notice.setText(str(exc))

    def _refresh_fields(self, *_):
        group = self.group.currentData()
        if group not in self.draft:
            return
        draft = {key: value for key, value in self.draft[group].items() if key != "historical_mix"}
        effective = self.active or self.bc_effective or {}
        self._table_busy = True
        self.config_table.setRowCount(len(draft))
        self.config_table.setFixedHeight(min(234, 42 + 29 * len(draft)))
        for index, (key, value) in enumerate(draft.items()):
            timing = (
                "预训练后固定"
                if group in ("observation", "model", "action")
                else "预训练开始"
                if group == "bc"
                else "新会话 / 新分支"
            )
            live = effective.get(group, {}).get(key)
            for column, text in enumerate(
                (key, _unit(key), _json_value(value), _json_value(live) if effective else "—", timing)
            ):
                item = QtWidgets.QTableWidgetItem(text)
                if column != 2:
                    item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                self.config_table.setItem(index, column, item)
        self._table_busy = False
        self._refresh_formula()

    def _edit(self, item):
        if self._table_busy or item.column() != 2:
            return
        group = self.group.currentData()
        key = self.config_table.item(item.row(), 0).text()
        try:
            value = json.loads(item.text())
        except ValueError:
            value = item.text().strip()
        self.draft[group][key] = value
        if group == "action" and key in _ACTION_FIELDS:
            self.follow_ip_limits = False
        self._refresh_formula()

    def _refresh_formula(self):
        if self._ip_limits:
            limits = " / ".join(_scalar(value) for value in self._ip_limits)
            sync = "Replay 与奖励跟随 I-P 上限" if self.follow_ip_limits else "Replay 与奖励采用草稿上限"
            self.action_caption.setText(f"I-P 硬件张开 / 闭合上限 {limits} °/s · {sync}")
        try:
            config = RLConfig.from_document(self.draft)
            self.exploration_caption.setText(self._exploration_text(config, "草稿"))
            if self.active is not None and RLConfig.from_document(self.active) != config:
                self.exploration_caption.setText(
                    self.exploration_caption.text()
                    + "\n"
                    + self._exploration_text(RLConfig.from_document(self.active), "生效")
                )
            reward = config.reward
            self.formula.setText(
                f"草稿回报下界 −(C+B)/(1−γ) = {reward.return_floor:g} · 故障奖励 {reward.fault_reward:g} · 要求严格低于下界"
            )
        except (ValueError, TypeError) as exc:
            self.formula.setText(f"草稿无效 · {exc}")
            self.exploration_caption.setText("探索物理尺度等待有效配置")

    @staticmethod
    def _exploration_text(config, label):
        std = config.sac.exploration_std
        minimum = math.exp(config.model.log_std_min)
        opening, closing = config.action.opening_deg_s, config.action.closing_deg_s
        if config.action.learning_scale_deg_s is not None:
            scale, limit = config.action.learning_scale_deg_s, config.action.policy_limit_deg_s
            return (
                f"{label}网络输出 ±{limit:g} °/s · BC / Critic 动作 v=u/{scale:g} · "
                f"Replay 和奖励 a=u/M（张开 M={opening:g}，闭合 M={closing:g} °/s）"
                f"\n{label}初始探索 σ={std:g}（高斯变量 x） · u={limit:g}·tanh({scale:g}·x/{limit:g})"
                f" · 零速附近物理 1σ ≈ {scale * std:.4g} °/s"
                f" · log_std_min={config.model.log_std_min:.4g}，物理 1σ 下限约 {scale * minimum:.4g} °/s"
            )
        return (
            f"归一化动作 a=tanh(z) ∈ [−1,1] · {label}初始探索 σ={std:g}（tanh 前、无量纲）"
            f" · 零均值附近物理 1σ ≈ 张开 {opening * std:.4g} / 闭合 {closing * std:.4g} °/s"
            f"\nlog_std_min={config.model.log_std_min:g}，σ 下限={minimum:.4g} · 零均值附近物理 1σ 下限约 张开 {opening * minimum:.4g} / 闭合 {closing * minimum:.4g} °/s"
        )

    def _config(self):
        return RLConfig.from_document(self.draft)

    def _validate(self):
        try:
            config = self._config()
            self.notice.setText(f"RL 草稿有效 · 奖励契约 {config.reward.version[-12:]}")
        except (ValueError, TypeError) as exc:
            self.notice.setText(str(exc))

    def _stage10(self):
        self.draft["reward"]["interval_clock"] = "decision_v3"
        self._refresh_fields()
        self.notice.setText("已选择阶段 10 决策时钟。请核对调度组中的速度限制、目标力和分段预算。")

    def _import(self):
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.page, "导入 RL 配置", str(_OUTPUT), "JSON (*.json)"
        )
        if filename:
            try:
                self.draft = json.loads(_json_value(RLConfig.load(filename).document()))
                self.follow_ip_limits = False
                self._refresh_fields()
                self.notice.setText("已导入草稿，启动新会话后生效。")
            except (OSError, ValueError, TypeError) as exc:
                self.notice.setText(str(exc))

    def _export(self):
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.page, "导出 RL 配置", "rl_settings.json", "JSON (*.json)"
        )
        if filename:
            try:
                self._config().save(filename)
                self.notice.setText(f"已保存 {filename}")
            except (OSError, ValueError, TypeError) as exc:
                self.notice.setText(str(exc))

    def _use_ip_limits(self):
        self.follow_ip_limits = True
        self._sync_ip_limits(self.window._snapshot, force=True)

    def _sync_ip_limits(self, snapshot, *, force=False):
        if snapshot is None:
            return
        try:
            limits = tuple(float(snapshot.values[field]) for field in _ACTION_FIELDS.values())
        except (KeyError, ValueError, TypeError):
            return
        if force or limits != self._ip_limits:
            self._ip_limits = limits
            if self.follow_ip_limits:
                self.draft["action"].update(zip(_ACTION_FIELDS, limits, strict=True))
                self._refresh_fields()
            else:
                self._refresh_formula()

    def _checkpoint(self, edit, *, required=False):
        value = edit.text().strip()
        if not value and not required:
            return None
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise ValueError("请选择可读取的 checkpoint 文件")
        return str(path)

    def _start(self):
        try:
            config = self._config().document()
            object_id = self.object_id.text().strip()
            if not object_id or object_id.casefold() == "unspecified":
                raise ValueError("请输入本次试验的物体标识。")
            payload = {
                "mode": "approach",
                "confirmed": self.confirmed.isChecked(),
                "rl": {
                    "settings": config,
                    "object_id": object_id,
                    "bc_checkpoint": self._checkpoint(self.bc_checkpoint, required=True),
                    "deployment_checkpoint": self._checkpoint(self.deployment_checkpoint),
                    "resume_checkpoint": self._checkpoint(self.resume_checkpoint),
                },
            }
            request = self.window.dispatch("start", payload, update=False)
            if request is not None:
                self.pending_start = config
                self.notice.setText("已请求启动，等待 Owner 确认配置和实际动作来源。")
        except (ValueError, OSError, TypeError) as exc:
            self.notice.setText(str(exc))

    def _job_config(self):
        if self._temporary_config is not None:
            raise ValueError("请等待当前离线任务结束")
        config = self._config()
        with tempfile.NamedTemporaryFile(prefix="force-rl-", suffix=".json", delete=False) as handle:
            path = Path(handle.name)
        self._temporary_config = path
        try:
            config.save(path)
        except OSError:
            self._cleanup_job_config()
            raise
        return path

    def _cleanup_job_config(self):
        if self._temporary_config is not None:
            self._temporary_config.unlink(missing_ok=True)
            self._temporary_config = None

    def _offline(self, mode):
        if self.data_job.busy or self.report_job.busy:
            self.notice.setText("请等待当前离线任务结束")
            return
        try:
            output = Path(self.data_output.text()).expanduser().resolve()
            if output.exists():
                raise ValueError("选择尚不存在的新输出目录")
            if mode == "demo":
                args = ["-m", "lerobot.force_rl.demo"]
            else:
                args = ["-m", "lerobot.force_rl.offline", "--device", self.compute_device.currentText()]
                if mode == "synthetic":
                    args.append("--demo")
                else:
                    train = [
                        item.strip() for item in self.train_roots.toPlainText().splitlines() if item.strip()
                    ]
                    validation = [
                        item.strip()
                        for item in self.validation_roots.toPlainText().splitlines()
                        if item.strip()
                    ]
                    if not train:
                        raise ValueError("请先添加训练会话目录")
                    args += ["--train", *train]
                    if validation:
                        args += ["--validation", *validation]
                if mode == "check":
                    args.append("--check-only")
                args += ["--config", self._job_config()]
            self._data_output = output
            self._epochs = []
            self._epoch_bytes_read = 0
            self.data_job.start(sys.executable, [[*args, "--output", output]])
            self._job_buttons()
        except (OSError, ValueError, TypeError) as exc:
            self.notice.setText(str(exc))

    def _offline_done(self, success):
        self._cleanup_job_config()
        self._job_buttons()
        if not success:
            self.notice.setText("离线任务已停止，详情见输出日志。")
            return
        try:
            output = self._data_output
            demo_run = output / "online"
            demo = demo_run / "comparison" / "report.json"
            offline = output / "offline" if demo.is_file() else output
            data = offline / "data_report.json"
            bc = offline / "bc_report.json"
            if data.is_file():
                report = read_json(data)
                self.data_summary.setPlainText(json.dumps(report, ensure_ascii=False, indent=2))
                self.data_results.toggle.setChecked(True)
            if bc.is_file():
                trained = read_json(bc)
                if trained.get("source") == "verified_teacher":
                    self.bc_checkpoint.setText(trained["checkpoint"])
                    self.bc_effective = RLConfig.load(offline / "config.json").document()
                    self._refresh_fields()
                self._show_bc_output(offline, trained)
            if demo.is_file():
                self._remember_trace(demo_run / "trace")
                self._show_report(demo.parent)
            self.data_output.setText(str(_new_output("bc")))
            self.notice.setText(f"已生成 {output}")
        except (OSError, TypeError, KeyError, ValueError) as exc:
            self.notice.setText(str(exc))

    def _show_bc_output(self, output, trained):
        self._plot_epochs(trained["epochs"])
        self._prediction_csv = output / "predictions.csv"
        self.prediction_episode.clear()
        with self._prediction_csv.open(encoding="utf-8", newline="") as handle:
            for split, uid in dict.fromkeys(
                (row["split"], row["episode_uid"]) for row in csv.DictReader(handle)
            ):
                self.prediction_episode.addItem(f"{split} · {uid}", uid)

    def _show_predictions(self, *_):
        uid = self.prediction_episode.currentData()
        if not uid or self._prediction_csv is None:
            return
        try:
            with self._prediction_csv.open(encoding="utf-8", newline="") as handle:
                rows = [row for row in csv.DictReader(handle) if row["episode_uid"] == uid]
            time_s = [float(row["elapsed_s"]) for row in rows]
            for key, curve in (
                ("submitted_speed_deg_s", self.prediction_label_curve),
                ("predicted_speed_deg_s", self.prediction_curve),
            ):
                curve.setData(
                    time_s, [float(row[key]) if row[key] else float("nan") for row in rows], connect="finite"
                )
        except (OSError, ValueError, KeyError) as exc:
            self.notice.setText(str(exc))

    def _plot_epochs(self, epochs):
        for name, curve in (("train_loss", self.loss_train), ("validation_loss", self.loss_validation)):
            points = [(row["epoch"], row[name]) for row in epochs if row.get(name) is not None]
            curve.setData([point[0] for point in points], [point[1] for point in points])

    def _offline_progress(self):
        output = self.data_job.output
        last_line_end = output.rfind(b"\n", self._epoch_bytes_read)
        if last_line_end < 0:
            return
        fresh = output[self._epoch_bytes_read : last_line_end + 1]
        self._epoch_bytes_read = last_line_end + 1
        previous_count = len(self._epochs)
        for line in fresh.splitlines():
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(row, dict) and row.get("event") == "epoch":
                self._epochs.append(row)
        if len(self._epochs) != previous_count:
            self.data_results.toggle.setChecked(True)
            self._plot_epochs(self._epochs)

    def _load_bc_run(self):
        directory = QtWidgets.QFileDialog.getExistingDirectory(self.page, "选择 BC 运行目录", str(_OUTPUT))
        if not directory:
            return
        try:
            folder = Path(directory)
            checkpoint = folder / "best.pt"
            if not checkpoint.is_file():
                raise ValueError("运行目录缺少 best.pt")
            self.draft = json.loads(_json_value(RLConfig.load(folder / "config.json").document()))
            self.follow_ip_limits = False
            self.bc_checkpoint.setText(str(checkpoint))
            self._refresh_fields()
            self._model_details()
            self.notice.setText("已选择 BC checkpoint 及对应动作、输入配置。")
        except (OSError, ValueError, TypeError) as exc:
            self.notice.setText(str(exc))

    def _model_details(self):
        try:
            checkpoint = Path(self._checkpoint(self.bc_checkpoint, required=True))
            details = {"checkpoint": str(checkpoint)}
            for name in ("config.json", "bc_report.json"):
                source = checkpoint.parent / name
                if source.is_file():
                    details[name] = read_json(source)
            self.model_view.setPlainText(json.dumps(details, indent=2, ensure_ascii=False))
        except (OSError, ValueError) as exc:
            self.notice.setText(str(exc))

    def _job_buttons(self):
        busy = self.data_job.busy or self.report_job.busy
        for widget in (*self.data_buttons, *self.report_buttons[1:]):
            widget.setEnabled(not busy)
        self.cancel_data.setEnabled(self.data_job.busy)
        self.cancel_report.setEnabled(self.report_job.busy)

    def _remember_trace(self, path):
        path = str(path)
        if path not in self._trace_history and (Path(path) / "manifest.json").is_file():
            self._trace_history.append(path)
            self.trace_history.insertItem(0, str(Path(path).parent.name), path)
            self.trace_history.setCurrentIndex(0)

    def _insert_recent(self):
        path = self.trace_history.currentData()
        if path and path not in self.trace_inputs.toPlainText().splitlines():
            self.trace_inputs.appendPlainText(path)

    def _report(self, rescore):
        if self.data_job.busy or self.report_job.busy:
            return
        try:
            paths = [line.strip() for line in self.trace_inputs.toPlainText().splitlines() if line.strip()]
            if not paths:
                raise ValueError("请添加一个或多个 BenchTrace 目录")
            output = Path(self.report_output.text()).expanduser().resolve()
            if output.exists():
                raise ValueError("选择尚不存在的新导出目录")
            args = ["-m", "lerobot.force_rl.report", "--output", output]
            if rescore:
                args += ["--reward-config", self._job_config()]
            self._report_output = output
            self.report_job.start(sys.executable, [[*args, *paths]])
            self._job_buttons()
        except (OSError, TypeError, ValueError) as exc:
            self.notice.setText(str(exc))

    def _report_done(self, success):
        self._cleanup_job_config()
        self._job_buttons()
        if not success:
            self.notice.setText("报告导出已停止，详情见输出日志。")
            return
        try:
            output = self._report_output
            self._show_report(output)
            self.report_output.setText(str(_new_output("comparison")))
            self.notice.setText(f"已导出报告、CSV 和 PNG · {output}")
        except (OSError, KeyError, ValueError) as exc:
            self.notice.setText(str(exc))

    def _show_report(self, output):
        report = read_json(output / "report.json")
        rows = [segment for run in report["runs"] for segment in run["segments"]]
        self.segments.setRowCount(len(rows))
        keys = (
            "controller",
            "target_n",
            "first_entry_s",
            "settle_with_hold_s",
            "longest_hold_s",
            "directional_overshoot_n",
            "safety_intervention_count",
            "fault_count",
        )
        for i, segment in enumerate(rows):
            for j, key in enumerate(keys):
                self.segments.setItem(i, j, QtWidgets.QTableWidgetItem(_scalar(segment.get(key))))
        picture = QtGui.QPixmap(str(output / "comparison.png"))
        if not picture.isNull():
            self.report_image.setPixmap(
                picture.scaledToWidth(720, QtCore.Qt.TransformationMode.SmoothTransformation)
            )
        self.report_log.setPlainText(
            "\n".join(str(output / name) for name in ("report.json", "segments.csv", "comparison.png"))
        )
        self.tabs.setCurrentIndex(3)

    def _local_refresh(self, *_):
        if self.window._snapshot is not None:
            self.refresh(self.window._snapshot)

    def _update_pending(self, row, rl):
        if self._pending is None:
            return "—"
        requested, sent_at = self._pending
        active = rl.get("requested_stage")
        expected = "finished" if requested == "finish" else requested
        error = rl.get("request_error")
        mark = rl.get("disturbance_mark_ns")
        marked = requested == "mark_disturbance" and mark is not None and (sent_at is None or mark > sent_at)
        actor_enabled = requested == "enable_actor" and rl.get("actor_updates_enabled")
        if row.get("decision_anchor_ns") != sent_at and (
            active == expected or error or marked or actor_enabled
        ):
            self._pending = None
            if marked:
                self.notice.setText("Owner 已记录扰动时刻。")
            return error or "Owner 已确认"
        return "标记扰动" if requested == "mark_disturbance" else _STAGES.get(expected, requested)

    def refresh(self, snapshot):
        """Render detached owner facts and gate controls by the active phase."""
        self._sync_ip_limits(snapshot)
        row = snapshot.telemetry or {}
        rl = row.get("rl") or {}
        running = snapshot.state == "running" and bool(rl) and row.get("phase") != "FAULT"
        if snapshot.session_id != self._session_id:
            self._session_id = snapshot.session_id
            self.charts.points.clear()
            self.charts.last_anchor = None
            self._latest_reward = self._reward_key = None
            self._pending = None
        if self.pending_start is not None and running:
            self.active, self.pending_start = self.pending_start, None
            self._refresh_fields()
            reward = RLConfig.from_document(self.active).reward
            self.reward_contract.setText(
                f"生效下界 −(C+B)/(1−γ) = {reward.return_floor:g} · 故障奖励 {reward.fault_reward:g}"
            )
        elif snapshot.state in ("fault", "error", "disconnected"):
            self.pending_start = None
        stage = rl.get("stage")
        stage_caption = _STAGES.get(stage, stage or "—")
        if rl and row.get("phase") == "FAULT":
            stage_caption = f"故障停止 · {stage_caption}"
        elif rl and not running:
            stage_caption = f"已停止 · {stage_caption}"
        model = (row.get("rl_prediction") or {}).get("model") or rl.get("model")
        source = (
            row.get("gripper_action_source") if running and row.get("send_status") == "submitted" else None
        )
        request = self._update_pending(row, rl)
        self.status.setText(
            f"设备 · {self.window.state_badge.text()}　　动作 · {_SOURCES.get(source, source or '—')}　　阶段 · {stage_caption}　　模型 · {model or '—'}　　请求 · {request}"
        )
        ready = snapshot.state in ("monitoring", "ready")
        start_reason = snapshot.capabilities.get("start")
        if self.window.demo:
            start_reason = "离线演示使用数据页的合成 BC 和完整离线演练。"
        elif self.window.recording_enabled.isChecked():
            start_reason = "请先在「遥操与录制」关闭七轴示范录制准备。"
        elif ready and not self.confirmed.isChecked():
            start_reason = "请先勾选本次机械与力通道确认。"
        elif ready and not self.bc_checkpoint.text().strip():
            start_reason = "请先在「模型与部署」选择 BC checkpoint。"
        elif ready and self.object_id.text().strip().casefold() in ("", "unspecified"):
            start_reason = "请输入本次试验的物体标识。"
        self.confirmed.setEnabled(self.window.confirmed.isEnabled())
        self.start.setEnabled(ready and not start_reason and not self.window._closing)
        self.start.setToolTip(start_reason or "使用当前生效 I-P 与 Safety 参数启动 RL 夹爪。")
        self.ready_hint.setText(
            start_reason
            or ("只读反馈已就绪，确认机械条件后启动夹爪。" if ready else "连接只读，检查新鲜位置与力反馈。")
        )
        admission = snapshot.capabilities.get("rl_command", "请先启动 RL 会话")
        contact = rl.get("contact_detected_ns") is not None
        bc = rl.get("bc_submitted")
        shadow_bc = rl.get("shadow_bc_verified", rl.get("shadow_verified"))
        shadow_deployment = rl.get("shadow_deployment_verified", rl.get("shadow_verified"))
        learner = rl.get("learner") or {}
        requested = rl.get("requested_stage") or stage
        stage10 = str(rl.get("reward_version", "")).startswith("force-rl-reward-v3:")
        frozen = rl.get("frozen_only")
        can_evaluate = contact and (frozen or not stage10)
        can = {
            "ip": running and stage != "ip",
            "shadow": running and requested != "shadow",
            "shadow_bc": running and requested != "shadow_bc",
            "shadow_training": running and rl.get("training_shadow_required") and not rl.get("training_shadow_verified"),
            "bc": contact and shadow_bc and stage != "bc",
            "deploy": contact and shadow_deployment and stage != "deploy",
            "train": bc and requested in ("bc", "pause") and not frozen and (
                not rl.get("training_shadow_required") or rl.get("training_shadow_verified")
            ),
            "enable_actor": requested == "train"
            and bool(rl.get("critic_ready"))
            and not rl.get("actor_updates_enabled"),
            "pause": requested in ("bc", "train"),
            "finish": stage != "finished",
            "evaluate_ip": can_evaluate,
            "evaluate_bc": can_evaluate and (bc or (frozen and shadow_bc)),
            "evaluate_sac": can_evaluate and bool(rl.get("sac_evaluation_ready")),
            "mark_disturbance": rl.get("evaluation_index") is not None or stage10 and requested == "train" and not frozen,
        }
        for widget, value in self._commands:
            widget.setEnabled(running and not admission and bool(can[value]) and not self.window._closing)
        self.apply_target.setEnabled(
            running and not snapshot.capabilities.get("target") and not self.window._closing
        )
        window = row.get("rl_window") or {}
        count, covered = window.get("count"), window.get("covered_s")
        rate = (count - 1) / covered if count is not None and covered else None
        self.window_state.setText(
            f"原生窗口 {_scalar(count)} 点 · {_scalar(rate)} Hz · 覆盖 {_scalar(covered)} s · 有效比 {_scalar(window.get('valid_fraction'))}"
            f" · 最新年龄 {_scalar(window.get('latest_age_s'))} s · 重置 {window.get('reset') or '—'}"
            f" · 推理 {_scalar((row['rl_prediction']['inference_ns'] / 1e6) if row.get('rl_prediction') else None)} ms"
        )
        saved = rl.get("saved") or {}
        checkpoint_path = saved.get("path")
        save_caption = "已保存中断状态" if saved.get("interrupted") else "已保存训练状态"
        if saved.get("evidence") == "existing_files":
            save_caption = "检测到训练状态"
        save_line = f"\n{save_caption} checkpoint · {checkpoint_path}" if checkpoint_path else " · 保存 —"
        if saved.get("deployment_path"):
            save_line += f"\n部署模型 · {saved['deployment_path']}"
        self.online_state.setText(
            f"有效接触 {_scalar(rl.get('contact_s'))} s · 更新 {_scalar(learner.get('updates'))} · Replay {_scalar(learner.get('replay_size'))}"
            f" · Actor 更新 {_scalar(learner.get('actor_updates'))} · Actor 已启用 {_scalar(rl.get('actor_updates_enabled'))}"
            f" · BC Shadow {_scalar(shadow_bc)} · 部署 Shadow {_scalar(shadow_deployment)}"
            f"{save_line}"
        )
        self.evaluation_state.setText(
            f"当前 {_STAGES.get(stage, '—')} · 轮次 {_scalar(rl.get('evaluation_round'))} · 序列索引 {_scalar(rl.get('evaluation_index'))} · 目标 {_scalar(row.get('force_target_effective_N'))} N"
        )
        sidecar = row.get("rl_sidecar") or {}
        self.diagnostic_state.setText(
            f"故障或请求反馈 · {rl.get('request_error') or row.get('failure_reason') or rl.get('learner_error') or '—'}\n"
            f"Sidecar · {_scalar(sidecar.get('state'))} · {_scalar(sidecar.get('frame_count'))} 帧 · {_scalar(sidecar.get('root'))}"
        )
        if snapshot.log_path:
            self._remember_trace(Path(snapshot.log_path).parent / "stream")
        if row.get("rl_reward"):
            reward = row["rl_reward"][-1]
            self._latest_reward = reward
            key = (reward.get("end_ns"), reward.get("reward_version"), learner.get("updates"))
            if key != self._reward_key and self.tabs.currentIndex() == 2:
                self._reward_key = key
                self._render_reward(rl, learner)
        elif self._latest_reward is not None and self.tabs.currentIndex() == 2:
            self._render_reward(rl, learner)

    def _render_reward(self, rl, learner):
        reward = self._latest_reward or {}
        terms, totals = reward.get("terms") or {}, rl.get("reward_totals") or {}
        entries = [
            f"奖励 {_scalar(reward.get('reward'))} · 原始 {_scalar(terms.get('raw'))} · 限幅后 {_scalar(terms.get('clipped'))} · 故障覆盖 {_scalar(reward.get('fault_override'))}",
            f"故障 {reward.get('fault_reason') or '—'} · 源动作起点 {_scalar(reward.get('start_ns'))} ns · {reward.get('diagnostic') or '—'}",
            f"普通奖励限幅率 {_scalar(rl.get('reward_clip_rate'))} · 熵备份限幅率 {_scalar(learner.get('entropy_clip_rate'))}",
            "分项 · 瞬时 / 累计",
            *(
                f"{label} · {_scalar(terms.get(name))} / {_scalar(totals.get(name))}"
                for name, label in _TERMS.items()
            ),
        ]
        value = "\n".join(entries)
        if self.reward_view.toPlainText() != value:
            self.reward_view.setPlainText(value)

    def render(self, telemetry):
        """Render bounded plot samples while the online tab is visible."""
        if self.tabs.currentIndex() != 2 or not telemetry.get("rl"):
            return
        config = self.active or self.draft
        display_hz = config["session"].get("display_hz", 5)
        if not isinstance(display_hz, (int, float)) or not 1 <= display_hz <= 20:
            display_hz = 5
        now = time.monotonic()
        if now - self._last_render < 1 / display_hz:
            return
        self._last_render = now
        seconds = config["session"]["plot_seconds"] if self.active else 20
        if seconds != self.charts.seconds:
            self.charts.seconds = seconds
            for plot in self.online_plots:
                plot.setXRange(-seconds, 0, padding=0)
        target = telemetry.get("force_target_effective_N")
        error_band = config["reward"]["error_band_n"] if self.active else 0.2
        reward = (telemetry.get("rl_reward") or [{}])[-1]
        self.charts.append(
            {
                "decision_anchor_ns": telemetry.get("decision_anchor_ns"),
                "force_valid": telemetry.get("force_valid"),
                "force_mean_N": telemetry.get("force_mean_N"),
                "force_target_effective_N": target,
                "rl_upper_band": None if target is None else target + error_band,
                "rl_lower_band": None if target is None else target - error_band,
                "rl_proposed": (telemetry.get("rl_prediction") or {}).get("speed_deg_s"),
                "u_label_deg_s": telemetry.get("u_label_deg_s"),
                "rl_reward_value": reward.get("reward"),
                "rl_critic_loss": ((telemetry.get("rl") or {}).get("learner") or {}).get("critic_loss"),
            }
        )
        self.charts.render()
