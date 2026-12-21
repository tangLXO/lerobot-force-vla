"""Continuous FV05 training. Opening the panel has no connection or motion side effects."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import secrets
import shutil
import sys
import threading
import time
import uuid
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from fv05_sources import list_sources, resume_warning
from supervisor_pipe import supervisor_read

from lerobot.force_rl.fv05_bursts import (
    MAX_DEG,
    MAX_PEAK,
    MAX_PREVIEW_ROWS,
    MAX_TICKS,
    PERIOD_MS,
    coverage_counts,
    nominal_ticks,
    shape,
)
from lerobot.force_rl.fv05_continuous import (
    CONTINUOUS,
    CONTINUOUS_FORCE_GAP_NS,
    DEFAULT_RETURN_TIMEOUT_S,
    DEFAULT_START_DEG,
    GROUP,
    MAX_RETURN_DEG,
    Program,
    check_resume_total,
    return_motion,
)
from lerobot.utils.import_utils import _pyside6_available, require_package

if _pyside6_available:
    from PySide6 import QtCore, QtGui, QtWidgets as W

require_package("PySide6", "force-teacher-ui")

ROUTES = {"A": "SAC", "R": "RWR"}
GOALS = {"X": "2 → 3 → 2 N", "Y": "3 → 2 → 3 N"}
PROBES = {
    "build": "首触建力",
    "step": "第 2 段换力",
    "return_step": "末段换力",
    "hold": "末段稳态",
}
BURST_FIELDS = {
    "counts": ("每段次数", "2", int),
    "amplitudes": ("峰值 (°/拍)", "0.04", float),
    "ticks": ("持续拍数", "5", int),
}
FIELDS = {
    "actor_lr": ("策略学习率", "1e-5"),
    "q_lr": ("Q 与温度学习率", "1e-4"),
    "batch": ("批量大小", "64"),
    "q_ratio": ("每条转移 Q 更新数", "0.25"),
    "actor_interval": ("每次策略更新间隔（Q 步）", "4"),
    "r_steps": ("RWR 更新步数", "64"),
    "A_steady": ("SAC 稳态约束", "0.1"),
    "R_steady": ("RWR 稳态约束", "10"),
    "seed": ("训练随机种子", "42"),
    "match_n": ("配对力差 (N)", "0.25"),
    "match_deg": ("配对角差 (°)", "0.5"),
    "match_ms": ("配对时差 (ms)", "40"),
}
ACK = {
    "ready": "原 B 瓶完好封闭、独立承托，宽面对夹，机械臂静止。夹爪已卸载，设备就绪。",
    "supervised": "我会全程在场，双手远离夹点，急停可用。允许固定摆位连续执行本批计划。",
    "return": "允许首抓在空载时自动张开或收拢至设定开位，正常抓取结束后按预览向外回开。",
    "training": "允许按预览计划执行探针并训练，每抓最多触发一次探针。",
    "range_confirmed": "已在本样件验证并授权全部目标档位、首触目标、换力跳幅、各段时长及回开行程。",
    "version_switch": "同意每满 4 抓自动更新权重，校验通过后从下一抓起自动用新权重继续真机训练。",
}


def random_spec(values, total, free_bytes):
    """Validate typed ranges before allocating any repeated durations."""
    try:
        count = int(values["stages"])
        if count < 1:
            raise ValueError
    except ValueError as exc:
        raise ValueError("每抓段数须为正整数") from exc
    # Every stage requires at least 3 s of 400 Hz, two-finger float32 samples.
    if count * total * 3 * 400 * 2 * 4 > free_bytes:
        raise ValueError("仅双指样本就超出磁盘可用空间，请核对总抓数和每抓段数")
    # Each duration would need at least four characters in the Windows command line.
    if os.name == "nt" and 4 * count >= 32767:
        raise ValueError("每抓段数过多，Windows 无法传递这么长的参数，请核对段数")
    try:
        seed = int(values["seed"])
        if not 0 <= seed < 2**32:
            raise ValueError
    except ValueError as exc:
        raise ValueError("排程种子须为 0 至 4294967295 的整数") from exc
    spec = {"seed": seed}
    for key, title in (
        ("min_n", "最小力"),
        ("max_n", "最大力"),
        ("step_n", "档位步长"),
        ("max_jump_n", "最大跳幅"),
    ):
        try:
            number = float(values[key])
            if not math.isfinite(number) or number <= 0:
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"{title}须为正数，单位为 N") from exc
        spec[key] = number
    span = spec["max_n"] - spec["min_n"]
    if span < 0:
        raise ValueError("最小力不能高于最大力")
    if not span and count != 1:
        raise ValueError("多段换力至少需要两个力档。固定一个力值时，请把每抓段数设为 1")
    steps = span / spec["step_n"]
    if (
        not math.isfinite(steps)
        or (span and steps < 0.5)
        or not math.isclose(steps, round(steps), abs_tol=1e-9)
    ):
        raise ValueError("最大力与最小力之差须为档位步长的整数倍")
    if count > 1 and spec["max_jump_n"] < spec["step_n"]:
        raise ValueError("多段换力的最大跳幅不能小于档位步长")
    try:
        durations = [float(item) for item in values["dwell_s"].replace("，", ",").split(",")]
        if any(not math.isfinite(seconds) or seconds < 3 for seconds in durations):
            raise ValueError
    except ValueError as exc:
        raise ValueError("每段至少 3 秒。统一时长填一个数字，分段时长请用逗号隔开") from exc
    if len(durations) not in (1, count):
        raise ValueError(f"当前为 {count} 段。请填写一个统一时长，或用逗号分隔 {count} 个时长")
    spec["dwell_s"] = durations * count if len(durations) == 1 else durations
    if not math.isfinite(sum(spec["dwell_s"])) or sum(spec["dwell_s"]) * total * 400 * 2 * 4 > free_bytes:
        raise ValueError("时长过大，磁盘不足以保存双指样本，请核对设置")
    return spec


def numeric(text, label):
    edit = W.QLineEdit(text)
    edit.setAccessibleName(label)
    return edit


def sequence_text(values):
    return " → ".join(str(float(x)).removesuffix(".0") for x in values)


def start_values(text):
    """Allow either physical signed degrees or the customary opening magnitude."""
    try:
        values = [-abs(float(x)) for x in text.replace("，", ",").replace("−", "-").split(",")]
    except ValueError as exc:
        raise ValueError("起始开位请填角度，多个值用逗号分隔") from exc
    return None if values == [DEFAULT_START_DEG] else values


def burst_values(key, text, stages):
    title, _, kind = BURST_FIELDS[key]
    try:
        data = [kind(x) for x in text.replace("，", ",").split(",")]
        if any(not math.isfinite(v) or v <= 0 for v in data):
            raise ValueError
    except (ValueError, OverflowError) as exc:
        raise ValueError(title + ("须为正整数" if kind is int else "须为正数")) from exc
    if len(data) not in (1, stages):
        raise ValueError(f"{title}请填一个统一值，或依次填写 {stages} 段的数值")
    if key == "amplitudes" and max(data) > MAX_PEAK:
        raise ValueError("单次探针峰值不能超过 0.4° / 拍")
    return data * stages if len(data) == 1 else data


def uniform_peak(counts, ticks, budget_deg):
    """Round the physical template cost down to a six-decimal common peak."""
    coefficient = math.fsum(n * math.fsum(shape(t)) for n, t in zip(counts, ticks, strict=True))
    return math.floor(min(MAX_PEAK, budget_deg / coefficient) * 1e6) / 1e6


def degrees(value):
    return str(float(value)).removesuffix(".0") + "°"


def burst_fraction(spec, dwell_s):
    planned = sum(n * t for n, t in zip(spec["counts"], spec["ticks"], strict=True))
    total = nominal_ticks(dwell_s)
    pct = f"{100 * planned / total:.2f}".rstrip("0").rstrip(".") + "%"
    return f"{planned}/{total} 拍（{pct}）", pct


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
    program = Program(**values["program"])
    half_width = max(program.bursts["amplitudes"]) if program.bursts else values["half_width"]
    if (not program.bursts and half_width not in (0.1, 0.2, 0.4)) or values["scope"] not in ("A", "B", "C"):
        raise ValueError("请重新选择幅度和策略更新范围")
    return {
        **result,
        "half_width": half_width,
        "scope": values["scope"],
        "program": asdict(program),
    }


def choice(items, label):
    box = W.QComboBox()
    box.setAccessibleName(label)
    for value, caption in items.items():
        box.addItem(caption, value)
    return box


def caption(text="", *, accent=False):
    label = W.QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color:#056e61;font-weight:600" if accent else "color:#4d6476")
    return label


def tab(tabs, title):
    scroller = W.QScrollArea()
    scroller.setWidgetResizable(True)
    scroller.setFrameShape(W.QFrame.Shape.NoFrame)
    body = W.QWidget()
    scroller.setWidget(body)
    tabs.addTab(scroller, title)
    layout = W.QVBoxLayout(body)
    layout.setContentsMargins(8, 6, 8, 6)
    layout.setSpacing(8)
    return layout


class Panel(W.QWidget):
    """Keep the GUI responsive, and never terminate a physical worker forcibly."""

    parent_command = QtCore.Signal(str)

    def __init__(self, desktop):
        super().__init__()
        self.desktop = desktop
        self.selection = None
        self.worker = QtCore.QProcess(self)
        self.worker.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.worker.readyReadStandardOutput.connect(self.read)
        self.worker.finished.connect(self.done)
        self.worker.errorOccurred.connect(self.problem)
        self.parent_command.connect(self.parent_requested)
        self.site = None
        self.available = shutil.disk_usage(self.desktop).free
        self.started = self.stopped = self.closing = False
        self.token = None
        self.pending = b""
        self.setWindowTitle("Force-VLA · FV05 现场采集与连续训练")
        self.setStyleSheet(
            """
          QWidget {font: 10pt 'Microsoft YaHei UI'; color:#1d3445; background:#f4f7fa}
          QGroupBox {font-weight:600; background:white; border:1px solid #dce3e9; border-radius:9px;
                     margin-top:10px; padding:14px 9px 7px}
          QGroupBox::title {subcontrol-origin:margin;left:10px; padding:0 6px}
          QLabel,QCheckBox {background:transparent}
          QLineEdit,QComboBox,QPlainTextEdit,QSpinBox {background:white;border:1px solid #cdd8e0;border-radius:4px;padding:4px}
          QTabWidget::pane {border:1px solid #dce3e9}
          QTabBar::tab {background:#e6edf3;padding:8px 18px;margin-right:4px}
          QTabBar::tab:selected {background:white;color:#067766;font-weight:600}
          QTableWidget {background:white;alternate-background-color:#f2f6f9;border:0}
          QHeaderView::section {background:#deeaf1;border:0;padding:6px;font-weight:600}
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
        top.addWidget(W.QLabel("<b style='font-size:19px'>FV05 连续训练</b>　原 B 瓶 · 静臂 · 单夹爪"))
        top.addStretch()
        self.stop_button = W.QPushButton("停止本批   Esc", objectName="stop")
        self.stop_button.clicked.connect(lambda: self.stop("停止按钮"))
        top.addWidget(self.stop_button)
        outer.addLayout(top)
        self.esc = QtGui.QShortcut(QtGui.QKeySequence("Esc"), self)
        self.esc.activated.connect(lambda: self.stop("Esc 快捷键"))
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
        self.tabs = W.QTabWidget()
        outer.addWidget(self.tabs, 1)
        self._plan(tab(self.tabs, "抓取计划与预览"))
        self._probes(tab(self.tabs, "探针设置与预览"))
        self._training(tab(self.tabs, "训练参数"))
        self._confirmation(tab(self.tabs, "现场确认与日志"))
        actions = W.QHBoxLayout()
        self.files = W.QPushButton("查看本批文件")
        self.files.clicked.connect(self.open_folder)
        actions.addWidget(self.files)
        self.restore_button = W.QPushButton("载入上次参数")
        self.restore_button.setToolTip("恢复最近一次现场启动的参数及种子。不会沿用现场确认、权重或运行进度。")
        self.restore_button.clicked.connect(self.restore_last)
        actions.addWidget(self.restore_button)
        actions.addStretch()
        self.prepare_button = W.QPushButton("无设备准备")
        self.prepare_button.clicked.connect(self.prepare)
        actions.addWidget(self.prepare_button)
        self.launch = W.QPushButton(objectName="start")
        self.launch.clicked.connect(self.start)
        actions.addWidget(self.launch)
        outer.addLayout(actions)
        self.render()
        self.ready_state("未连接设备。核对抓取计划与训练参数后，点击「无设备准备」。")
        self.refresh_sources()
        screen = self.screen().availableGeometry()
        self.resize(min(1030, screen.width() - 30), min(850, screen.height() - 60))

    def _plan(self, layout):
        self.source_bar = W.QWidget()
        row = W.QHBoxLayout(self.source_bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(W.QLabel("训练起点"))
        self.start_from = W.QComboBox()
        self.start_from.setAccessibleName("训练起点")
        self.start_from.setSizeAdjustPolicy(
            W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.start_from.currentIndexChanged.connect(self.choose_start)
        row.addWidget(self.start_from, 1)
        refresh = W.QPushButton("刷新断点")
        refresh.clicked.connect(self.refresh_sources)
        row.addWidget(refresh)
        layout.addWidget(self.source_bar)
        self.plan_controls = W.QGroupBox("本批设置")
        layout.addWidget(self.plan_controls)
        grid = W.QGridLayout(self.plan_controls)
        self.total = numeric("20", "总抓数")
        self.route = choice(ROUTES, "训练方法")
        self.mode = choice({"random": "按范围随机", "fixed": "固定三段"}, "目标设定")
        self.total_label = W.QLabel("总抓数")
        grid.addWidget(self.total_label, 0, 0)
        grid.addWidget(self.total, 0, 1)
        grid.addWidget(W.QLabel("训练方法"), 0, 2)
        grid.addWidget(self.route, 0, 3)
        grid.addWidget(W.QLabel("目标设定"), 0, 4)
        grid.addWidget(self.mode, 0, 5)
        self.random_fields = {}
        self.random_widgets = []
        for i, (key, label, value) in enumerate(
            (
                ("min_n", "最小力 (N)", "2"),
                ("max_n", "最大力 (N)", "3"),
                ("step_n", "档位步长 (N)", "0.5"),
                ("stages", "每抓段数", "4"),
                ("dwell_s", "每段时长 (s)", "4,4,5,5"),
                ("max_jump_n", "最大跳幅 (N)", "1"),
                ("seed", "排程种子", str(secrets.randbits(32))),
            )
        ):
            row, col = divmod(i, 3)
            title = W.QLabel(label)
            edit = numeric(value, label)
            self.random_fields[key] = edit
            self.random_widgets.extend((title, edit))
            grid.addWidget(title, row + 1, col * 2)
            grid.addWidget(edit, row + 1, col * 2 + 1)
        self.random_fields["dwell_s"].setToolTip("至少 3 秒。可填一个时长，或用逗号依次填每段的时长。")
        self.random_fields["max_jump_n"].setToolTip("同一抓内相邻目标的最大变化量")
        self.fixed_seed = W.QCheckBox("固定种子")
        self.fixed_seed.setToolTip("勾选后本窗口保留当前排程种子。未勾选时，下一批会生成新的种子。")
        self.redraw = W.QPushButton("重新抽取")
        self.redraw.clicked.connect(self.reroll)
        self.fixed_seed.toggled.connect(self.redraw.setDisabled)
        duration_help = caption("时长可填一个数或用逗号分段，至少 3 秒。")
        self.random_widgets.extend((self.fixed_seed, self.redraw, duration_help))
        grid.addWidget(self.fixed_seed, 3, 2)
        grid.addWidget(self.redraw, 3, 3)
        grid.addWidget(duration_help, 3, 4, 1, 2)
        self.first = choice(GOALS, "第一对目标力")
        self.second = choice(GOALS, "第二对目标力")
        self.second.setCurrentIndex(1)
        self.fixed_widgets = []
        for col, (title, goal) in enumerate((("第 1 对目标", self.first), ("第 2 对目标", self.second))):
            label = W.QLabel(title)
            self.fixed_widgets.extend((label, goal))
            grid.addWidget(label, 4, col * 2)
            grid.addWidget(goal, 4, col * 2 + 1)
        self.starts = numeric(f"{-DEFAULT_START_DEG:g}", "起始开位 (°)")
        self.starts.setMaxLength(1_000_000)
        self.starts.setPlaceholderText("统一值或逐抓填写，如 250,250,251,251")
        grid.addWidget(W.QLabel("起始开位 (°)"), 5, 0)
        grid.addWidget(self.starts, 5, 1, 1, 2)
        grid.addWidget(caption("整批填一个，逐抓用逗号分隔。250 表示 −250°。首抓自动定位。"), 5, 3, 1, 3)
        self.return_travel = numeric(f"{MAX_RETURN_DEG:g}", "回开行程上限 (°)")
        self.return_timeout = numeric(f"{DEFAULT_RETURN_TIMEOUT_S:g}", "回开超时 (s)")
        grid.addWidget(W.QLabel("回开上限 (°)"), 6, 0)
        grid.addWidget(self.return_travel, 6, 1)
        grid.addWidget(W.QLabel("回开超时 (s)"), 6, 2)
        grid.addWidget(self.return_timeout, 6, 3)
        grid.addWidget(caption("仅抓后回开，最多 50°，速度 20°/秒。"), 6, 4, 1, 2)
        self.probe_link = W.QPushButton("设置探针 · 占比 / 次数 / 单次")
        self.probe_link.clicked.connect(lambda: self.tabs.setCurrentIndex(1))
        self.probe_info = caption()
        grid.addWidget(self.probe_link, 7, 0, 1, 2)
        grid.addWidget(self.probe_info, 7, 2, 1, 4)
        for col in (1, 3, 5):
            grid.setColumnStretch(col, 1)
        self.schedule = caption(accent=True)
        grid.addWidget(self.schedule, 8, 0, 1, 6)

        preview = W.QGroupBox("逐抓预览")
        layout.addWidget(preview)
        box = W.QVBoxLayout(preview)
        nav = W.QHBoxLayout()
        self.previous = W.QPushButton("上一组")
        self.next_group = W.QPushButton("下一组")
        self.group = W.QSpinBox()
        self.group.setAccessibleName("预览第几组")
        self.group.setRange(1, 1)
        self.group.setPrefix("第 ")
        self.group.setSuffix(" 组")
        self.group.setKeyboardTracking(False)
        self.page_count = W.QLabel()
        self.transition = caption(accent=True)
        nav.addWidget(self.previous)
        nav.addWidget(self.group)
        nav.addWidget(self.page_count)
        nav.addWidget(self.next_group)
        nav.addSpacing(10)
        nav.addWidget(self.transition, 1)
        box.addLayout(nav)
        self.dwell = caption()
        box.addWidget(self.dwell)
        self.table = W.QTableWidget(4, 7)
        self.table.setHorizontalHeaderLabels(
            ["抓次", "使用权重", "各段目标力 (N)", "探针时机", "探针方向", "回开后", "起始 → 回开 (°)"]
        )
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(W.QAbstractItemView.SelectionMode.NoSelection)
        self.table.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setMinimumSectionSize(72)
        self.table.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, W.QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(6, W.QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().moveSection(6, 1)
        self.table.setHorizontalScrollMode(W.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        box.addWidget(self.table)
        self.explanation = caption()
        box.addWidget(self.explanation)
        layout.addStretch()
        self.total.textChanged.connect(self.render)
        self.starts.textChanged.connect(self.render)
        self.return_travel.textChanged.connect(self.render)
        self.return_timeout.textChanged.connect(self.render)
        for edit in self.random_fields.values():
            edit.textChanged.connect(self.render)
        for control in (self.mode, self.first, self.second, self.route):
            control.currentIndexChanged.connect(self.render)
        self.group.valueChanged.connect(self.render)
        self.previous.clicked.connect(self.group.stepDown)
        self.next_group.clicked.connect(self.group.stepUp)

    def reroll(self):
        if not self.fixed_seed.isChecked() and self.plan_controls.isEnabled():
            self.random_fields["seed"].setText(str(secrets.randbits(32)))

    def _probes(self, layout):
        self.probe_controls = W.QGroupBox("探针方案")
        layout.addWidget(self.probe_controls)
        box = W.QVBoxLayout(self.probe_controls)
        header = W.QHBoxLayout()
        self.probe_mode = choice(
            {"single": "单次条件触发", "bursts": "每段手填次数", "coverage": "按拍数占比"}, "探针模式"
        )
        self.probe_mode.setCurrentIndex(2)
        header.addWidget(self.probe_mode)
        self.probe_tip = caption()
        header.addWidget(self.probe_tip, 1)
        box.addLayout(header)
        self.single_controls = W.QWidget()
        grid = W.QGridLayout(self.single_controls)
        grid.setContentsMargins(0, 0, 0, 0)
        self.width = choice(
            {v: f"峰值 {v:g}° / 拍　5 拍合计 {3 * v:g}°" for v in (0.4, 0.2, 0.1)}, "实物探针"
        )
        self.probe1 = choice(PROBES, "第一对探针时机")
        self.probe2 = choice(PROBES, "第二对探针时机")
        for i, (label, widget) in enumerate(
            (("第 1 对探针", self.probe1), ("第 2 对探针", self.probe2), ("实物探针", self.width))
        ):
            grid.addWidget(W.QLabel(label), 0, 2 * i)
            grid.addWidget(widget, 0, 2 * i + 1)
        box.addWidget(self.single_controls)

        self.burst_controls = W.QWidget()
        grid = W.QGridLayout(self.burst_controls)
        grid.setContentsMargins(0, 0, 0, 0)
        self.burst_fields = {}
        for i, (key, (title, default, _)) in enumerate(BURST_FIELDS.items()):
            edit = numeric(default, title)
            self.burst_fields[key] = edit
            label = W.QLabel(title)
            if key == "counts":
                self.counts_label = label
            grid.addWidget(label, 0, 2 * i)
            grid.addWidget(edit, 0, 2 * i + 1)
            grid.setColumnStretch(2 * i + 1, 1)
        self.coverage_label = W.QLabel("目标占比 (%)")
        self.burst_fields["coverage_pct"] = numeric("50", "探针拍数目标占比 (%)")
        self.burst_fields["coverage_pct"].setToolTip(
            "按接触后的反馈总拍数折算为完整探针次数，计划占比可能略有差异。"
        )
        grid.addWidget(self.coverage_label, 0, 0)
        grid.addWidget(self.burst_fields["coverage_pct"], 0, 1)
        self.burst_fields["budget_deg"] = numeric("10.8", "每抓累计附加角度上限 (°)")
        self.burst_fields["budget_deg"].setToolTip("整抓全部探针逐拍附加角度绝对值之和，方向相反也不抵消。")
        grid.addWidget(W.QLabel("每抓上限 (°)"), 1, 0)
        grid.addWidget(self.burst_fields["budget_deg"], 1, 1)
        self.burst_counts = caption()
        grid.addWidget(self.burst_counts, 1, 2, 1, 4)
        seed = numeric(str(secrets.randbits(32)), "探针种子")
        self.burst_fields["seed"] = seed
        self.burst_redraw = W.QPushButton("重抽时刻和方向")
        self.burst_fixed = W.QCheckBox("固定种子")
        self.burst_fixed.toggled.connect(self.burst_redraw.setDisabled)
        self.burst_redraw.clicked.connect(self.reroll_bursts)
        self.burst_fit = W.QPushButton("按上限折算统一峰值")
        self.burst_fit.setToolTip("用当前上限重算并替换全部峰值，折算结果可能高于原设置，最大 0.4° / 拍。")
        self.burst_fit.clicked.connect(self.fit_bursts)
        grid.addWidget(W.QLabel("探针种子"), 2, 0)
        grid.addWidget(seed, 2, 1)
        grid.addWidget(self.burst_fixed, 2, 2)
        grid.addWidget(self.burst_redraw, 2, 3)
        grid.addWidget(self.burst_fit, 2, 4, 1, 2)
        tip = caption(
            "10.8° 仅按初始计划计算，未经实物验证。上限按逐拍附加角度的绝对值累计，超限时可手动折算峰值。"
        )
        tip.setStyleSheet("color:#9b391c")
        grid.addWidget(tip, 3, 0, 1, 6)
        box.addWidget(self.burst_controls)
        self.probe_summary = caption(accent=True)
        box.addWidget(self.probe_summary)
        self.single_notes = caption()
        self.single_notes.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.single_notes, 1)
        self.burst_preview = W.QGroupBox("逐对预览")
        layout.addWidget(self.burst_preview, 1)
        view = W.QVBoxLayout(self.burst_preview)
        nav = W.QHBoxLayout()
        self.burst_pair = W.QSpinBox()
        self.burst_pair.setAccessibleName("预览第几对")
        self.burst_pair.setRange(1, 1)
        self.burst_pair.setPrefix("第 ")
        self.burst_pair.setSuffix(" 对")
        self.burst_pair.setKeyboardTracking(False)
        self.burst_pair_info = caption(accent=True)
        nav.addWidget(self.burst_pair)
        nav.addWidget(self.burst_pair_info, 1)
        view.addLayout(nav)
        view.addWidget(
            caption(
                "时刻从各段计划起点计算，超时不补发。同对首个探针方向相反，其余逐次同向。＋ 表示闭合，− 表示打开。"
            )
        )
        self.burst_table = W.QTableWidget(0, 8)
        t = self.burst_table
        t.setMinimumHeight(215)
        t.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionMode(W.QAbstractItemView.SelectionMode.NoSelection)
        t.setShowGrid(False)
        t.setAlternatingRowColors(True)
        t.verticalHeader().hide()
        t.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        t.horizontalHeader().setMinimumSectionSize(84)
        t.setHorizontalScrollMode(W.QAbstractItemView.ScrollMode.ScrollPerPixel)
        t.setWordWrap(False)
        view.addWidget(t)
        self.burst_pair.valueChanged.connect(self.view_pair)
        for edit in self.burst_fields.values():
            edit.textChanged.connect(self.render)
        for control in (self.probe_mode, self.probe1, self.probe2, self.width):
            control.currentIndexChanged.connect(self.render)

    def view_pair(self, number):
        page = (number + 1) // 2
        if self.group.value() != page:
            self.group.setValue(page)
        else:
            self.render()

    def reroll_bursts(self):
        if not self.burst_fixed.isChecked() and self.probe_controls.isEnabled():
            self.burst_fields["seed"].setText(str(secrets.randbits(32)))

    def burst_list(self, key, stages):
        return burst_values(key, self.burst_fields[key].text(), stages)

    def burst_schedule(self, dwell_s):
        def positive(key, title):
            try:
                value = float(self.burst_fields[key].text())
                if not math.isfinite(value) or value <= 0:
                    raise ValueError
                return value
            except ValueError as exc:
                raise ValueError(f"{title}须为正数") from exc

        ticks = self.burst_list("ticks", len(dwell_s))
        result = {"ticks": ticks, "budget_deg": positive("budget_deg", "每抓累计角度上限")}
        if self.probe_mode.currentData() == "coverage":
            pct = positive("coverage_pct", "探针拍数目标占比")
            result["coverage_pct"] = pct
            result["counts"] = coverage_counts(dwell_s, ticks, pct)
        else:
            result["counts"] = self.burst_list("counts", len(dwell_s))
        return result

    def fit_bursts(self):
        try:
            schedule = self.burst_schedule(self.program(include_bursts=False).dwell_s)
            value = uniform_peak(schedule["counts"], schedule["ticks"], schedule["budget_deg"])
            if value <= 0:
                raise ValueError("当前上限不足以分配有效峰值，请核对次数、拍数和上限")
            self.burst_fields["amplitudes"].setText(str(value))
        except ValueError as exc:
            self.probe_summary.setText(str(exc))
        except OverflowError:
            self.probe_summary.setText("当前次数过大，请先核对每段次数")

    def burst_spec(self, dwell_s):
        try:
            seed = int(self.burst_fields["seed"].text())
            if not 0 <= seed < 2**32:
                raise ValueError
        except ValueError as exc:
            raise ValueError("探针种子须为 0 至 4294967295 的整数") from exc
        return {
            **self.burst_schedule(dwell_s),
            "seed": seed,
            "amplitudes": self.burst_list("amplitudes", len(dwell_s)),
        }

    def _training(self, layout):
        self.params = W.QGroupBox("训练参数")
        layout.addWidget(self.params)
        grid = W.QGridLayout(self.params)
        self.scope = W.QComboBox()
        for key, title in (
            ("B", "B　双向支持的探针和恢复段"),
            ("A", "A　仅探针"),
            ("C", "C　所有双向支持阶段"),
        ):
            self.scope.addItem(title, key)
        self.scope.setAccessibleName("SAC 更新范围")
        grid.addWidget(W.QLabel("SAC 更新范围"), 0, 0)
        grid.addWidget(self.scope, 0, 1, 1, 3)
        self.edits = {}
        for i, (k, (label, default)) in enumerate(FIELDS.items()):
            edit = W.QLineEdit(default)
            edit.setAccessibleName(label)
            self.edits[k] = edit
            r, c = divmod(i, 2)
            grid.addWidget(W.QLabel(label), r + 1, c * 2)
            grid.addWidget(edit, r + 1, c * 2 + 1)
        self.training_notice = caption(accent=True)
        layout.addWidget(self.training_notice)
        layout.addWidget(
            caption(
                "每 4 抓训练一次。SAC 的策略更新间隔以 Q 更新步数计，改变这个值不会改变抓取次数。\n配对力差、角差与时差只用于筛选可比较的正负探针。训练参数不改变现场保护。"
            )
        )
        layout.addStretch()

    def _confirmation(self, layout):
        self.confirmation = caption(accent=True)
        layout.addWidget(self.confirmation)
        self.proof = W.QGroupBox("无设备准备通过后，由现场操作者确认本批")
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

    def return_settings(self):
        try:
            travel = float(self.return_travel.text())
            timeout = float(self.return_timeout.text())
        except ValueError as exc:
            raise ValueError("请填写回开行程上限和回开超时的数值") from exc
        return return_motion(travel, timeout)

    def program(self, *, include_bursts=True, loading_source=False):
        """Only the shared scheduler decides signs, slots and versions."""
        value = self.total.text().strip()
        self.return_settings()
        try:
            total = int(value)
            if not value.isdecimal() or total < 1:
                raise ValueError
        except ValueError as exc:
            raise ValueError("总抓数须为正整数") from exc
        done = (self.selection or {}).get("completed", 0)
        if done and not loading_source:
            check_resume_total(total, done, self.selection["through"])
        spec = None
        if self.mode.currentData() == "random":
            spec = random_spec(
                {k: w.text().strip() for k, w in self.random_fields.items()}, total, self.available
            )
        elif total * 18 * 400 * 2 * 4 > self.available:
            raise ValueError("仅双指样本就超出磁盘可用空间，请核对总抓数")
        multi = self.probe_mode.currentData() != "single"
        bursts = self.burst_spec(spec["dwell_s"] if spec else [5, 5, 8]) if multi and include_bursts else None
        starts = start_values(self.starts.text())
        if done and starts and len(starts) > 1:
            if len(starts) == total:
                starts = starts[done:]
            if len(starts) != total - done or not starts:
                raise ValueError(f"起始开位可填一个统一值，或填写剩余 {total - done} 抓的开位")
            # Absolute slot numbers are retained. Prior angles are read only from the source records.
            starts = [starts[0]] * done + starts
        try:
            return Program(
                base_epoch=self.selected_epoch(),
                total=total,
                route=self.route.currentData(),
                first=self.first.currentData() if spec is None else "X",
                second=self.second.currentData() if spec is None else "Y",
                probe1="build" if multi else self.probe1.currentData(),
                probe2="build" if multi else self.probe2.currentData(),
                random=spec,
                bursts=bursts,
                starts_deg=starts,
            )
        except ArithmeticError as exc:
            raise ValueError("目标力数值或精度超出计算范围，请重新填写") from exc

    def render(self):
        self.table.clearContents()
        multi = self.probe_mode.currentData() != "single"
        automatic = self.probe_mode.currentData() == "coverage"
        self.coverage_label.setVisible(automatic)
        self.burst_fields["coverage_pct"].setVisible(automatic)
        self.counts_label.setVisible(not automatic)
        self.burst_fields["counts"].setVisible(not automatic)
        self.burst_counts.clear()
        self.single_controls.setVisible(not multi)
        self.single_notes.setVisible(not multi)
        self.burst_controls.setVisible(multi)
        self.burst_preview.setVisible(multi)
        self.burst_table.setRowCount(0)
        self.burst_pair_info.clear()
        self.single_notes.clear()
        if multi:
            grouped = "峰值和拍数" if automatic else "次数、峰值和拍数"
            self.probe_tip.setText(
                f"占比按接触后全部反馈拍计算。{grouped}可用逗号分段填写。正弦平方波形，最多 0.4° / 拍。"
            )
        else:
            self.probe_tip.setText(
                "每抓最多一次，满足测量条件后触发。多次探针可按反馈拍数占比自动排程，也可手填每段次数。"
            )
        self.boxes["training"].setText("请先修正探针设置。" if multi else ACK["training"])
        random_mode = self.mode.currentData() == "random"
        for widget in self.random_widgets:
            widget.setVisible(random_mode)
        for widget in self.fixed_widgets:
            widget.setVisible(not random_mode)
        self.boxes["range_confirmed"].setVisible(random_mode)
        try:
            plan = self.program()
            done = (self.selection or {}).get("completed", 0)
        except ValueError as exc:
            self.page_count.clear()
            self.transition.clear()
            self.dwell.clear()
            self.explanation.clear()
            self.schedule.setText(str(exc))
            self.confirmation.setText(str(exc))
            self.probe_info.setText(str(exc))
            self.probe_summary.setText(str(exc))
            self.probe_summary.setStyleSheet("color:#9b391c;font-weight:600")
            self.launch.setText("现场启动")
            if multi:
                # Keep the requested tick ratio visible even when the angle budget is too small.
                try:
                    durations = self.program(include_bursts=False).dwell_s
                    requested = self.burst_schedule(durations)
                except ValueError:
                    return
                if sum(requested["counts"]) <= MAX_PREVIEW_ROWS and max(requested["ticks"]) <= MAX_TICKS:
                    ratio, _ = burst_fraction(requested, durations)
                    self.burst_counts.setText(f"拟排 {sequence_text(requested['counts'])} 次　{ratio}")
            return
        complete, tail = divmod(plan.total, GROUP)
        count = complete + bool(tail)
        with QtCore.QSignalBlocker(self.group):
            self.group.setRange(min(done // GROUP + 1, count), min(count, 2**31 - 1))
        page = self.group.value()
        self.previous.setEnabled(page > self.group.minimum())
        self.next_group.setEnabled(page < count)
        self.page_count.setText(f"/ 共 {count} 组")
        first = max(GROUP * (page - 1) + 1, min(done + 1, plan.total))
        last = min(page * GROUP, plan.total)
        if multi:
            with QtCore.QSignalBlocker(self.burst_pair):
                self.burst_pair.setRange(
                    (min(done + 1, plan.total) + 1) // 2, min((plan.total + 1) // 2, 2**31 - 1)
                )
                if not (first + 1) // 2 <= self.burst_pair.value() <= (last + 1) // 2:
                    self.burst_pair.setValue((first + 1) // 2)
            self.render_pair(plan)
            counts = plan.bursts["counts"]
            ratio, percentage = burst_fraction(plan.bursts, plan.dwell_s)
            limit = degrees(plan.bursts["budget_deg"])
            self.burst_counts.setText(
                ("自动计算每段次数　" if automatic else "各段次数　") + sequence_text(counts)
            )
            probe_label = (
                f"每抓共 {sum(counts)} 次，计划 {ratio}，累计 {plan.burst_total_deg():.8g}°，上限 {limit}。"
            )
            self.boxes["training"].setText(
                f"已逐项核对多次探针参数、时刻和方向，授权每抓计划占比 {percentage}、累计上限 {limit} 并训练。"
            )
        else:
            probe_label = f"单次条件触发　{self.width.currentText()}"
        self.probe_info.setText(probe_label)
        self.probe_summary.setText(probe_label)
        self.probe_summary.setStyleSheet("color:#056e61;font-weight:600")
        self.table.horizontalHeaderItem(4).setText("首个方向" if multi else "探针方向")
        if last % GROUP:
            result = "尾组只保存"
            span = str(first) if first == last else f"{first}–{last}"
            transition = f"第 {span} 抓只保存记录，不补抓、不更新。"
        else:
            version = plan.version_at(last)
            result = f"更新为 {version}"
            transition = (
                f"核验通过后，第 {last + 1} 抓切换到 {version}。"
                if last < plan.total
                else f"第 {last} 抓后保存 {version}，本批结束。"
            )
        self.transition.setText(transition)
        for i in range(GROUP):
            self.table.setRowHidden(i, first + i > last or done == plan.total)
        dwell = plan.cycle(first).dwell_s if random_mode else (5, 5, 8)
        durations = f"各段时长（秒）　{sequence_text(dwell)}　　每抓合计 {sum(dwell):g} 秒"
        self.dwell.setText(durations)
        for i, num in enumerate(range(max(first, done + 1), last + 1)):
            row = plan.slot(num)
            values = (
                str(num),
                row.version,
                sequence_text(plan.cycle(num).goals)
                if random_mode
                else GOALS[row.condition].removesuffix(" N"),
                "分段随机" if multi else PROBES[plan.probe(num)],
                "+ 闭向" if row.sign == "+" else "− 开向",
                result if num == last else "保存",
                sequence_text([plan.start_at(num), plan.return_at(num)]),
            )
            for col, value in enumerate(values):
                item = W.QTableWidgetItem(value)
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if col == 1 or (num == last and col == 5):
                    item.setForeground(QtGui.QColor("#056e61"))
                self.table.setItem(i, col, item)
        self.table.setFixedHeight(
            (last - first + 1) * self.table.verticalHeader().defaultSectionSize()
            + self.table.horizontalHeader().sizeHint().height()
            + 2
            + self.table.horizontalScrollBar().sizeHint().height()
        )
        method = ROUTES[plan.route]
        self.params.setTitle(f"{method} 训练参数")
        sac = plan.route == "A"
        self.scope.setEnabled(sac)
        for name in ("q_lr", "q_ratio", "actor_interval", "A_steady"):
            self.edits[name].setEnabled(sac)
        for name in ("r_steps", "R_steady"):
            self.edits[name].setEnabled(not sac)
        selected = self.selection or {}
        done = selected.get("completed", 0)
        through = selected.get("through", 0) if done else 0
        initial = min(done + 1, plan.total)
        info = f"{method} · {plan.total} 抓，每 4 抓更新一次，计划更新 {complete - through // GROUP} 次。"
        origin = "从 S0 开始。"
        if done:
            position = f"从第 {done + 1} 抓继续" if done < plan.total else "仅补齐末组更新"
            origin = f"断点续训 {selected['version']}，已回开 {done} 抓，{position}。"
            if done > through:
                origin += f"已保留 {done - through} 抓待更新经验。"
            info = origin + info
        elif selected:
            origin = f"从 {selected['version']} 权重新建，重置优化器和经验。"
            info = origin + info
        if tail:
            info += f"末尾 {tail} 抓只保存记录。"
        self.schedule.setText(info + "无有效更新或重载失败会停止本批。")
        self.launch.setText(f"现场启动 {plan.total} 抓")
        if done:
            self.launch.setText(f"续训剩余 {plan.total - done} 抓" if done < plan.total else "仅完成末组更新")
        summary = [info + ("" if selected else origin) + probe_label]
        if done % 2:
            summary.append("上一对跨批次，若目标或探针条件改变，两抓分别保留，不做同条件配对比较。")
        if selected:
            summary.append(f"来源 {selected['source']}　权重 SHA-256 {selected['sha256'][:12]}")
        openings = plan.starts_deg or [DEFAULT_START_DEG]
        positions = (
            f"每抓起始 {openings[0]:g}°"
            if len(openings) == 1
            else f"逐抓设定，本次首抓 {plan.start_at(initial):g}°"
        )
        summary.append(
            positions
            + "。启动后空载自动定位，偏差在 ±1° 内直接开始。正常结束回到下一抓起点，末抓回到自身起点。"
        )
        motion = self.return_settings()
        return_text = f"抓后向外回开最多 {motion['max_travel_deg']:g}°，超时 {motion['max_seconds']:g} 秒。"
        return_text += f"本批新采集测力间隔上限 {CONTINUOUS_FORCE_GAP_NS / 1e6:g} ms。"
        summary.append(return_text)
        self.boxes["return"].setText(
            f"允许首抓空载定位到 {plan.start_at(initial):g}°（最多 26°），{return_text}"
        )
        if any(a != b for a, b in zip(openings[::2], openings[1::2], strict=False)):
            summary.append("存在同对起始开位不同的抓次，不能按相同起始条件比较。")
        if random_mode:
            spec = plan.random
            summary.append(
                f"目标 {spec['min_n']}–{spec['max_n']} N，步长 {spec['step_n']} N，最大跳幅 {spec['max_jump_n']} N，排程种子 {spec['seed']}。"
            )
            probes = " / ".join(PROBES[plan.probe(n)] for n in (1, 3) if n <= plan.total)
            summary.append(durations if multi else f"{durations}　　每组探针　{probes}")
        else:
            for number, label in ((1, "第 1 对"), (3, "第 2 对")):
                if number <= plan.total:
                    timing = "" if multi else "　" + PROBES[plan.probe(number)]
                    summary.append(f"{label}　{GOALS[plan.slot(number).condition]}{timing}")
            summary.append(durations)
        if multi:
            details = [f"目标占比 {plan.bursts['coverage_pct']:g}%"] if automatic else ["手填次数"]
            for key, (title, _, _) in BURST_FIELDS.items():
                data = plan.bursts[key]
                details.append(title + "　" + sequence_text(data[:1] if len(set(data)) == 1 else data))
            summary.append("　".join(details) + f"　探针种子 {plan.bursts['seed']}")
        self.confirmation.setText("\n".join(summary))
        notes = [
            "每抓独立接触，正常结束后回开并核实空载。第 1、2 抓为一对，第 3、4 抓为一对。同对目标相同。",
            "＋ 表示额外闭合，− 表示额外打开。相邻组对调探针顺序。每抓最多触发一次，持续 5 拍，过期不追补。",
        ]
        if random_mode:
            notes[0] = (
                "每组第 1、2 抓和第 3、4 抓各成一对。每对随机抽取一条序列，两抓共用，邻段不重复。每抓正常结束后回开并核实空载。"
            )
        if multi:
            notes[1] = (
                "每对两抓的探针时刻、峰值和拍数相同。仅首个探针方向相反，其余同向。可在「探针设置与预览」逐对查看。"
            )
        selected = set() if multi else {plan.probe(n) for n in (1, 3) if n <= plan.total}
        if selected - {"hold"}:
            notes.append("建力或换力探针在所选段前 650 ms 内，沿指令方向还差 0.04–0.85 N 时触发。")
        if "hold" in selected:
            notes.append(
                "稳态探针在末段满 1 秒、连续 400 ms 误差不超过 0.10 N、距段尾至少 1.5 秒时触发。"
                if random_mode
                else "稳态探针在第 3 段开始后 3.00–3.65 秒内、双指均力距目标不超过 0.25 N 时触发。"
            )
        self.explanation.setText("\n".join(notes))
        self.explanation.setMinimumHeight(self.explanation.fontMetrics().lineSpacing() * len(notes) + 4)
        if not multi:
            self.single_notes.setText(self.explanation.text())

    def render_pair(self, plan):
        """Display the actual scheduler output; a partial pair never gains a synthetic partner."""
        first = self.burst_pair.value() * 2 - 1
        both = first < plan.total
        historical = first <= (self.selection or {}).get("completed", 0)
        label = f"第 {first}、{first + 1} 抓" if both else f"第 {first} 抓（尾组单抓）"
        if historical:
            label = f"第 {first + 1} 抓（上一抓已完成）" if both else "本次无新增抓次"
        self.burst_pair_info.setText(
            f"共 {(plan.total + 1) // 2} 对　{label}　{plan.slot(first).version}　{len(plan.dwell_s)} 段　每拍名义 {PERIOD_MS} ms"
        )
        t = self.burst_table
        t.setHorizontalHeaderLabels(
            [
                "段",
                "目标 (N)",
                "时刻 (ms)",
                "峰值 (°/拍)",
                "拍数",
                "名义 (ms)",
                f"第 {first} 抓",
                f"第 {first + 1} 抓" if both else "无配对",
            ]
        )
        t.setColumnHidden(6, historical)
        t.setColumnHidden(7, not both)
        events = plan.events(first)
        paired = plan.events(first + 1) if both else ()
        goals = (
            plan.cycle(first).goals
            if plan.random
            else ([2.0, 3.0, 2.0] if plan.slot(first).condition == "X" else [3.0, 2.0, 3.0])
        )
        t.setRowCount(len(events))

        def direction(e):
            return "＋ 闭向" if e.sign > 0 else "− 开向"

        for i, e in enumerate(events):
            cells = [
                e.stage + 1,
                goals[e.stage],
                e.offset_ms,
                e.amplitude,
                e.ticks,
                e.ticks * PERIOD_MS,
                direction(e),
            ]
            if both:
                cells.append(direction(paired[i]))
            for col, value in enumerate(cells):
                item = W.QTableWidgetItem(str(value))
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                if not i:
                    item.setForeground(QtGui.QColor("#056e61"))
                t.setItem(i, col, item)

    def ready_state(self, msg):
        self.status.setText(msg)
        self.token = None
        self.prepared = None
        self.source_bar.setEnabled(True)
        self.editable_plan()
        self.proof.setEnabled(False)
        self.prepare_button.setEnabled(True)
        self.restore_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.launch.setEnabled(False)
        self.files.setEnabled(bool(self.site and self.site.is_dir()))
        for box in self.boxes.values():
            box.setChecked(False)
        self.person.clear()
        self.history.clear()

    def selected_epoch(self):
        s = self.selection
        if not s:
            return 0
        return s["base_epoch"] + (s["through"] if s["mode"] == "weights" else 0)

    def editable_plan(self):
        editable = not self.selection or self.selection["mode"] != "resume"
        self.plan_controls.setEnabled(True)
        self.probe_controls.setEnabled(True)
        self.route.setEnabled(editable)
        self.params.setEnabled(True)
        self.training_notice.setText(
            "续训保留权重、Adam 动量、更新步数和经验回放。修改从下一次训练更新生效。"
            "修改训练随机种子会重新初始化后续采样序列。"
        )
        self.training_notice.setVisible(not editable)
        self.total_label.setText("总抓数" if editable else "累计总抓数")
        self.starts.setToolTip(
            "续训可填统一开位，或只填剩余抓次的角度。" if not editable else "可统一或逐抓填写"
        )

    def refresh_sources(self):
        field = self.desktop / "outputs/fv05_v3/field"
        options = list_sources(field)
        with QtCore.QSignalBlocker(self.start_from):
            self.start_from.clear()
            self.start_from.addItem("从 S0 新建训练", None)
            for s in options:
                if s["mode"] == "resume":
                    label = (
                        f"已完成 {s['completed']} 抓，从第 {s['completed'] + 1} 抓继续"
                        if s["completed"] < s["total"]
                        else (
                            "完成末组更新"
                            if s["completed"] - s["through"] == GROUP
                            else f"已完成 {s['completed']} 抓，可追加"
                        )
                    )
                    text = f"断点续训　{s['version']}　{label}"
                else:
                    text = f"从权重新建　{s['version']}　重新设置训练计划"
                self.start_from.addItem(text + "　·　" + s["source"], s)
            self.start_from.setCurrentIndex(0)
        self.selection = None
        self.editable_plan()
        self.render()
        if options:
            self.status.setText("已找到历史训练记录。可在「训练起点」选择断点续训或从权重新建。")

    def choose_start(self):
        self.selection = self.start_from.currentData()
        self.editable_plan()
        if not self.selection:
            self.render()
            self.status.setText("新批从 S0 开始，尚未连接设备。")
            return
        path = self.desktop / "outputs/fv05_v3/field" / self.selection["source"] / "grant.json"
        self.load_settings(path)

    def restore_last(self):
        """Read only the settings of the last locally launched batch. Never reuse a grant."""
        if self.worker.state() != QtCore.QProcess.ProcessState.NotRunning:
            return
        field = self.desktop / "outputs/fv05_v3/field"
        source = max(field.glob("*/grant.json"), key=lambda path: path.parent.name, default=None)
        if source is None:
            self.status.setText("没有找到已现场启动的训练批次。")
            return
        self.start_from.setCurrentIndex(0)
        self.load_settings(source)

    def load_settings(self, source):
        try:
            raw = source.with_name("lock.json").read_bytes()
            lock = json.loads(raw)
            if (
                lock.get("study") != CONTINUOUS
                or hashlib.sha256(raw).hexdigest() != json.loads(source.read_bytes())["lock"]
            ):
                raise ValueError("上次计划与记录不一致")
            plan = replace(Program(**lock["program"]), base_epoch=self.selected_epoch())
            settings = lock["configs"][plan.route]
            probes = plan.bursts
            choices = {
                self.route: plan.route,
                self.first: plan.first,
                self.second: plan.second,
                self.mode: "random" if plan.random else "fixed",
                self.probe1: plan.probe1,
                self.probe2: plan.probe2,
                self.probe_mode: "single"
                if not probes
                else "coverage"
                if "coverage_pct" in probes
                else "bursts",
                self.scope: settings["scope"],
            }
            if not probes:
                choices[self.width] = lock["template"]["half_width"]
            edits = {self.total: plan.total, self.starts: plan.starts_deg or [-DEFAULT_START_DEG]}
            motion = lock.get("return_motion", {})
            edits[self.return_travel] = motion.get("max_travel_deg", MAX_RETURN_DEG)
            edits[self.return_timeout] = motion.get("max_seconds", DEFAULT_RETURN_TIMEOUT_S)
            done = (self.selection or {}).get("completed", 0)
            if done and plan.starts_deg and len(plan.starts_deg) > 1:
                edits[self.starts] = plan.starts_deg[done:] or plan.starts_deg[-1:]
            if plan.random:
                edits.update({self.random_fields[k]: v for k, v in plan.random.items()})
                edits[self.random_fields["stages"]] = len(plan.dwell_s)
            if probes:
                edits.update({self.burst_fields[k]: v for k, v in probes.items()})
                edits[self.burst_fields["budget_deg"]] = probes.get("budget_deg", MAX_DEG)
            for k, edit in self.edits.items():
                if k == plan.route + "_steady":
                    edits[edit] = settings["steady"]
                elif k in settings:
                    edits[edit] = settings[k]
            indices = {w: w.findData(v) for w, v in choices.items()}
            if min(indices.values()) < 0:
                raise ValueError("上次参数不适用于当前版本")
            for w, index in indices.items():
                with QtCore.QSignalBlocker(w):
                    w.setCurrentIndex(index)
            for w, value in edits.items():
                if w in self.burst_fields.values() and isinstance(value, list) and len(set(value)) == 1:
                    value = value[0]
                with QtCore.QSignalBlocker(w):
                    w.setText(",".join(map(str, value)) if isinstance(value, list) else str(value))
            self.render()
            self.group.setValue(1 + (self.selection or {}).get("completed", 0) // GROUP)
            self.render()
            restored = self.program(loading_source=True)
            if replace(restored, starts_deg=None) != replace(plan, starts_deg=None) or any(
                restored.start_at(i) != plan.start_at(i) for i in range(done + 1, plan.total + 1)
            ):
                raise ValueError("排程未能完整恢复，请核对各项数值")
        except (OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
            self.start_from.setCurrentIndex(0)
            self.status.setText(f"载入失败。{exc}")
            return
        self.tabs.setCurrentIndex(0)
        self.status.setText(f"已载入 {source.parent.name} 的参数和种子。新批从 S0 开始，尚未连接设备。")
        if self.selection:
            if self.selection["mode"] == "resume":
                self.status.setText(
                    f"保留 {self.selection['version']}、优化器与经验。已完成 {done} 抓，可修改抓取计划、探针和训练参数。"
                    + resume_warning(source.parent, done + 1)
                )
            else:
                self.status.setText("已选择历史权重，可修改新批计划。经验和优化器将重新初始化。")

    def settings(self, program):
        """Only route-relevant controls enter the prepared optimizer configuration."""
        settings = parse_settings(
            {
                **{
                    k: w.text() if w.isEnabledTo(self.params) else FIELDS[k][1] for k, w in self.edits.items()
                },
                "scope": self.scope.currentData(),
                "half_width": self.width.currentData(),
                "program": asdict(program),
            }
        )

        settings["return_motion"] = self.return_settings()
        if self.selection:
            if program.route != self.selection["route"]:
                raise ValueError("所选起始权重与训练方法不一致，请另选权重。")
            settings["selection"] = dict(self.selection)
        return settings

    def prepare(self):
        if self.worker.state() != QtCore.QProcess.ProcessState.NotRunning:
            return
        try:
            self.available = shutil.disk_usage(self.desktop).free
            program = self.program()
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))
            # Keep the operator on the probe page if just the per-stage parameters failed.
            self.tabs.setCurrentIndex(0)
            if self.probe_mode.currentData() != "single" and isinstance(exc, ValueError):
                try:
                    self.program(include_bursts=False)
                except ValueError:
                    return
                self.tabs.setCurrentIndex(1)
            return
        try:
            settings = self.settings(program)
        except ValueError as exc:
            self.status.setText(str(exc))
            self.tabs.setCurrentIndex(2)
            return
        self.site = (
            self.desktop / "outputs/fv05_v3/field" / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
        )
        self.pending = b""
        self.started = self.stopped = False
        self.token = None
        self.prepared = settings
        self.log.setPlainText(str(self.site))
        self.log.appendPlainText(self.confirmation.text())
        self.log.appendPlainText(
            f"策略学习率 {settings['actor_lr']:g}，批量 {settings['batch']}，训练种子 {settings['seed']}。"
            + (
                f"Q 与温度学习率 {settings['q_lr']:g}，每条转移 Q 更新 {settings['q_ratio']:g}，"
                f"每 {settings['actor_interval']} 个 Q 步更新策略。"
                if program.route == "A"
                else f"RWR 更新 {settings['r_steps']} 步。"
            )
        )
        self.status.setText("仅检查本地文件与模拟回开，尚未连接设备…")
        self.plan_controls.setEnabled(False)
        self.source_bar.setEnabled(False)
        self.probe_controls.setEnabled(False)
        self.params.setEnabled(False)
        self.proof.setEnabled(False)
        self.prepare_button.setEnabled(False)
        self.restore_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.files.setEnabled(False)
        self.tabs.setCurrentIndex(3)
        self.worker.start(
            sys.executable,
            [
                "-u",
                str(Path(__file__).with_name("fv05_pilot_entry.py")),
                "--desktop",
                str(self.desktop),
                "--site",
                str(self.site),
                "--settings",
                json.dumps(settings, separators=(",", ":")),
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
                    and text.startswith(("第 ", "已完成 ", "正在", "已更新 ", "SAC ", "RWR ", "A 路", "R 路"))
                ):
                    self.status.setText(text)

    def enable(self):
        ok = (
            self.token
            and not self.stopped
            and not self.started
            and self.person.text().strip()
            and self.history.text().strip()
            and all(
                w.isChecked()
                for k, w in self.boxes.items()
                if k != "range_confirmed" or self.mode.currentData() == "random"
            )
        )
        self.launch.setEnabled(bool(ok))

    def start(self):
        self.enable()
        if not self.launch.isEnabled():
            return
        try:
            if self.settings(self.program()) != self.prepared:
                raise ValueError("计划或参数已变化")
        except ValueError as exc:
            self.stop("准备后参数变化")
            self.log.appendPlainText(f"本批未启动，请重新准备。{exc}")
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
            "study": CONTINUOUS,
            "lock": checksum,
            "when": time.perf_counter_ns(),
            "operator": self.person.text().strip(),
            "history": self.history.text().strip(),
            "first_position": self.boxes["return"].isChecked(),
            "start_sha256": (self.selection or {}).get("sha256"),
            "return_stroke_deg": self.prepared["return_motion"]["max_travel_deg"],
            "return_motion": self.prepared["return_motion"],
            **{k: w.isChecked() for k, w in self.boxes.items()},
        }
        if self.prepared["program"]["bursts"]:
            decision["bursts_confirmed"] = self.boxes["training"].isChecked()
        payload = (json.dumps(decision) + "\n").encode()
        if self.worker.write(payload) != len(payload):
            self.stop("启动指令未完整写入")

    def stop(self, reason="窗口请求停止"):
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
        try:
            if self.site.is_dir():
                with (self.site / "stop-ui.json").open("x", encoding="utf8") as stream:
                    json.dump({"reason": reason, "when": time.perf_counter_ns()}, stream, ensure_ascii=False)
        except OSError as exc:
            if not isinstance(exc, FileExistsError):
                self.log.appendPlainText(str(exc))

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
                try:
                    result = json.loads((self.site / "summary.json").read_bytes())
                    updates = result["updates"]
                    plan = self.program()
                    if (
                        result["study"] != CONTINUOUS
                        or result["evidence"] != "physical"
                        or result["program"] != asdict(plan)
                        or result["unloaded"] != plan.total
                        or len(updates)
                        != plan.total // GROUP
                        - (
                            (self.selection or {}).get("through", 0) // GROUP
                            if (self.selection or {}).get("mode") == "resume"
                            else 0
                        )
                        or result["last_used"] != plan.slot(plan.total).version
                    ):
                        raise ValueError("本批汇总与计划不一致")
                    msg = (
                        f"本批完成并回开 {result['unloaded']} 抓，更新 {len(updates)} 次。"
                        f"最后一抓使用 {result['last_used']}。"
                    )
                    if updates:
                        msg += f"最新保存 {result['last_version']}。"
                except (OSError, ValueError, KeyError, TypeError):
                    msg = "汇总文件无法核实。请查看本批日志并在现场确认设备状态。"
            else:
                msg = "本批已中断，程序已退出。设备状态及卸载未确认，请现场核实。"
                try:
                    fault = json.loads((self.site / "fault.json").read_bytes())
                    detail = str(fault["error"])
                    source = self.site / "stop-source.json"
                    if source.exists():
                        reason = json.loads(source.read_bytes())["reason"]
                        detail = {
                            "stop_command": "收到窗口停止指令",
                            "channel_closed": "现场窗口连接已断开",
                            "channel_error": "现场窗口通信异常",
                        }.get(reason, detail)
                    request = self.site / "stop-ui.json"
                    if request.exists():
                        detail = str(json.loads(request.read_bytes())["reason"])
                    msg += f"  {detail[:180]}"
                except (OSError, KeyError, ValueError, TypeError):
                    pass
        else:
            msg = "准备已取消，未连接设备。" if self.stopped else "准备未通过，未连接设备。请查看日志。"
        self.ready_state(msg)
        if self.started and not self.closing:
            self.refresh_sources()
            self.status.setText(msg)
        if self.started and self.probe_mode.currentData() != "single" and not self.closing:
            self.reroll_bursts()
        if (
            self.started
            and self.mode.currentData() == "random"
            and not self.fixed_seed.isChecked()
            and not self.closing
        ):
            self.reroll()
            self.log.appendPlainText("已为下一批生成新种子。上一批的种子和参数保存在本批目录。")
        if self.closing:
            QtCore.QTimer.singleShot(0, self.close)

    def parent_requested(self, command):
        if command == "CLOSE":
            self.stop("主工作台关闭或连接断开")
            self.close()
        else:
            self.stop("主工作台请求停止")

    def closeEvent(self, event):  # noqa: N802
        if self.worker.state() != QtCore.QProcess.ProcessState.NotRunning:
            self.closing = True
            if not self.stopped:
                self.stop("关闭现场窗口")
            event.ignore()
        else:
            event.accept()


def watch_parent(panel):
    """The capture UI owns this pipe. Losing that UI also stops the entire batch."""
    pending = b""
    try:
        while data := supervisor_read(256):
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
