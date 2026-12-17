"""Attended 01-A panel. Enter via fv04_teacher_entry to keep Windows sensor workers light."""

from __future__ import annotations

import argparse
import json
import queue
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, ttk

from fv01a_capture import SETTINGS, plan_batch
from fv04_regrasp_ui import GOLD, INK, PALE, RED, SLATE, TEAL, WHITE, Station

from lerobot.force_control.tuning import FIELD_PAGES, FIELDS, OPTIONAL_GROUPS, read_settings
from lerobot.force_student.fv01a import FIXED_FIELDS, TUNABLE
from lerobot.force_student.fv04_station import RETURN_LIMITS


class Panel(Station):
    """Use the station's widgets, background worker and foreground stop controls."""

    def __init__(self, win, physical):
        self.tk, self.win, self.physical = tk, win, physical
        self.events = queue.Queue()
        self.capture = None
        self.busy = self.halt = False
        self.stage = "edit"
        self.mode = "B601 真机" if physical else "假设备 · 不连接硬件"
        win.title("Force-VLA    |    01-A    ·    首抓自动定位    ·    " + self.mode)
        win.configure(bg=PALE)
        win.resizable(False, False)
        win.protocol("WM_DELETE_WINDOW", self.close)
        win.report_callback_exception = self.callback_failed
        win.bind("<Escape>", lambda _: self.stop())
        self.label(
            win,
            "01-A    静臂夹爪示范    ·    首抓自动定位     /     " + self.mode,
            15,
            RED if physical else TEAL,
            bold=True,
            bg=PALE,
        ).pack(fill="x", padx=22, pady=10)
        values, enabled, _ = read_settings(SETTINGS)
        self.tabs = ttk.Notebook(win)
        self.tabs.pack(fill="x", padx=20)
        self.pages = {}
        for key, caption in (
            ("batch", "采集与开位"),
            ("control", "夹爪 I-P"),
            ("limits", "运动限制与保护"),
            ("device", "FORCE_POS 与控制时序"),
        ):
            frame = self.pages[key] = tk.Frame(self.tabs, bg=WHITE, padx=14, pady=8)
            self.tabs.add(frame, text="   " + caption + "   ")
        form = self.pages["batch"]
        self.fields = {}
        self.controls = []
        for i, (name, title, default) in enumerate(
            (
                ("dataset", "数据集", ""),
                ("object_name", "物体", ""),
                ("placement", "摆位编号", ""),
                ("count", "计划抓数", ""),
                ("kp", "Kp (°/N)", ""),
                ("ki", "Ki (°/N/s)", ""),
                ("low", "最小均力 (N)", "1.0"),
                ("high", "最大均力 (N)", "8.0"),
                ("open_deg", "起始及回开角度 (°)", str(RETURN_LIMITS["goal_deg"])),
                ("return_speed", "回开速度 (°/s)", str(RETURN_LIMITS["speed_deg_s"])),
                ("approach", "接近速度 (°/s)", values["gripper_follow_speed_deg_s"]),
                ("hold_s", "接触后控力 (s)", "3"),
                ("interval_s", "连续抓间隔 (s)", "1"),
                ("seed", "种子（空则随机）", ""),
            )
        ):
            r, c = divmod(i, 2)
            self.label(form, title, 11, INK).grid(row=r, column=c * 2, sticky="w", pady=4)
            field = ttk.Entry(form, width=18, font=("Microsoft YaHei UI", -15))
            field.insert(0, default)
            field.grid(row=r, column=c * 2 + 1, padx=(6, 12))
            self.fields[name] = field
            self.controls.append(field)
        self.continuous = tk.BooleanVar(value=False)
        for col, mode in enumerate(("单次（每抓确认）", "连续采集"), 2):
            option = tk.Radiobutton(
                form, text=mode, variable=self.continuous, value=bool(col - 2), bg=WHITE, fg=INK
            )
            option.grid(row=7, column=col - 2, sticky="w")
            self.controls.append(option)
        for col, caption, cmd in ((2, "填入原 Kp、Ki", self.load_gains), (3, "导入 I-P 参数…", self.load_ip)):
            button = ttk.Button(form, text=caption, command=cmd)
            button.grid(row=7, column=col, pady=5)
            self.controls.append(button)
        self.label(
            form, "开位填 250 或 −250 均表示 −250°。首抓空载自动定位，已在 ±1° 内跳过移动。", 10, SLATE
        ).grid(row=8, column=0, columnspan=4, sticky="w")
        self.ip_fields = {
            "gripper_follow_speed_deg_s": self.fields["approach"],
            "kp_deg_per_N": self.fields["kp"],
            "ki_deg_per_N_s": self.fields["ki"],
        }
        self.toggles = {k: tk.BooleanVar(value=enabled[k]) for k in OPTIONAL_GROUPS}
        self.group_fields = {}
        self.build_tuning(values)
        self.plan = self.button(win, "生成并保存目标力列表", SLATE, self.preview_plan)
        self.plan.pack(fill="x", padx=20, pady=6)
        self.preview = tk.Text(
            win, height=3, width=65, wrap="word", font=("Microsoft YaHei UI", -15), fg=INK, state="disabled"
        )
        self.preview.pack(fill="x", padx=20)
        self.message = self.label(
            win, "按左右指平均力设置目标。更换物体或重摆时请更换摆位编号。", 11, TEAL, bg=PALE, bold=True
        )
        self.message.pack(fill="x", padx=22, pady=(7, 2))
        self.detail = self.label(
            win, "首抓定位 20°/s   ·   定位及回开上限 26° / 2 秒   ·   50 Hz / 400 Hz", 10, SLATE, bg=PALE
        )
        self.detail.pack(fill="x", padx=22)
        self.checks = []
        if physical:
            for text in (
                "物体完好，当前摆位和承托牢固，已核实所列力区、增益与回开行程适用",
                "六轴静止，夹爪空载且留有间隙，手已远离夹点，全程有人值守急停",
                "允许首抓空载张开或收拢至设定开位，核实后单轴采集，正常结束回开并核验卸载",
            ):
                v = tk.BooleanVar()
                b = tk.Checkbutton(
                    win,
                    text=text,
                    variable=v,
                    command=self.selection,
                    bg=PALE,
                    fg=INK,
                    anchor="w",
                    font=("Microsoft YaHei UI", -14),
                )
                b.pack(fill="x", padx=20)
                self.checks.append((v, b))
        self.primary = self.button(win, "开始采集", TEAL, self.trigger)
        self.primary.pack(fill="x", padx=20, pady=5)
        self.cancel = self.button(win, "停止本批   ·   Esc", RED, self.stop)
        self.cancel.pack(fill="x", padx=20)
        self.label(
            win, "异常立即使用现场急停。软件停止后仍可能夹持，保持承托并按现场规程核实。", 10, RED, bg=PALE
        ).pack(fill="x", padx=22, pady=7)
        self.boxes(False)
        self.primary.config(state="disabled")
        win.after(60, self.process)

    def build_tuning(self, values):
        tips = {
            "control": "Kp、Ki、接近速度在采集页设置。退出放松参数随配置保存，正常回开使用采集页的开位和速度。",
            "limits": "原工位保护保留，灰色项固定。允许范围需包含回开时的 0 N。只读启动参考仅供原调参器使用。",
            "device": "仅控制 ID 7。控制频率固定 50 Hz，双指采样固定 400 Hz。参数生成计划后锁定。",
        }
        for section, tip in tips.items():
            page = self.pages[section]
            title = self.label(page, tip, 10, SLATE)
            title.config(wraplength=762)
            title.grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 6))
            specs = [
                f
                for f in FIELDS
                if f[0] == section and FIELD_PAGES[f[1]] == "gripper" and f[1] not in self.ip_fields
            ]
            for i, (_, key, label, _, _, _, group) in enumerate(specs):
                column, row = divmod(i, (len(specs) + 1) // 2)
                label = {
                    "target_N": "文件目标均力 (N，按下方按钮采用)",
                    "position_target_deg": "文件定位角度 (°，按下方按钮采用)",
                    "position_speed_deg_s": "文件定位速度 (°/s，按下方按钮采用)",
                    "setpoint_gain_deg_per_N": "目标变化增益 (°/N，本抓目标固定)",
                }.get(key, label)
                text = self.label(page, label, 10, INK)
                text.config(wraplength=258)
                text.grid(row=row + 1, column=column * 2, sticky="w", pady=3)
                field = ttk.Entry(page, width=12, font=("Microsoft YaHei UI", -15))
                field.insert(0, values[key])
                field.grid(row=row + 1, column=column * 2 + 1, padx=(4, 12))
                self.ip_fields[key] = field
                if key in FIXED_FIELDS:
                    field.config(state="readonly")
                else:
                    self.controls.append(field)
                if group:
                    self.group_fields[field] = group
            groups = list(dict.fromkeys(f[-1] for f in specs if f[-1]))
            for i, key in enumerate(groups):
                box = ttk.Checkbutton(
                    page, text=OPTIONAL_GROUPS[key][0], variable=self.toggles[key], command=self.optional
                )
                box.grid(row=12 + i // 2, column=2 * (i % 2), columnspan=2, sticky="w", pady=3)
                if key == "soft_limits":
                    box.config(state="disabled")
                else:
                    self.controls.append(box)
        for i, (label, bindings) in enumerate(
            (
                ("用目标均力填写上下限", {"low": "target_N", "high": "target_N"}),
                (
                    "用定位值填写开位和速度",
                    {"open_deg": "position_target_deg", "return_speed": "position_speed_deg_s"},
                ),
            )
        ):
            button = ttk.Button(
                self.pages["control"], text=label, command=lambda b=bindings: self.use_values(b)
            )
            button.grid(row=14, column=2 * i, columnspan=2, pady=7)
            self.controls.append(button)
        self.optional()

    def optional(self):
        for field, key in self.group_fields.items():
            field.config(state="normal" if self.toggles[key].get() else "disabled")

    @staticmethod
    def fill(field, value):
        field.config(state="normal")
        field.delete(0, "end")
        field.insert(0, value)

    def use_values(self, bindings):
        for dest, src in bindings.items():
            self.fill(self.fields[dest], self.ip_fields[src].get())
        self.tabs.select(0)

    def load_gains(self):
        values, _, _ = read_settings(SETTINGS)
        for key in ("kp_deg_per_N", "ki_deg_per_N_s"):
            self.fill(self.ip_fields[key], values[key])

    def load_ip(self):
        path = filedialog.askopenfilename(
            parent=self.win,
            title="导入夹爪 I-P 参数",
            initialdir=SETTINGS.parent,
            filetypes=[("I-P 参数", "*.json")],
        )
        if not path:
            return
        try:
            values, enabled, _ = read_settings(Path(path))
            if not enabled["soft_limits"]:
                raise ValueError("01-A 要求保留夹爪工作范围")
            for k, field in self.ip_fields.items():
                if k not in FIXED_FIELDS:
                    self.fill(field, values[k])
            for k, switch in self.toggles.items():
                switch.set(enabled[k])
            self.optional()
            self.show(
                "已导入夹爪参数，请核对后生成计划",
                "保留当前力区、开位、回开速度及工位固定项。可在夹爪 I-P 页手动采用文件中的目标与定位值。",
            )
        except Exception as exc:
            self.show("无法导入参数", str(exc), RED)

    def preview_plan(self):
        if self.busy:
            return
        if self.stage == "ready":
            self.stage = "edit"
            self.capture = None
            self.boxes(False)
            self.primary.config(state="disabled")
            self.plan.config(text="生成并保存目标力列表")
            for control in self.controls:
                control.config(state="normal")
            self.optional()
            self.preview.config(state="normal")
            self.preview.delete("1.0", "end")
            self.preview.config(state="disabled")
            self.show("请编辑参数并重新生成计划", "旧计划保留，不再执行。")
            return
        try:
            data = {k: v.get().strip() for k, v in self.fields.items()}
            data["count"] = int(data["count"])
            data.pop("approach")
            for key in ("kp", "ki", "low", "high", "open_deg", "return_speed", "hold_s", "interval_s"):
                data[key] = float(data[key].replace("−", "-"))
            data["tuning"] = {k: self.ip_fields[k].get().strip() for k in sorted(TUNABLE)}
            data["enabled"] = {k: v.get() for k, v in self.toggles.items()}
            data["seed"] = int(data["seed"]) if data["seed"] else None
            self.capture = plan_batch(
                **data, continuous=self.continuous.get(), physical=self.physical, settings=SETTINGS
            )
        except Exception as exc:
            self.show("请检查必填项、数值和工位配置", str(exc), RED)
            return
        self.events = self.capture.events
        plan = self.capture.batch
        self.fields["seed"].delete(0, "end")
        self.fields["seed"].insert(0, str(plan["seed"]))
        for control in self.controls:
            control.config(state="disabled")
        self.preview.config(state="normal")
        self.preview.delete("1.0", "end")
        self.preview.insert(
            "1.0", "    ".join(f"{row['number']} · {row['target_N']:.1f} N" for row in plan["order"])
        )
        self.preview.config(state="disabled")
        self.plan.config(text="返回编辑参数")
        self.tabs.select(0)
        limits = plan["return_limits"]
        self.show(
            f"首抓定位 {limits['goal_deg']:g}° ±1°（20°/s）   ·   回开 {limits['speed_deg_s']:g}°/s   ·   控力 {plan['hold_s']:g} 秒   ·   间隔 {plan['interval_s']:g} 秒",
            str(self.capture.base),
        )
        self.ready()

    def ready(self):
        self.stage = "ready"
        plan = self.capture.batch
        action = (
            f"连续 {plan['count']} 抓"
            if plan["continuous"]
            else f"第 {self.capture.index + 1}/{plan['count']} 抓"
        )
        self.primary.config(text=self.mode + "    |    开始" + action, bg=GOLD if self.physical else TEAL)
        self.boxes(True)
        self.selection()

    def trigger(self):
        if self.busy or self.stage != "ready" or self.halt or not all(v.get() for v, _ in self.checks):
            return
        self.plan.config(state="disabled")
        self.boxes(False)
        self.stage = "active"

        def work():
            self.capture.collect(confirmed=self.physical)
            self.notify("finished", "")

        self.task(work)

    def callback_failed(self, *args):
        if self.capture and self.busy:
            self.capture.stop()
        traceback.print_exception(*args)

    def stop(self):
        if not self.capture or self.halt or self.stage == "done":
            return
        self.halt = True
        self.capture.stop()
        self.primary.config(state="disabled")
        self.plan.config(state="disabled")
        self.show("已请求停止，禁止续抓", "请保持承托，核实停机状态。", RED)

    def close(self):
        if self.busy:
            self.stop()
        else:
            self.win.destroy()

    def process(self):
        while not self.events.empty():
            kind, text = self.events.get_nowait()
            if kind in ("error", "finished"):
                self.busy = False
                if kind == "error" or self.halt:
                    self.stage = "done"
                    self.show("本批已中止。请检查现场，不能据此认定已卸载。", text, RED)
                elif self.capture.index == self.capture.batch["count"]:
                    self.stage = "done"
                    self.show("本批完成，已核验回开及卸载", str(self.capture.base))
                else:
                    self.ready()
            elif not self.halt:
                self.message.config(text=text)
        self.win.after(60, self.process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", metavar="GRASP", help="只读校验单抓目录")
    modes.add_argument("--b601", action="store_true", help="显示真机界面，仍需本地确认才启动")
    args = parser.parse_args()
    if args.check:
        from fv01a_check import check

        print(json.dumps(check(args.check)[0], indent=2))
        return
    win = tk.Tk()
    panel = Panel(win, args.b601)
    try:
        win.mainloop()
    finally:
        if panel.busy:
            panel.capture.stop()
