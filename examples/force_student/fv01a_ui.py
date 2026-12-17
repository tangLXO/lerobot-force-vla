"""Attended 01-A panel. Enter via fv04_teacher_entry to keep Windows sensor workers light."""

from __future__ import annotations

import argparse
import json
import queue
import tkinter as tk
import traceback
from tkinter import ttk

from fv01a_capture import SETTINGS, plan_batch
from fv04_regrasp_ui import GOLD, INK, PALE, RED, SLATE, TEAL, WHITE, Station


class Panel(Station):
    """Use the station's widgets, background worker and foreground stop controls."""

    def __init__(self, win, physical):
        self.tk, self.win, self.physical = tk, win, physical
        self.events = queue.Queue()
        self.capture = None
        self.busy = self.halt = False
        self.stage = "edit"
        self.mode = "B601 真机" if physical else "假设备 · 不连接硬件"
        win.title("Force-VLA    |    01-A    ·    " + self.mode)
        win.configure(bg=PALE)
        win.resizable(False, False)
        win.protocol("WM_DELETE_WINDOW", self.close)
        win.report_callback_exception = self.callback_failed
        win.bind("<Escape>", lambda _: self.stop())
        self.label(
            win,
            "01-A    静臂夹爪示范     /     " + self.mode,
            15,
            RED if physical else TEAL,
            bold=True,
            bg=PALE,
        ).pack(fill="x", padx=22, pady=10)
        form = tk.Frame(win, bg=WHITE, padx=14, pady=8)
        form.pack(fill="x", padx=20)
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
            option.grid(row=4, column=col)
            self.controls.append(option)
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
            win, "开位 −252° ±1°   ·   接触后 3 秒   ·   50 Hz / 400 Hz", 10, SLATE, bg=PALE
        )
        self.detail.pack(fill="x", padx=22)
        self.checks = []
        if physical:
            for text in (
                "物体完好，当前摆位和承托牢固，已核实所列力区、增益与回开行程适用",
                "六轴静止，夹爪空载且留有间隙，手已远离夹点，全程有人值守急停",
                "允许按所选模式只读核验、单轴接近控力、正常结束后回开并核验卸载",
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
            self.show("请编辑参数并重新生成计划", "旧计划保留，不再执行。")
            return
        try:
            data = {k: v.get().strip() for k, v in self.fields.items()}
            data["count"] = int(data["count"])
            for key in ("kp", "ki", "low", "high"):
                data[key] = float(data[key])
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
        self.show("请核对本批计划与现场条件", str(self.capture.base))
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
