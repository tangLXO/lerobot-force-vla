"""Foreground, local-only human controls. No transport or movement on launch."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
import traceback
from contextlib import suppress

from fv04_approach import StopChannel
from fv04_regrasp import exclusive
from fv05_v3b_screen import click_record, cycle, next_item, observed, summarize

from lerobot.force_rl.fv05_v3b.common import save

DARK = "#132e40"
GREEN = "#00685e"
RED = "#a02223"


class Panel:
    def __init__(self, win, base, lock):
        self.win, self.base, self.lock = win, base, lock
        self.active = None
        self.abort = threading.Event()
        self.mutex = threading.Lock()
        self.events = queue.Queue()
        self.busy = self.finished = False
        self.item = next_item(base, lock)
        if not self.item or self.item["number"] != 1 or (base / "onsite.json").exists():
            raise ValueError("No unattended restart or reuse")
        win.title("FV05 v3b  ·  24 抓现场筛选  ·  静臂单轴")
        win.configure(bg="#eef4f5")
        win.geometry("850x692")
        win.minsize(790, 655)
        win.protocol("WM_DELETE_WINDOW", self.close)
        win.bind("<Escape>", lambda _: self.stop())
        top = tk.Frame(win, bg=DARK, padx=20, pady=13)
        top.pack(fill="x")

        def label(parent, fg, size, bold=False, bg="white", **kw):
            obj = tk.Label(
                parent,
                fg=fg,
                bg=bg,
                font=("Microsoft YaHei UI", size, "bold" if bold else "normal"),
                anchor="w",
                justify="left",
                **kw,
            )
            obj.pack(fill="x", pady=3)
            return obj

        self.header = label(top, "#9de2d7", 11, True, DARK)
        self.name = label(top, "white", 19, True, DARK)
        bottom = tk.Frame(win, bg="#eef4f5", padx=18, pady=9)
        bottom.pack(side="bottom", fill="x")
        self.stopper = tk.Button(
            bottom,
            text="立即停止本批   ·   Esc",
            bg=RED,
            fg="white",
            font=("Microsoft YaHei UI", 14, "bold"),
            relief="flat",
            command=self.stop,
            takefocus=False,
        )
        self.stopper.pack(fill="x", ipady=5)
        label(
            bottom,
            RED,
            10,
            True,
            "#eef4f5",
            text="异常立即使用现场急停。软件停止需要时间，停后可能仍夹持。禁止直接重启或用手取瓶。",
        )
        main = tk.Frame(win, bg="white", padx=16, pady=10)
        main.pack(fill="both", expand=True, padx=18, pady=(10, 0))
        self.status = label(main, GREEN, 15, True)
        self.reason = label(main, DARK, 11, wraplength=743)
        self.message = label(main, DARK, 10, True, wraplength=743)
        self.message.config(
            text="仅第七轴。确认后执行一次抓取，接触后保持 5 秒。仅正常停机并确认失能才向外回开一次。\n回开到 −255°，速度 20°/秒，上限 50°、3.5 秒。启动后至核实失能、空载期间不得触碰。"
        )
        self.checks = []
        for line in (
            "已独立重摆提示的物体，抓点和朝向正确，夹爪与瓶身有间隙",
            "瓶子完好密封、软垫独立承托稳固，手和其他物品已离开夹点",
            "机械臂静止，其他程序未连接设备，现场有人监护且急停可用",
        ):
            v = tk.BooleanVar(win, False)
            c = tk.Checkbutton(
                main,
                variable=v,
                text=line,
                command=self.enable,
                anchor="w",
                font=("Microsoft YaHei UI", 11),
                fg=DARK,
                bg="white",
                activebackground="white",
                takefocus=False,
            )
            c.pack(fill="x", pady=2)
            self.checks.append((v, c))
        self.go = tk.Button(
            main,
            command=self.advance,
            bg=GREEN,
            fg="white",
            disabledforeground="#c3d9d9",
            font=("Microsoft YaHei UI", 13, "bold"),
            takefocus=False,
            relief="flat",
        )
        self.go.pack(fill="x", ipady=5, pady=8)
        self.history = label(main, DARK, 10, wraplength=744)
        self.history.config(text="本批只做冻结评价。任何滑移、变形、漏水、失触或人工干预均立即停止。")
        self.show_row()
        self.win.after(80, self.poll)

    def set(self, stage, msg):
        self.status.config(text=stage, fg=RED if self.abort.is_set() else GREEN)
        self.reason.config(text=msg)
        save(
            self.base / "panel.json",
            {"stage": stage, "message": msg, "number": self.item["number"], "busy": self.busy},
        )

    def show_row(self):
        self.awaiting = False
        n = self.item["number"]
        p = self.item
        self.header.config(
            text=f"FV05    /    S0  ×  v3b                 第 {n:02} / 24 抓       ·       已完成 {n - 1}"
        )
        desc = "A    原瓶 · 瓶身原抓点" if p["slot"] == "A" else "B    装水扁瓶 · 两宽面相对"
        self.name.config(text=f"{desc}      /      {p['target_N']:g} N      /      {p['method']}")
        for v, c in self.checks:
            v.set(False)
            c.config(state="normal")
        self.go.config(text="确认上述现场条件，启动本抓并在正常结束后回开", state="disabled")
        self.set(
            "等待独立重摆和现场确认", "同一瓶也须重新摆放。请保持抓点、朝向和水量一致。逐项确认后再启动。"
        )

    def enable(self):
        if not self.busy and not self.awaiting and not self.abort.is_set():
            self.go.config(state="normal" if all(v.get() for v, _ in self.checks) else "disabled")

    def channel(self, site):
        with self.mutex:
            if self.abort.is_set():
                raise RuntimeError("本批已停止")
            self.active = StopChannel(site / "STOP", batch_stop=self.base / "STOP")
            self.active.abort = self.abort
            return self.active

    def notify(self, stage, msg):
        self.events.put(
            ("progress", {"read": "独立读回", "active": "回开中", "post": "核对回开"}.get(stage, stage), msg)
        )

    def advance(self):
        if self.abort.is_set() or self.busy or self.finished:
            return
        if self.awaiting:
            self.go.config(state="disabled")
            self.awaiting = False
            try:
                progress = observed(self.base, self.item)
                following = next_item(self.base, self.lock)
                if not following:
                    self.finished = True
                    exclusive(self.base / "finished.json", progress)
                    self.set("已完成 24 抓，末次卸载已核实", "本批已结束。无需再摆放，可关闭本窗口。")
                    self.go.config(text="已结束", state="disabled")
                    self.stopper.config(text="关闭窗口", command=self.close, bg=DARK)
                    return
                self.item = following
                self.show_row()
            except BaseException as exc:
                self.fail(str(exc))
            return
        if not all(v.get() for v, _ in self.checks):
            return
        self.busy = True
        self.go.config(state="disabled", text="本抓执行中，请远离夹点")
        for _, c in self.checks:
            c.config(state="disabled")
        self.set("冻结本次操作", "正在核对本抓、模型与回开范围。请勿触碰。")
        try:
            click = click_record(self.base, self.item)
            threading.Thread(target=self.worker, args=(click,), daemon=False).start()
        except BaseException as exc:
            self.busy = False
            self.fail(str(exc))

    def worker(self, click):
        try:
            metrics = cycle(self.base, self.lock, click, self.channel, self.notify)
            self.events.put(("done", metrics))
        except BaseException as exc:
            self.abort.set()
            with suppress(Exception):
                (self.base / "STOP").touch()
                save(
                    self.base / "fault.json",
                    {"number": click["item"]["number"], "error": repr(exc), "trace": traceback.format_exc()},
                )
                summarize(self.base)
            self.events.put(("failed", repr(exc)))

    def fail(self, msg):
        self.abort.set()
        (self.base / "STOP").touch(exist_ok=True)
        self.go.config(text="本批停止，不会重试", state="disabled")
        for _, c in self.checks:
            c.config(state="disabled")
        self.set(
            "已停止流程，请在现场核查设备", "驱动失能和卸载需分别核实。保持承托，按现场规程处置。" + msg[:220]
        )

    def stop(self):
        if self.finished:
            return
        self.abort.set()
        with self.mutex:
            if self.active is not None:
                self.active.request_local_stop()
        (self.base / "STOP").touch(exist_ok=True)
        self.go.config(text="停止已锁定", state="disabled")
        self.set("已请求停止，禁止直接重启", "请核实电机失能及实际夹持状态。停止请求本身不代表已卸载。")

    def close(self):
        if not self.finished:
            self.stop()
        if not self.busy:
            self.win.destroy()

    def poll(self):
        if not self.finished and not self.abort.is_set() and (self.base / "STOP").exists():
            self.stop()
        while not self.events.empty():
            event, *data = self.events.get_nowait()
            if event == "progress" and not self.abort.is_set():
                self.set(*data)
            if event in ("done", "failed"):
                self.busy = False
                if event == "failed" or self.abort.is_set():
                    self.fail(str(data[0]))
                    continue
                m = data[0]
                self.awaiting = True
                t = "未确认" if m["t10_ms"] is None else f"{m['t10_ms']:.1f} ms"
                err = "缺测" if m["late_mae_N"] is None else f"{m['late_mae_N']:.4f} N"
                self.history.config(
                    text=f"上次  T10 {t}   ·   末两秒 MAE {err}   ·   过冲 {m['overshoot_N']:.3f} N"
                )
                self.set(
                    "已核实回开、失能与双指空载",
                    f"实角 {m['open_deg']:.2f}°，空载均力 {m['unloaded_N']:.3f} N。请确认瓶子稳固、无滑移或干预。有异常请停止。",
                )
                self.go.config(state="normal", text="确认本抓正常、无干预且已卸载，查看下一项")
        self.win.after(80, self.poll)


def display(base, lock):
    win = tk.Tk()
    panel = Panel(win, base, lock)
    win.lift()
    win.attributes("-topmost", True)
    win.after(2000, lambda: win.attributes("-topmost", False))
    try:
        win.mainloop()
    finally:
        if not panel.finished:
            panel.abort.set()
            with panel.mutex:
                if panel.active is not None:
                    panel.active.request_local_stop()
            (base / "STOP").touch(exist_ok=True)
