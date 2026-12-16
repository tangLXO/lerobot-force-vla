"""Attended desktop trials. A local click holds permission for a single row. No motion on launch."""

from __future__ import annotations

import queue
import threading
import time
import traceback
from contextlib import suppress

from fv04_approach import StopChannel
from fv04_regrasp import (
    checkpoint_batch,
    next_row,
    one_attended,
    operator_record,
    read,
    registered_order,
    report_unload,
    verify_ready,
)
from fv04_unload import local_return_request, return_after_grasp

INK = "#102D38"
SLATE = "#385565"
TEAL = "#00695D"
RED = "#9F261C"
GOLD = "#86480F"
PALE = "#F0F5F6"
WHITE = "#FFFFFF"


class Station:
    def __init__(self, tk, win, desktop, root, frozen, base, *, preview=False):
        self.tk = tk
        self.win = win
        self.preview = preview
        self.base = base
        self.args = (desktop, root, frozen, base)
        self.root = root
        self.events = queue.Queue()
        self.finished = False
        self.busy = False
        self.halt = False
        self.live = None
        self.pending = False
        self.stage = "ready"
        self.item = None
        lock = read(frozen / "lock.json") if (frozen / "lock.json").is_file() else {}
        self.order = registered_order(lock)
        batch = {} if preview else read(base / "onsite.json")
        self.placements = batch.get("placements", [])
        self.limit = len(self.order) if preview else batch["through"]
        self.return_enabled = preview or bool(batch.get("opening_authorization"))
        win.title("Force-VLA   |   04    ·    静臂承托逐次核验" + ("   ·   仅预览" if preview else ""))
        win.geometry(f"680x{min(636, win.winfo_screenheight() - 80)}")
        win.minsize(650, 590)
        win.configure(bg=PALE)
        win.protocol("WM_DELETE_WINDOW", self.close)
        win.bind("<Escape>", lambda e: self.stop())
        self.heading = self.label(win, "", 11, SLATE, bold=True, bg=PALE)
        self.heading.pack(fill="x", padx=27, pady=(15, 7))
        info = tk.Frame(win, bg=WHITE, padx=19, pady=9)
        info.pack(fill="x", padx=22)
        self.name = self.label(info, "", 21, INK, bold=True)
        self.name.pack(fill="x")
        self.goal = self.label(info, "", 12, TEAL, bold=True)
        self.goal.pack(fill="x", pady=(3, 0))
        self.message = self.label(win, "", 13, TEAL, bold=True, bg=PALE)
        self.message.pack(fill="x", padx=26, pady=(9, 6))
        self.detail = self.label(win, "", 11, SLATE, bg=PALE)
        self.detail.pack(fill="x", padx=26, pady=(0, 7))
        self.controls = tk.Frame(win, bg=WHITE, padx=14, pady=8)
        self.controls.pack(fill="x", padx=22)
        self.checks = []
        for description in (
            "本次已独立重摆，瓶身和朝向正确，夹爪空载且与瓶身留有间隙",
            "瓶子完好密封、软垫独立承托牢固，手和其他物品已离开夹点",
            "现场急停有人值守，允许下方这一抓及前后只读检查",
        ):
            state = tk.BooleanVar(value=False)
            box = tk.Checkbutton(
                self.controls,
                text=description,
                variable=state,
                command=self.selection,
                anchor="w",
                font=("Microsoft YaHei UI", -15),
                fg=INK,
                bg=WHITE,
                activebackground=WHITE,
                pady=3,
                takefocus=False,
                wraplength=556,
                justify="left",
            )
            box.pack(fill="x")
            self.checks.append((state, box))
        self.open_button = self.button(
            self.controls, "确认现场正常，单次回开位   ·   −252°", GOLD, self.begin_opening
        )
        self.primary = self.button(win, "", TEAL, self.trigger)
        self.primary.pack(fill="x", padx=22, pady=(10, 6))
        self.cancel = self.button(win, "停止本批  ·  Esc", RED, self.stop)
        self.cancel.pack(fill="x", padx=22, pady=2)
        self.warning = self.label(
            win,
            "异常立即使用现场急停。软件停止需处理时间，不能代替急停。\n停止后仍可能有夹持力。保持承托，按现场规程卸载。",
            10,
            RED,
            bg=PALE,
        )
        self.warning.pack(fill="x", padx=27, pady=(7, 6))
        self.present(self.order[0] if preview else verify_ready(*self.args))
        win.after(80, self.process)

    def label(self, box, text, size, fg, *, bold=False, bg=WHITE):
        return self.tk.Label(
            box,
            text=text,
            bg=bg,
            fg=fg,
            anchor="w",
            justify="left",
            wraplength=565,
            font=("Microsoft YaHei UI", -round(size * 1.38), "bold" if bold else "normal"),
        )

    def button(self, box, text, color, cmd):
        return self.tk.Button(
            box,
            text=text,
            bg=color,
            fg=WHITE,
            activebackground=color,
            activeforeground=WHITE,
            font=("Microsoft YaHei UI", -17, "bold"),
            relief="flat",
            command=cmd,
            pady=9,
            disabledforeground="#C6D2D6",
            takefocus=False,
        )

    def show(self, title, detail, color=TEAL):
        self.message.config(text=title, fg=color)
        self.detail.config(text=detail)

    def boxes(self, enabled):
        for val, box in self.checks:
            val.set(False)
            box.config(state="normal" if enabled else "disabled")

    def present(self, item):
        self.live = None
        self.item = item
        if item is None:
            self.finish("本批已结束，未安排下一次动作。")
            return
        self.stage = "ready"
        print("awaiting local confirmation", item["station"], item["slot"], item["target_N"], flush=True)
        self.presented_ns = time.perf_counter_ns()
        slot = item["slot"]
        self.heading.config(
            text=("离线预览   /   " if self.preview else "FORCE-VLA    04    /    ")
            + f"{item['number']:02d}  /  {self.limit}       ·       第 {item['cycle']} 轮       ·       仅操作夹爪"
        )
        self.name.config(text="A   原瓶 · 瓶身原抓点" if slot == "A" else "B   装水扁瓶 · 两宽面相对")
        title = "静臂独立承托"
        if item["station"].startswith("Q"):
            from lerobot.force_student.fv04_ds42 import DS_ID

            title = f"DS 实录 42 · {DS_ID['sha256'][:8]}" if item["method"] == "DS" else "T 固定 I-P 2/25"
            unit = self.placements[item["number"] - 1]["unit_id"] if self.placements else "预览"
            self.name.config(text=f"{item['station']}   {slot} 瓶   ·   {unit}")
        self.goal.config(text=f"目标均力 {item['target_N']:.0f} N      |      {title}     |     首触起 3 秒")
        self.show(
            "请独立重摆，逐项确认后再启动",
            "同一瓶也须重新摆放。保持相同抓点、朝向和水量。\n变形、滑移、漏水、失接触、承托变化或干预时立即停止。",
        )
        self.boxes(True)
        self.primary.config(text="确认就绪，启动本次核验", state="disabled", bg=TEAL)
        self.cancel.config(text="停止本批   ·   Esc", state="normal")
        self.selection()

    def selection(self):
        if self.stage == "ready" and not self.busy and not self.halt:
            self.primary.config(state="normal" if all(v.get() for v, _ in self.checks) else "disabled")

    def notify(self, kind, value):
        self.events.put((kind, value))

    def task(self, target):
        self.busy = True
        self.primary.config(state="disabled")

        def run():
            try:
                target()
            except BaseException as exc:
                traceback.print_exc()
                self.notify("error", f"{type(exc).__name__}  {exc}"[:200])

        threading.Thread(target=run, name="operator-request", daemon=False).start()

    def trigger(self):
        if self.busy or self.finished or (self.halt and self.stage != "observe"):
            return
        if self.stage == "ready":
            if not all(v.get() for v, _ in self.checks):
                return
            if not self.preview and (self.base / "STOP").exists():
                self.stop()
                return
            self.stage = "busy"
            self.boxes(False)
            self.show("已接受本次确认，准备只读检查", "请远离夹点，保持独立承托。", GOLD)
            self.primary.config(text="核验中，禁止换瓶或触碰", state="disabled")
            if self.preview:
                self.busy = True
                self.win.after(
                    100,
                    lambda: self.notify(
                        "post_result", {"reviewed": True, "disabled": True, "closed": True, "after_N": 2.32}
                    ),
                )
                return
            current = self.item.copy()
            clicked = operator_record(self.base, current)
            if current["station"].startswith("Q"):
                clicked["presented_ns"] = self.presented_ns
            self.live = StopChannel(self.base / current["station"] / "STOP", batch_stop=self.base / "STOP")

            def worker():
                result = one_attended(*self.args, current, clicked, self.notify, self.live)
                self.notify("post_result", result)

            self.task(worker)
        elif self.stage == "observe" and self.pending:
            self.pending = False
            self.advance()

    def advance(self):
        current = self.item.copy()
        if self.halt:
            if not self.preview:
                report_unload(self.base, current, True, True, intervention=False)
            self.finish("卸载已记录，本批已停止。")
            return
        if self.preview:
            self.present(self.order[current["number"]] if current["number"] < self.limit else None)
            return
        self.show("核对本次卸载和控制记录", "核对结束后需要独立重摆并重新勾选，设备不会自动启动。")
        self.stage = "checking"
        self.cancel.config(state="disabled")

        def check():
            ok = report_unload(self.base, current, True, True, intervention=False)
            if not ok:
                self.notify("halt", "本行需要复核，已暂停，不能自动补抓。")
                return
            if current["number"] in (32, 48):
                self.notify("checking", "正在从原件检查控制权、许可、提交与时序")
                checkpoint_batch(self.root, self.base, current["number"])
            self.notify("next", next_row(self.base, self.limit))

        self.task(check)

    def finish(self, message):
        self.finished = True
        self.stage = "finished"
        self.boxes(False)
        self.show(
            message, "没有新的动作。若现场仍受力，请维持承托并遵守现场处置规程。", RED if self.halt else TEAL
        )
        self.primary.config(text="本批已结束", state="disabled")
        self.cancel.config(text="关闭窗口", state="normal", command=self.close, bg=SLATE)

    def request_stop(self):
        self.halt = True
        if not self.preview and self.live is not None:
            self.live.request_local_stop()
        self.open_button.place_forget()
        self.primary.config(state="disabled")
        self.boxes(False)
        if self.preview:
            return
        flags = [self.base / "STOP"]
        if self.item and (self.base / self.item["station"]).is_dir():
            flags.append(self.base / self.item["station"] / "STOP")
        for flag in flags:
            try:
                flag.touch()
            except OSError:
                traceback.print_exc()
                self.warning.config(text="停止记录写入失败！请立即使用现场急停，保持独立承托。")

    def stop(self):
        if self.finished:
            return
        self.request_stop()
        print("stop_requested", self.stage, flush=True)
        if self.busy:
            self.show(
                "已请求停止，请立即核实现场",
                "保持独立承托，请勿触碰。异常立即使用现场急停。等待状态核实。",
                RED,
            )
            return
        if self.pending and not self.preview:
            self.pending = False
            try:
                from tkinter.messagebox import askyesnocancel

                def answer(prompt):
                    return askyesnocancel(
                        "本批已停止   ·   补记观察",
                        prompt + "\n未知请选取消。只作记录，不启动设备。",
                        parent=self.win,
                        default="cancel",
                    )

                normal = answer("从接近至三秒计分结束，瓶身、接触和承托是否正常？")
                intervention = answer("从接近至三秒计分结束，是否有人介入？停后卸载不算。")
                unloaded = answer("停后是否已按现场规程完成卸载？")
                report_unload(
                    self.base,
                    self.item,
                    normal,
                    unloaded,
                    "Operator stopped the series",
                    intervention=intervention,
                )
            except Exception:
                traceback.print_exc()
        self.finish("已停止本批，请按现场规程核实状态。")

    def close(self):
        if self.finished:
            self.win.destroy()
        else:
            self.stop()

    def offer_opening(self, after):
        self.stage = "opening_ready"
        self.pending = True
        self.show(
            ("预览   " if self.preview else "") + f"七轴已核实失能，停后均力 {after:.2f} N",
            "保持独立承托。仅在抓取正常、未介入、双手离开夹点、急停有人值守时点击。\n本次将重新使能夹爪，单独向外回开位。",
            GOLD,
        )
        self.goal.config(text="单独卸载     |     −252° 固定参考     |     20°/s     |     最多 2 秒")
        self.primary.config(text="待回开位并独立复核", state="disabled")
        self.open_button.config(state="normal")
        self.open_button.place(relx=0.5, rely=0.5, relwidth=0.98, relheight=0.98, anchor="center")
        self.cancel.config(text="异常或暂不回开位    ·    停止本批", state="normal")
        with suppress(self.tk.TclError):
            self.win.bell()

    def begin_opening(self):
        if self.stage != "opening_ready" or self.busy or self.halt or self.finished:
            return
        if not self.preview and (self.base / "STOP").exists():
            self.stop()
            return
        self.stage = "opening"
        self.open_button.config(state="disabled")
        self.open_button.place_forget()
        self.primary.config(text="正在核验与回开位，禁止换瓶或触碰", state="disabled")
        self.cancel.config(text="停止本批   ·   Esc", state="normal")
        self.show("准备核验开位条件", "保持独立承托，远离夹点。异常立即用现场急停。", GOLD)
        if self.preview:
            self.busy = True
            self.win.after(100, lambda: self.notify("opened", {"deg": -251.8, "mean_N": 0.002}))
            return
        current = self.item.copy()
        self.live = StopChannel(self.base / current["station"] / "STOP", batch_stop=self.base / "STOP")

        req = local_return_request(self.base, current, read(self.base / "onsite.json"))

        def work():
            result = return_after_grasp(*self.args, current, req, self.notify, self.live)
            self.notify("opened", result)

        self.task(work)

    def opened(self, result):
        self.busy = False
        if self.halt:
            self.finish("回开位期间已请求停止，核实现场后按规程处置。")
            return
        self.stage = "observe"
        self.pending = True
        self.show(
            ("预览   " if self.preview else "")
            + f"七轴已核实失能    ·    实角 {result['deg']:.2f}°    ·    均力 {result['mean_N']:.3f} N",
            "独立读回已核对双指空载。请按现场规程确认已卸载。\n本次完成后仍须重新摆放，下一次需重新确认。",
            TEAL,
        )
        self.primary.config(text="确认已卸载，计分期间正常且无人干预", state="normal", bg=TEAL)
        self.cancel.config(text="异常或未确认   ·   停止本批", state="normal")
        with suppress(self.tk.TclError):
            self.win.bell()

    def show_result(self, r):
        self.busy = False
        if not r["disabled"] or not r["closed"]:
            self.request_stop()
            self.finish("未能核实失能和关闭。请立即核实现场并执行急停规程。")
            return
        self.stage = "observe"
        self.pending = True
        after = r["after_N"]
        clean = r["reviewed"] and not self.halt
        if not self.preview and self.item["station"].startswith("Q"):
            print(self.item["station"], "Q evidence", r.get("evidence", r.get("review_error")), flush=True)
            if not clean:
                self.request_stop()
                self.show(
                    f"本批已暂停，停后均力 {after:.2f} N，未确认卸载",
                    "保留本次回执。请按现场规程核实状态并记录观察。",
                    RED,
                )
                self.cancel.config(text="记录现场观察并结束", state="normal")
                return
        if self.return_enabled and clean:
            self.offer_opening(after)
            return
        self.show(
            ("预览模拟   " if self.preview else "") + f"七轴已核实失能，停后均力 {after:.2f} N",
            (
                "请保持独立承托，按现场规程卸载后确认本次情况。"
                if clean
                else "本行已停止，需复核。请保持承托，按现场规程卸载并记录情况。"
            )
            + "\n若有异常、干预或尚未卸载，请选择下方红色按钮。",
            GOLD if clean else RED,
        )
        self.primary.config(text="确认已按规程卸载   ·   正常且无干预", state="normal", bg=TEAL)
        self.cancel.config(text="异常或尚未卸载   ·   停止本批", state="normal")
        with suppress(self.tk.TclError):
            self.win.bell()

    def process(self):
        if self.finished:
            return
        if not self.preview and not self.halt and (self.base / "STOP").exists():
            self.stop()
        while not self.finished:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            print(self.item["station"] if self.item else "-", kind, str(value)[:360], flush=True)
            if kind in ("read", "active", "post", "checking"):
                if not self.halt:
                    self.show(value, "设备状态核验结束前请勿触碰。异常立即用现场急停。", GOLD)
            elif kind == "post_result":
                self.show_result(value)
            elif kind == "opened":
                self.opened(value)
            elif kind == "next":
                self.busy = False
                if self.halt:
                    self.finish("已停止，未启动下一次。")
                else:
                    self.present(value)
            elif kind == "halt":
                self.busy = False
                self.request_stop()
                self.finish(value)
            elif kind == "error":
                self.busy = False
                self.request_stop()
                if self.stage == "opening" and not self.preview:
                    try:
                        report_unload(
                            self.base,
                            self.item,
                            True,
                            None,
                            "Unloading outcome awaits field confirmation after return error",
                            intervention=False,
                        )
                    except Exception:
                        traceback.print_exc()
                self.finish("本批中断，核实现场状态，必要时立即急停。")
                self.detail.config(text=str(value)[:140] + "\n保持独立承托，请按现场规程处置。")
        if not self.finished:
            self.win.after(80, self.process)


def display(desktop, root, frozen, base, *, preview):
    import tkinter as tk

    win = tk.Tk()
    station = Station(tk, win, desktop, root, frozen, base, preview=preview)
    win.update_idletasks()
    win.lift()
    print("window_ready", station.limit, "preview" if preview else "awaiting operator", flush=True)
    win.mainloop()
