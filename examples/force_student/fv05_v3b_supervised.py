"""Monitored work with a sticky stop control. No start buttons, retries or simulated clicks."""

from __future__ import annotations

import queue
import threading
import tkinter as tk
import traceback
from contextlib import suppress

from fv04_regrasp import exclusive
from fv05_field import SupervisedStop

from lerobot.force_rl.fv05_v3b.common import save


class Supervisor:
    """One stop authority across the independent Owners and passive reads."""

    def __init__(self, base):
        self.base = base
        self.abort = threading.Event()
        self.active = None
        self.lock = threading.Lock()
        self.updates = queue.Queue()
        self.ended = False
        self.error = None

    def guard(self):
        if self.abort.is_set() or any(
            (self.base / f).exists() for f in ("STOP", "fault.json", "completed.json")
        ):
            raise RuntimeError("现场已停止或结束")
        if self.active is not None:
            self.active.check_site_stop()
            if self.active.observed_stop_ns is not None:
                raise RuntimeError("现场停止已锁定")

    def channel(self, site):
        with self.lock:
            self.guard()
            self.active = SupervisedStop(self.base, site, self.abort)
            self.guard()
            return self.active

    def stop(self):
        if self.ended:
            return
        self.abort.set()
        with self.lock:
            if self.active is not None:
                self.active.request_local_stop("operator_local_stop")
        (self.base / "STOP").touch(exist_ok=True)

    def notify(self, title, message):
        self.updates.put((title, message))
        print(title, message, flush=True)

    def worker(self, run):
        try:
            self.guard()
            result = run(self)
            self.guard()
            exclusive(self.base / "completed.json", result)
            self.notify("完成并核验", result["message"])
        except BaseException as exc:
            self.error = exc
            with suppress(Exception):
                self.stop()
            with suppress(Exception):
                exclusive(self.base / "fault.json", {"exception": repr(exc), "trace": traceback.format_exc()})
            self.notify("已停止，禁止直接重启", str(exc)[:220] + "。需重新核实驱动和夹持状态。")
        finally:
            self.ended = True

    def display(self, title, run):
        self.guard()
        win = tk.Tk()
        win.title("FV05 v3b · " + title)
        win.geometry("780x300")
        win.configure(bg="#edf3f6")
        win.attributes("-topmost", True)
        font = "Microsoft YaHei UI"
        tk.Label(
            win, text=title, anchor="w", bg="#143648", fg="white", padx=20, pady=10, font=(font, 16, "bold")
        ).pack(fill="x")
        stage = tk.Label(win, bg="#edf3f6", fg="#00665e", font=(font, 17, "bold"), text="核对工位")
        stage.pack(pady=8)
        msg = tk.Label(
            win,
            bg="#edf3f6",
            fg="#13364b",
            font=(font, 12),
            wraplength=740,
            text="仅第七轴。保持承托，请远离夹点。",
        )
        msg.pack(fill="x")
        banner = tk.Label(
            win,
            text="保持监护，勿触碰或移动瓶子。异常请使用现场急停。",
            font=(font, 11),
            bg="#edf3f6",
            fg="#9d2523",
        )
        banner.pack(side="bottom", pady=6)
        button = tk.Button(
            win,
            text="停止本批   ·   Esc",
            font=(font, 15, "bold"),
            bg="#aa232a",
            fg="white",
            command=self.stop,
            relief="flat",
        )
        button.pack(side="bottom", fill="x", padx=25, ipady=6)
        win.bind("<Escape>", lambda _: self.stop())
        win.protocol("WM_DELETE_WINDOW", self.stop)

        def update():
            try:
                if not self.ended and (self.base / "STOP").exists() and not self.abort.is_set():
                    self.stop()
                while not self.updates.empty():
                    label, body = self.updates.get_nowait()
                    label = {
                        "read": "回开前核验",
                        "active": "正在向外回开",
                        "post": "独立核验开位与空载",
                    }.get(label, label)
                    stage.config(text=label)
                    msg.config(text=body)
                    save(self.base / "panel.json", {"stage": label, "message": body})
                if self.abort.is_set():
                    stage.config(
                        fg="#a00000",
                        text="已停止，需核实失能及卸载" if self.ended else "已请求停止，请勿触碰",
                    )
                if self.ended:
                    win.protocol("WM_DELETE_WINDOW", win.destroy)
                    button.config(state="disabled", text="本批已结束")
                    win.after(3600, win.destroy)
                    return
                win.after(65, update)
            except BaseException:
                self.stop()
                raise

        thread = threading.Thread(target=self.worker, args=(run,), daemon=False)
        win.update_idletasks()
        win.after(65, update)
        win.after(250, thread.start)
        try:
            win.mainloop()
        finally:
            if not self.ended:
                self.stop()
            if thread.ident is not None:
                thread.join()
        if self.error:
            raise self.error
        if not self.ended:
            raise RuntimeError("Supervisor closed without completing the phase")
