"""A bounded fixed-placement session per object. No device is accessed on import or during audit."""

from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid

from fv04_approach import StopChannel
from fv04_bottles_audit import window_checks
from fv04_observed import read
from fv04_regrasp import (
    annotate_force,
    exclusive,
    handoff,
    local_read,
    one_attended,
    pin_sources,
    plan,
    readiness,
    verify_ready,
)
from fv04_unload import local_return_request, return_after_grasp, review_opening

from lerobot.force_student.fv04_ds42 import Q_PROFILE, Q_PURPOSE
from lerobot.force_student.fv04_station import (
    DEMO_PURPOSE,
    EMPTY_RETURN,
    FIXED_PLACEMENT,
    INITIAL_CODE,
    STOP_SCOPES,
    V02_STOP,
    V05_READ,
    V05_START,
    V14_STOP,
    V15_READS,
    V15_START,
    check_return_read,
    check_start_read,
    cycle_index,
    cycle_order,
    digest,
    opening_manifest,
    reviewed_low_force,
    validate_recheck,
)
from lerobot.force_student.pilot_data import sha256_file


def active_site(root, slot):
    if slot not in ("A", "B"):
        raise ValueError("Unknown instance")
    return root / "bottles" / ("fixed-B-04" if slot == "B" else "fixed-A-02")


def recheck(desktop, root, base, batch):
    """This additional first read can never issue a position request or relax a threshold."""
    if (base / "STOP").exists() or not batch["readback_authorized"] or batch["prior_sha256"] != V14_STOP:
        raise ValueError("No extra disabled-state read authorization")
    probe, _ = pin_sources(desktop, root)
    signature = sha256_file(desktop / "b601_capture_parameters.json")
    result, _ = local_read(probe, desktop, base / "restart.json")
    event = check_start_read(result, signature, batch, batch["order"][0])
    exclusive(
        base / "restart-check.json",
        {
            "scope": digest(batch),
            "state": event,
            "settings": signature,
            "raw": sha256_file(base / "restart.json"),
            "initial_stop_still_counted": True,
        },
    )
    validate_recheck(base, batch)


def interrupted_receipt(root):
    """Reconcile the first B loop independently. Preserve the failed passive criterion."""
    from fv04_unload import OpeningPosition, verify_return

    site = root / "bottles/fixed-B"
    d = site / "V02"
    release = d / "opening-01"
    f = read(site / "fault.json")
    batch = read(site / "onsite.json")
    audit = read(release / "unload-after.json")
    run = read(release / "return.json")
    row = plan()[1]
    if (
        sha256_file(site / "fault.json") != V02_STOP
        or not (site / "STOP").is_file()
        or sha256_file(d / "closed.json")
        != "9953aaa201a67853d487fdc63dcfa6bd042dcf1c3cd92bd68acd2bab2a267f32"
        or sha256_file(release / "return.json")
        != "91e7527fb771375b57e0e1c2ad5123c0d956db0e97dfaa0ef118ed6e84dfceec"
        or sha256_file(release / "unload-after.json")
        != "8a550d9721ba89a01a7f4e01db4971b06a1800b307ff14c9b0cb7ea6ee6e4880"
        or f["row"] != row
        or f["stage"] != "opening"
        or len(list(site.glob("V??"))) != 1
        or len(audit["raw_force"]) != 364
        or not audit["final_disabled_observed"]
        or audit["motor_commands"]
        or not audit["force_resources_released"]
        or not audit["angle_resources_released"]
        or not run["valid"]
        or not run["shutdown"]["fault_disposition"]["disabled_feedback_observed"]
    ):
        raise ValueError("Unrecognized prior halt")
    try:
        check_return_read(audit, audit["settings_sha256"], ending=True)
    except ValueError as e:
        if str(e) != "Insufficient distinct passive pairs or missing time coverage":
            raise
    else:
        raise ValueError("Original short observation cannot be turned into a success")
    fields = window_checks(
        root,
        d / "physical-01",
        row["slot"],
        row["target_N"],
        row["method"],
        row["cycle"],
        physical=True,
        development=True,
    )
    replay = verify_return(release / "trace", OpeningPosition(**run["limits"]), True)
    if any(run[k] != v for k, v in replay.items()) or not fields["complete"]:
        raise ValueError("Changed receipt")
    history = {
        "batch": batch["authority_id"],
        "checked_ns": f["when"],
        "machine_verified": False,
        "closed_sha256": sha256_file(d / "closed.json"),
    }
    fields.update(handoff(d, row, batch, interrupted_hold=history))
    return {
        **fields,
        **row,
        "opening_sha256": sha256_file(release / "return.json"),
        "opening_submitted": run["submitted"],
        "opening_control_ms": run["control_ms"],
        "opening_check_failed": True,
        "original_stop": V02_STOP,
    }


def prior_six(root):
    """Account for all visits, including the failed V14 window with NO return motion."""
    prev = root / "bottles/fixed-B-02"
    batch = read(prev / "onsite.json")
    f = read(prev / "fault.json")
    row = plan()[13]
    d = prev / "V14"
    release = d / "opening-01"
    closed = read(d / "closed.json")
    closed_sha256 = sha256_file(d / "closed.json")
    if (
        sha256_file(prev / "fault.json") != V14_STOP
        or not (prev / "STOP").is_file()
        or sha256_file(prev / "onsite.json")
        != "abec99db66cebae29031290e5ca497aad1125adf55304617e1d43116f80203d9"
        or closed_sha256 != "26402a8d4cfdedaf7d187e57a9d0003b0411b3b59583531e74ce0f750eaf9e6e"
        or f["row"] != row
        or f["stage"] != "hold"
        or batch["order"][3] != row
        or {x.name for x in prev.glob("V??")} != {x["station"] for x in batch["order"][:4]}
        or closed["reviewed"]
        or closed["window"]
        or closed["force"]
        or not closed["disabled"]
        or not closed["resources_released"]
        or release.exists()
        or (d / "reviewed.json").exists()
    ):
        raise ValueError("Prior interruption differs")
    validate_recheck(prev, batch)
    out = [first_receipt(root), interrupted_receipt(root)]
    out.extend(inspect(root, prev, r, batch) for r in batch["order"][:3])
    fields = window_checks(
        root,
        d / "physical-01",
        row["slot"],
        row["target_N"],
        row["method"],
        row["cycle"],
        physical=True,
        development=True,
    )
    history = {
        "batch": batch["authority_id"],
        "checked_ns": f["when"],
        "machine_verified": False,
        "closed_sha256": closed_sha256,
    }
    fields.update(handoff(d, row, batch, interrupted_hold=history))
    if (
        fields["complete"]
        or fields["accepted"] != 148
        or "B601 read-only deadline expired" not in fields["reason"]
    ):
        raise ValueError("Expected the original V14 failed last control slot")
    out.append(
        {
            **fields,
            **row,
            "opening_sha256": None,
            "opening_submitted": 0,
            "opening_control_ms": None,
            "opening_check_failed": None,
            "original_stop": V14_STOP,
        }
    )
    return out


def prior(root, slot):
    d = root / "bottles"
    return d / "onsite-return-01" if slot == "B" else d / "fixed-B-04"


def first_receipt(root):
    """Independent evidence for the single manually started B cycle before the change in scope."""
    site = prior(root, "B")
    d = site / "V01"
    if (
        not (site / "STOP").exists()
        or len(list(site.glob("V??"))) != 1
        or not (
            (d / "opening-01/closed.json").stat().st_mtime_ns
            < (d / "observed.json").stat().st_mtime_ns
            < (site / "STOP").stat().st_mtime_ns
        )
        or (
            (d / "STOP").exists()
            and (d / "STOP").stat().st_mtime_ns <= (d / "observed.json").stat().st_mtime_ns
        )
    ):
        raise ValueError("Earlier interface is not retired at one attempt")
    batch = read(site / "onsite.json")
    if batch["code"] != INITIAL_CODE or batch.get("mode") == FIXED_PLACEMENT:
        raise ValueError("Wrong single cycle")
    return inspect(root, site, plan()[0], batch)


def inspect(root, site, item, batch):
    d = site / item["station"]
    if (d / "STOP").exists() and site != prior(root, "B"):
        raise ValueError("Cycle interrupted")
    fields = window_checks(
        root,
        d / "physical-01",
        item["slot"],
        item["target_N"],
        item["method"],
        item["cycle"],
        physical=True,
        development={DEMO_PURPOSE: "demonstration", Q_PURPOSE: Q_PROFILE}.get(batch.get("purpose"), True),
    )
    fields.update(handoff(d, item, batch))
    fields.update(review_opening(d))
    if not fields["complete"] and batch.get("purpose") == Q_PURPOSE:
        closed = read(d / "closed.json")
        if reviewed_low_force(d, batch, closed, read(d / "physical-01/execution.json")):
            fields["continuation_reason"] = closed["continuation_reason"]
    if (
        (not fields["complete"] and not fields.get("continuation_reason"))
        or fields["accepted"] <= 0
        or fields["version"] != batch["code"]
        or fields["accepted"] != fields["ip_verified"] + fields["student_verified"]
    ):
        raise ValueError("Incomplete or unverified cycle")
    return {**fields, **item}


def completed_cycle_files(root, slot):
    site = active_site(root, slot)
    batch = read(site / "onsite.json")
    if (site / "STOP").exists() or (site / "fault.json").exists():
        raise ValueError("Prior series stopped")
    rows = cycle_order(read(site / "lock.json"), slot)
    if batch["order"] != rows:
        raise ValueError("Wrong row list")
    return [inspect(root, site, r, batch) for r in rows]


def checkpoint(root, base, batch, count):
    """Re-read each source stream. Do not select methods or gains by performance."""
    if batch.get("purpose") == Q_PURPOSE:
        from fv04_q_fixed import review_segment

        return review_segment(root, base, batch, count)
    slot = batch["fixed_slot"]
    if (slot, count) not in (("B", 24), ("A", 32), ("A", 48)):
        raise ValueError("Wrong cumulative total")
    checked = prior_six(root)
    validate_recheck(active_site(root, "B"), read(active_site(root, "B") / "onsite.json"))
    if slot == "A":
        checked.extend(completed_cycle_files(root, "B"))
    local = batch["order"][: count - len(checked)]
    checked.extend(inspect(root, base, r, batch) for r in local)
    if (
        len(checked) != count
        or any(
            len({x[k] for x in checked}) != count
            for k in ("station", "run_uid", "grasp_id", "local_id", "opening_sha256")
        )
        or len({x["safety_digest"] for x in checked}) != 1
        or any(a["observed_ns"] >= b["ready_ns"] for a, b in zip(checked, checked[1:], strict=False))
        or [x["station"] for x in checked if not x["opening_sha256"]] != ["V14"]
        or any(x["slot"] != "B" for x in checked[:24])
    ):
        raise ValueError("Incomplete review, duplicated attempt or out-of-order evidence")
    result = {
        "total": count,
        "scope": digest(batch),
        "receipts": [sha256_file(base / q["station"] / "reviewed.json") for q in local],
        "prior_24": batch["prior_sha256"] if slot == "A" else None,
        "control": [x["receipt"] for x in checked],
        "opening": [x["opening_sha256"] for x in checked],
        "changes": sum(int(x.get("changed_after_limits", 0)) for x in checked),
        "submissions": sum(int(x["accepted"]) for x in checked),
        "independent_repositions": False,
    }
    exclusive(base / ("interim.json" if count == 32 else "completed.json"), result)
    return result


def verify_launch(desktop, root, frozen, base):
    """Check exactly one supported bottle and a single immutable authority before allowing the clock to run."""
    batch = readiness(base, frozen / "lock.json", True)
    if batch["purpose"] == Q_PURPOSE:
        from fv04_q_fixed import verify_fixed

        return verify_fixed(desktop, root, frozen, base, batch)
    lock = read(frozen / "lock.json")
    slot = batch["fixed_slot"]
    if (
        base != active_site(root, slot)
        or batch.get("mode") != FIXED_PLACEMENT
        or batch["order"] != cycle_order(lock, slot)
        or list(base.glob("V??"))
        or (base / "running.json").exists()
        or batch["run_sha256"] != sha256_file(base / "start.json")
        or (base / "STOP").exists()
    ):
        raise ValueError("Invalid, stopped or consumed supervised series")
    verify_ready(desktop, root, frozen, base)
    older = prior(root, slot)
    if slot == "B":
        prior_six(root)
        if batch.get("single_manual_start") != V15_START or batch.get("prior_read_digests") != V15_READS:
            raise ValueError("Missing initial placement agreement")
        for key, expected in V15_READS.items():
            old = base.parent / key
            if (
                not (old / "STOP").is_file()
                or list(old.glob("V??"))
                or read(old / "fault.json")["stage"] != "recheck"
                or sha256_file(old / "restart.json") != expected
            ):
                raise ValueError("Expected two separately stopped read-only checks")
            check_start_read(
                read(old / "restart.json"),
                sha256_file(desktop / "b601_capture_parameters.json"),
                batch,
                batch["order"][0],
            )
        linked = root / "bottles/fixed-B-02/fault.json"
        if batch["prior_sha256"] != V14_STOP or not batch.get("readback_authorized"):
            raise ValueError("No authorization for independent restart read")
    else:
        linked = older / "completed.json"
        original = base.parent / "fixed-A"
        path = original / "V05/open-passive.json"
        if (
            not (original / "STOP").is_file()
            or sha256_file(path) != V05_READ
            or sha256_file(original / "fault.json")
            != "b1c8934a0b1d9ddfceb72730fac206b02f9cbac866fee9db3285e57c40b498d3"
            or len(list(original.glob("V??"))) != 1
            or (original / "V05/physical-consumed.json").exists()
            or (original / "V05/physical-01").exists()
            or batch.get("single_manual_start") != V05_START
        ):
            raise ValueError("Different no-motion A precheck")
        check_start_read(
            read(path), sha256_file(desktop / "b601_capture_parameters.json"), batch, batch["order"][0]
        )
        if (
            not read(linked)["total"] == 24
            or (older / "STOP").exists()
            or len(completed_cycle_files(root, "B")) != 18
        ):
            raise ValueError("Missing B audit or swap")
    if batch["prior_sha256"] != sha256_file(linked):
        raise ValueError("Previous scope differs")
    exclusive(
        base / "running.json",
        {"scope": digest(batch), "launch": batch["run_sha256"], "started_ns": time.perf_counter_ns()},
    )
    if cycle_index(base, batch, lock, batch["order"][0]) != 0:
        raise ValueError("First row mismatch")
    return batch


def interruption_text(error):
    """Operator-only context. Absent measurements must never imply a successful release."""
    observations = [v for v in getattr(error, "__notes__", ()) if v.startswith("现场读数  ")]
    if observations:
        return observations[-1] + "未确认卸载，不补抓。"
    return "未确认卸载，按现场规程核实。" + repr(error)[:62]


class Supervisor:
    """Owner is the only writer. The foreground panel can stop the worker but can never add a command."""

    def __init__(self, desktop, root, frozen, base, batch):
        self.desktop = desktop
        self.root = root
        self.frozen = frozen
        self.base = base
        self.batch = batch
        self.events = queue.Queue()
        self.abort = threading.Event()
        self.live = None
        self.row = None
        self.state = "idle"

    def notify(self, kind, text):
        self.events.put((kind, text))
        print("series", self.row["station"] if self.row else "-", kind, text, flush=True)

    def stop(self):
        self.abort.set()
        if self.live is not None:
            self.live.request_local_stop()
        (self.base / "STOP").touch()

    def guard(self):
        if (
            self.abort.is_set()
            or (self.base / "STOP").exists()
            or (self.row and (self.base / self.row["station"] / "STOP").exists())
        ):
            raise RuntimeError("operator_stop_fixed_placement")

    def channel(self):
        self.guard()
        self.live = StopChannel(self.base / self.row["station"] / "STOP", batch_stop=self.base / "STOP")
        self.guard()
        return self.live

    def decision(self, row, index):
        self.guard()
        if self.batch["order"][index] != row:
            raise ValueError("Unregistered order")
        return {
            "id": uuid.uuid4().hex,
            "item": row,
            "site": self.base.resolve().as_posix(),
            "decision": FIXED_PLACEMENT,
            "batch_sha256": digest(self.batch),
            "ordinal": index + 1,
            "safety_confirmed": True,
            "independent_reposition": False,
            "when": time.perf_counter_ns(),
        }

    def run(self):
        batch = self.batch
        sequence = batch["order"]
        slot = batch["fixed_slot"]
        base = self.base
        try:
            if batch.get("purpose") == Q_PURPOSE and batch.get("empty_start_return") == EMPTY_RETURN:
                from fv04_q_fixed import prepare_open

                prepare_open(self)
            if slot == "B" and batch.get("prior_sha256") in STOP_SCOPES:
                self.guard()
                self.state = "recheck"
                self.notify("phase", "启动前独立只读核实失能和空载，无定位动作")
                recheck(self.desktop, self.root, base, batch)
                self.guard()
            for i, row in enumerate(sequence):
                self.row = row
                self.guard()
                self.state = "hold"
                self.notify("index", (i + 1, len(sequence), row["target_N"]))
                d = base / row["station"]
                if d.exists():
                    raise ValueError("No retries")
                hold = one_attended(
                    self.desktop,
                    self.root,
                    self.frozen,
                    base,
                    row,
                    self.decision(row, i),
                    self.notify,
                    self.channel(),
                )
                self.guard()
                if not hold["reviewed"] or not hold["disabled"] or not hold["closed"]:
                    failure = RuntimeError("Hold ended without a normal verified stop")
                    annotate_force(
                        failure, before=False, angle=hold.get("after_deg"), force=hold.get("after_N")
                    )
                    raise failure
                self.state = "opening"
                self.notify("phase", "抓取已失能，接下来自动回开位，请勿触碰")
                req = local_return_request(base, row, batch, ordinal=i + 1)
                ended = return_after_grasp(
                    self.desktop, self.root, self.frozen, base, row, req, self.notify, self.channel()
                )
                self.guard()
                self.state = "checking"
                record = {
                    "item": row,
                    "batch": batch["authority_id"],
                    "machine_verified": True,
                    "closed_sha256": sha256_file(d / "closed.json"),
                    "opening_sha256": opening_manifest(d),
                    "next": sequence[i + 1] if i + 1 < len(sequence) else None,
                    "independent_reposition": False,
                    "operator_observation": None,
                    "checked_ns": time.perf_counter_ns(),
                }
                exclusive(d / "reviewed.json", record)
                inspect(self.root, base, row, batch)
                self.guard()
                self.notify("verified", {"elapsed": i + 1, "deg": ended["deg"], "force": ended["mean_N"]})
                self.live = None
                paired = batch.get("purpose") == Q_PURPOSE
                if (paired and row["number"] == 32) or (
                    not paired and batch.get("purpose") != DEMO_PURPOSE and slot == "A" and i == 7
                ):
                    self.notify("phase", "累计 32 次，等待原始记录核验。请勿触碰。")
                    checkpoint(self.root, base, batch, 32)
                    self.guard()
                if i + 1 < len(sequence) and self.abort.wait(1.0):
                    self.guard()
            self.guard()
            self.state = "audit"
            self.notify("phase", "正在复核本瓶全部原始记录，等待结束提示")
            if batch.get("purpose") == DEMO_PURPOSE:
                from fv04_teacher_station import checkpoint_demo

                summary = checkpoint_demo(self.root, base, batch)
            elif batch.get("purpose") == Q_PURPOSE:
                summary = checkpoint(self.root, base, batch, batch["last"])
            else:
                summary = checkpoint(self.root, base, batch, 24 if slot == "B" else 48)
            self.guard()
            self.notify("done", summary["total"])
        except BaseException as err:
            traceback.print_exc()
            try:
                self.stop()
                exclusive(
                    base / "fault.json",
                    {
                        "row": self.row,
                        "stage": self.state,
                        "error": repr(err),
                        "when": time.perf_counter_ns(),
                    },
                )
            finally:
                self.notify("error", interruption_text(err))


def display(desktop, root, frozen, base, *, preview=False, demo=False, release=False):
    """Run only the separately authorized object. Closing or Esc latches a stop, never a continuation."""
    import tkinter as tk

    if release:
        from fv04_q_release import Release, verify_release

        batch = verify_release(desktop, root, frozen, base)
    elif preview:
        batch = {"fixed_slot": "B", "order": [i for i in plan() if i["slot"] == "B" and i["number"] > 1]}
    elif demo:
        from fv04_teacher_station import verify_demo

        batch = verify_demo(desktop, root, frozen, base)
    else:
        batch = verify_launch(desktop, root, frozen, base)
    control = (Release if release else Supervisor)(desktop, root, frozen, base, batch)
    slot = batch["fixed_slot"]
    total = len(batch["order"])
    paired = batch.get("purpose") == Q_PURPOSE
    win = tk.Tk()
    win.title("Force-VLA 04    |    驻场连续核验    ·    " + slot + ("    ·    离线预览" if preview else ""))
    win.geometry("720x485")
    win.minsize(680, 465)
    win.configure(bg="#f1f5f6")
    active = False
    finished = False

    def label(text, size, color):
        box = tk.Label(
            win,
            text=text,
            font=("Microsoft YaHei UI", -size, "bold"),
            fg=color,
            bg="#f1f5f6",
            wraplength=613,
            justify="left",
            anchor="w",
        )
        box.pack(fill="x", padx=30, pady=9)
        return box

    label(
        (
            "FORCE-VLA   /   04    ·    Teacher 2/25   ·   " + batch.get("demo_group", "")
            if demo
            else "FORCE-VLA    /    04        ·        同一固定摆位重复循环"
        )
        + ("   |   仅预览" if preview else ""),
        16,
        "#436073",
    )
    title = label(
        ("B    装水扁瓶    ·    两宽面" if slot == "B" else "A    原瓶    ·    瓶身")
        + f"     |     共 {total} 次",
        24,
        "#142d40",
    )
    note = label("自动抓取与回开位   ·   全程禁止接近夹爪", 21, "#a2251c")
    if release:
        title.config(text=batch["order"][0]["station"] + "   |   原 A 瓶   ·   单次独立受保护回位")
        note.config(text="仅向外回开位，不补抓   ·   请勿接近夹爪")
    progress = label("固定瓶身，保持独立承托、撤手、急停值守", 18, "#00695d")
    label(
        "请勿把短暂停顿当作结束。换瓶必须等待本批结束提示。\n如有异常，请立即使用现场急停。软件停止不能代替现场急停。",
        16,
        "#95352b",
    )

    def finish(text, success):
        nonlocal finished
        finished = True
        progress.config(text=text, fg="#00695d" if success else "#9f261c")
        note.config(text="七轴失能及空载均已复核" if success else "本批中断。失能后仍可能夹持，请勿靠近夹点")
        cancel.config(text="关闭窗口", command=win.destroy, bg="#425d71")
        win.bell()
        if success and (release or paired):
            win.after(8000, win.destroy)

    def stop():
        if finished:
            return
        if not preview:
            control.stop()
        progress.config(text="已请求停止，等待设备状态核验。异常立即急停。", fg="#9f261c")
        if not active:
            finish("启动前已取消，未接入设备。", False)

    def close():
        if finished:
            win.destroy()
        else:
            stop()

    cancel = tk.Button(
        win,
        text="停止本批    ·    Esc",
        fg="#fff",
        bg="#a7281e",
        font=("Microsoft YaHei UI", -22, "bold"),
        command=stop,
        takefocus=False,
        pady=17,
        relief="flat",
    )
    cancel.pack(side="bottom", padx=30, pady=25, fill="x")
    win.bind("<Escape>", lambda _: stop())
    win.protocol("WM_DELETE_WINDOW", close)

    def process():
        if finished:
            return
        if not preview and not control.abort.is_set() and (base / "STOP").exists():
            stop()
        while not control.events.empty():
            k, v = control.events.get()
            if k == "error":
                finish(v, False)
            elif k == "done":
                finish(
                    "Q07 独立回位完成，后续 Q08 另窗启动，请保持净空。"
                    if release
                    else f"{slot} 瓶已结束，累计 {v} 次。不会自动重启。",
                    True,
                )
            elif not control.abort.is_set():
                if k == "index":
                    row = batch["order"][v[0] - 1]
                    suffix = f"  {row['station']}  {row['method']}" if paired else ""
                    title.config(
                        text=f"{slot}   ·   固定摆位     |     {v[0]} / {v[1]}     |     目标 {v[2]:.0f} N{suffix}"
                    )
                elif k == "verified":
                    progress.config(
                        text=f"已核验 {v['elapsed']} 次，实角 {v['deg']:.2f}°。继续运行中，请勿触碰。"
                    )
                else:
                    progress.config(text=str(v))
        if not finished:
            win.after(60, process)

    def countdown(seconds):
        nonlocal active
        if finished or control.abort.is_set():
            return
        if preview:
            progress.config(text="仅离线预览，不接入设备。")
        elif seconds:
            progress.config(text=f"{seconds} 秒后启动。若条件已变化请停止本批。")
            win.after(1000, countdown, seconds - 1)
        else:
            active = True
            threading.Thread(target=control.run, daemon=False, name="fixed-placement").start()

    def failure(*args):
        stop()
        traceback.print_exception(*args)

    win.report_callback_exception = failure
    win.update_idletasks()
    win.lift()
    print("supervisor_ready", slot, total, "preview" if preview else "20s countdown", flush=True)
    win.after(60, process)
    countdown(20)
    try:
        win.mainloop()
    finally:
        if not preview and not finished:
            control.stop()
