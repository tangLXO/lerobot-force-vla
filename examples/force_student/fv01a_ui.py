"""01-A uses the B601 tuning page. The isolated Owner shares no desktop device handles."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty

from fv01a_capture import ROOT, SETTINGS, format_goals, plan_batch
from fv05_pipe import supervisor_read

from lerobot.force_control.tuning import read_settings
from lerobot.force_student.fv01a import CALIBRATION, LINKED_FIELDS, TUNABLE
from lerobot.force_student.pilot_data import sha256_file


def from_form(form, physical):
    values = form["values"]
    installed, _, _ = read_settings(SETTINGS)
    if physical:
        if sha256_file(Path(form["calibration"])) != CALIBRATION:
            raise ValueError("工作台标定与工位不一致")
        fixed = installed.keys() - TUNABLE - LINKED_FIELDS - {"object_id", "contact_condition_id"}
        for key in fixed:
            if not key.startswith("leader_") and values.get(key) != installed[key]:
                raise ValueError(f"01-A 固定工位参数不一致，请检查 {key}")
    data = form["batch"]
    count = int(data["count"])
    # A still-open older panel can explicitly authorize only the first grasp.
    if physical and count > 1 and form.get("continuous") is False:
        raise ValueError("旧版窗口只确认了一抓，请重启工作台后按计划抓数开始。")
    return plan_batch(
        dataset=data["dataset"],
        object_name=data["object_name"],
        placement=data["placement"],
        count=count,
        targets_per_grasp=int(data.get("targets_per_grasp", "1")),
        seed=data["seed"] or None,
        kp=values["kp_deg_per_N"],
        ki=values["ki_deg_per_N_s"],
        tuning={k: values[k] for k in TUNABLE},
        enabled=form["toggles"],
        physical=physical,
        **{
            k: float(data[k].replace("−", "-"))
            for k in ("low", "high", "open_deg", "return_speed", "hold_s", "interval_s")
        },
    )


def emit(kind, value):
    sys.stdout.write("01A " + json.dumps([kind, value], default=str) + "\n")
    sys.stdout.flush()


# Only scalar fields used by the tuning page cross the desktop pipe.
PLOT_FIELDS = (
    "decision_anchor_ns",
    "run_uid",
    "phase",
    "feedback_stage",
    "target_version",
    "feedback_valid",
    "joint_valid",
    "force_valid",
    "force_target_requested_N",
    "force_target_effective_N",
    "force_left_N",
    "force_right_N",
    "force_mean_N",
    "q_sent_deg",
    "q_measured_deg",
    "hold_target_deg",
    "delta_i_deg",
    "delta_p_deg",
    "delta_contact_deg",
    "delta_raw_deg",
    "delta_final_deg",
)


def display_row(live, previous):
    """Wait for a completed tick off the control thread. Never let display loss invalidate a grasp."""
    stream = getattr(live, "display_ticks", None)
    if stream is not None and not stream.error:
        try:
            return stream.get(timeout=0.02).row
        except Empty:
            return None if stream.closed else previous
        except RuntimeError:
            if not stream.error:
                raise
    # The bounded display queue can overflow if the desktop is suspended.
    # Use the latest snapshot for this session instead of replaying stale frames.
    time.sleep(0.01)
    return live.latest if stream is not None and not stream.closed else None


def supervise(capture):
    """One click starts the batch. Esc or loss of the desktop latches a stop."""
    plan = capture.batch
    if plan["targets_per_grasp"] > 1:
        targets = "\n".join(f"第 {r['number']} 抓  {format_goals(r)}" for r in plan["order"])
    else:
        targets = "  ".join(format_goals(r) for r in plan["order"])
    emit(
        "plan",
        f"均力 (N) · 每段 {plan['hold_s']:g} 秒\n{targets}\n种子 {plan['seed']}   Kp {plan['kp']}   Ki {plan['ki']}   "
        f"开位 {plan['return_limits']['goal_deg']}°\n{capture.base}",
    )
    emit("ready", 1)
    if supervisor_read(1) != b"G":
        capture.stop()
        return

    def listen():
        try:
            supervisor_read(1)  # After start, any command or EOF means stop.
        except OSError:
            pass
        finally:
            capture.stop()

    threading.Thread(target=listen, daemon=True).start()
    capture.guard()
    capture.stream_ticks = True
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(capture.collect, confirmed=capture.physical)
        try:
            previous = None
            while not job.done():
                while not capture.events.empty():
                    emit("phase", capture.events.get_nowait()[1])
                row = display_row(capture.live, previous)
                if row is not previous:
                    previous = row
                    emit("row", {key: row[key] for key in PLOT_FIELDS if key in row} if row else {})
            job.result()
            capture.guard()
        except BaseException:
            capture.stop()
            raise

    emit("done", "本批采集完成，数据已保存")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", metavar="GRASP")
    parser.add_argument("--b601", action="store_true")
    parser.add_argument("--workbench", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check:
        from fv01a_check import check

        print(json.dumps(check(args.check)[0], indent=2))
    elif args.workbench:
        try:
            supervise(from_form(json.loads(args.workbench), args.b601))
        except Exception as exc:
            emit("error", str(exc))
            raise SystemExit(1) from exc
    else:
        sys.path.insert(0, str(ROOT / "examples/force_teacher"))
        from b601_desktop import main as desktop

        flags = ["--no-deployment-defaults", "--settings-file", str(SETTINGS)]
        raise SystemExit(desktop(flags if args.b601 else [*flags, "--demo"], open_capture=True))
