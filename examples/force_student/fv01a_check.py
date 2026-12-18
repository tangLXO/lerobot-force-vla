"""Read one 01-A grasp without writing samples, labels or training artifacts."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left, bisect_right
from pathlib import Path

import numpy as np
from fv04_supported import read
from fv04_unload import read_rows, verify_return

from lerobot.force_control.opening import FirstPosition, OpeningPosition
from lerobot.force_control.trace import validate_trace
from lerobot.force_student.fv01a import scheduled_goals
from lerobot.force_student.fv04_online import WINDOW_NS, History, successful_write
from lerobot.force_student.fv04_scoring import (
    CaptureScore,
    Window,
    _matches_raw,
    _pure_reset,
    first_interruption,
    native_limits,
    qualified,
    read_window,
)
from lerobot.force_student.fv04_station import check_return_read, opening_manifest
from lerobot.force_student.pilot_data import sha256_file

HORIZONS = (50, 100, 200)
PERIOD = 2_500_000


def future(raw, times, write, stop):
    """Relative to the latest pair available at write completion. Match by measurement time."""
    result = dict.fromkeys(HORIZONS)
    i = bisect_right(times, write) - 1
    while i >= 0 and raw[i][2] > write:
        i -= 1
    if i < 0 or write - times[i] > PERIOD * 2:
        return result
    for ms in HORIZONS:
        t = write + ms * 1_000_000
        j = bisect_left(times, t)
        if t >= stop or j == 0:
            continue
        k = min(range(j - 1, min(j + 1, len(times))), key=lambda n: abs(times[n] - t))
        if abs(times[k] - t) <= PERIOD and times[k] <= raw[k][2] < stop:
            result[ms] = (raw[k][3] - raw[i][3], raw[k][4] - raw[i][4])
    return result


def examples(rows, raw, uid, window, sha, stop):
    """Rebuild state first, then commit this action for the next decision only."""
    times = [s[1] for s in raw]
    if any(b[1] <= a[1] or b[0] != a[0] + 1 or b[2] < a[2] for a, b in zip(raw, raw[1:], strict=False)):
        raise ValueError("Discontinuous native samples")
    # Truncate the future of earlier actions too, even if the fault row has no policy data.
    for r in rows:
        if (
            r["phase"] in ("FAULT", "RELEASE", "POSITION_HOLD")
            or r.get("safety_override")
            or r["send_status"] == "unknown"
        ):
            stop = min(stop, r["decision_anchor_ns"])
            break
    index = {s[0]: s for s in raw}
    history = History()
    cycle = window.cycle if isinstance(window, CaptureScore) else None
    edges = {}
    if cycle:
        for row in rows:
            if row.get("target_version") and row.get("fv04"):
                edges.setdefault(row["target_version"] - 1, row["decision_anchor_ns"])
    reset = previous = origin = None
    version = 0
    for row in rows:
        t = row["decision_anchor_ns"]
        if row["run_uid"] != uid:
            raise ValueError("Mixed grasps")
        if t >= stop or row["phase"] == "FAULT":
            break
        if "fv04" not in row:
            if reset or row["send_status"] == "submitted":
                break
            continue
        sent = successful_write(row)
        expected = cycle.stage(t - origin) if cycle and origin is not None else 0
        goal = cycle.at(expected) if cycle else window.target_n
        if (
            sent is None
            or sent >= stop
            or not _matches_raw(row, index)
            or row.get("adaptive_ip")
            or row.get("student_prediction")
            or row.get("rl")
            or row["fv04"]["axes"] != ["gripper"]
            or row["force_target_effective_N"] != goal
            or row["force_target_requested_N"] != goal
            or row["fv04"]["target_N"] != goal
            or row["target_version"] != expected
            or row["fv04"]["target_sequence"] != expected + 1
            or row["close_sign"] != 1
        ):
            break
        if previous and (
            row["q_prev_sent_deg"] != previous["q_sent_deg"]
            or row["prev_successful_tick_id"] != previous["tick_id"]
            or previous["commit_check_ns"] >= t
        ):
            break
        if expected != version:
            if expected != version + 1 or row["fv04"]["target_effective_ns"] != t:
                raise ValueError("换力时刻或顺序不符")
            history.target_edge(expected)
            version = expected
        history.observe(row)
        stage = row["feedback_stage"]
        if stage == "reset":
            if reset or not _pure_reset(row) or not row["contact_estimate_valid"] or row["clip_flags"]:
                break
            reset = row["send_end_ns"]
            origin = row["fv04"]["joint_start_ns"]
        elif reset:
            if not qualified(row, "fixed_ip", sha, window, reset) or row["phase_before"] != "FORCE_TRACK":
                break
            (joint,) = row["per_joint_results"]
            if (
                row["action_label_valid"]
                and not row["clip_flags"]
                and not row.get("i_blocked")
                and row["candidate_source"] == "fixed_ip"
                and abs(row["q_after_safety_deg"] - row["q_candidate_deg"]) <= 1e-8
                and joint["candidate_deg"] == joint["clipped_deg"]
            ):
                prefix = raw[bisect_right(times, t - WINDOW_NS) : bisect_right(times, t)]
                state = history.batch(row, prefix)
                delta = row["close_sign"] * (row["q_sent_deg"] - row["q_prev_sent_deg"])
                yield {
                    "tick": row["tick_id"],
                    "state": state,
                    "target_version": version,
                    "target_N": goal,
                    "error_N": goal - row["force_mean_N"],
                    "force_change": np.diff(state.force[0], axis=0),
                    "position_change": np.diff(state.position[0]),
                    "command_change": np.diff(state.command[0]),
                    "write_ns": sent,
                    "action_deg": delta,
                    "future_N": future(raw, times, sent, min(stop, edges.get(version, stop))),
                }
        elif stage != "pre_contact":
            break
        history.commit(row)
        previous = row


def check(folder):
    folder = Path(folder)
    plan = read(folder.parent / "lock.json")
    result = read(folder / "result.json")
    item = result["item"]
    goals = scheduled_goals(plan, item)
    hold_ns = round(plan.get("hold_s", 3.0) * 1e9)
    sequence = {"goals": goals, "hold_ns": hold_ns} if len(goals) > 1 else None
    physical = plan["backend"] == "b601"
    run = folder / ("physical-01" if physical else "mock-01")
    path = run / "trace"
    receipt = read(run / "execution.json")
    info = receipt["controller"]
    validation = validate_trace(path)
    manifest = read(path / "manifest.json")
    meta = manifest["metadata"]
    uid = manifest["run_uid"]
    rows = read_rows(path, "control.jsonl")
    pairs = read_rows(path, "raw_force.jsonl")
    if (
        plan["purpose"] != "01-A"
        or result["batch"] != plan["batch"]
        or info["batch"] != plan["batch"]
        or result["status"] != "complete"
        or not receipt["window_pass"]
        or not validation["valid"]
        or item != plan["order"][item["number"] - 1]
        or item["station"] != folder.name
        or item["station"] != info["station"]
        or info["source_sha256"] != plan["source_sha256"]
        or info["revision"] != receipt["code"]
        or receipt["code"] != plan["code"]
        or info["settings_sha256"] != plan["settings_sha256"]
        or info["policy"] != meta["fv04_comparison"]
        or info["supported"] != meta["fv04_supported"]["contract"]
        or info["supported"]["start_deg"] != plan["return_limits"]["goal_deg"]
        or info["supported"]["duration_ns"] != hold_ns * len(goals)
        or info.get("targets_N") != item.get("targets_N")
        or info["supported"].get("cycle") != sequence
        or info["score"].get("cycle") != sequence
        or info["score"]["duration_ns"] != info["supported"]["duration_ns"]
        or info.get("return_limits", plan["return_limits"]) != plan["return_limits"]
        or meta["backend"] != plan["backend"]
        or receipt["physical"] != physical
        or any(sha256_file(path / name) != sha for name, sha in receipt["stream_sha256"].items())
        or any(r["run_uid"] != uid for r in rows + pairs)
        or meta["config"]["teacher"] != info["teacher"]
        or info["teacher"]["kp_deg_per_N"] != plan["kp"]
        or info["teacher"]["ki_deg_per_N_s"] != plan["ki"]
        or info["teacher"]["force_target_N"] != item["target_N"]
        or info["score"]["target_n"] != item["target_N"]
        or meta["config"]["runtime"]["object_id"] != plan["object"]
        or meta["config"]["runtime"]["contact_condition_id"] != plan["placement"]
    ):
        raise ValueError("抓次、配置、来源或原始记录未通过核验")
    if physical and item["number"] == 1 and "first_position" in plan:
        from lerobot.force_student.fv05_station import verify_first_position

        grant = read(folder / "onsite.json")
        pre = read(folder / "open-passive.json")
        if (
            grant["first_position"] != plan["first_position"]
            or grant["first_position"]["goal_deg"] != info["supported"]["start_deg"]
        ):
            raise ValueError("首抓定位与计划开位不符")
        check_return_read(pre, info["settings_sha256"], ending=True, goal_deg=info["supported"]["start_deg"])
        verify_first_position(folder, grant, info, pre)
        initial = folder / "initial-01"
        if read(initial / "closed.json")["moved"]:
            position = read(initial / "return.json")
            proof = verify_return(initial / "trace", FirstPosition(**position["limits"]), True)
            if not proof["reached"] or proof["hashes"] != position["hashes"]:
                raise ValueError("首抓定位轨迹与回执不符")
    raw = [
        (
            r["sequence"],
            r["timestamp_ns"],
            r["arrival_timestamp_ns"],
            r["values"][meta["left_feature"]],
            r["values"][meta["right_feature"]],
        )
        for r in pairs
        if r["is_valid"]
    ]
    witness = meta["fv04_supported"]
    end = witness["hold_deadline_ns"]
    cutoff, _ = first_interruption(
        rows,
        raw,
        native_limits(meta, pairs),
        witness["contact_available_ns"],
        end,
        receipt["score"]["reset_ns"],
    )
    stop = min(end, cutoff or end, (meta.get("fv04_operator_stop") or {}).get("observed_ns", end))
    window = read_window(info["score"]) if sequence else Window(**info["score"])
    samples = list(examples(rows, raw, uid, window, info["policy"]["sha256"], stop))
    if {s["target_version"] for s in samples} != set(range(len(goals))):
        raise ValueError("有目标力段缺少有效固定 I-P 标签")
    opening = folder / "opening-01"
    motion = read(opening / "return.json")
    proof = opening_manifest(folder) if physical else sha256_file(opening / "return.json")
    opened = verify_return(opening / "trace", OpeningPosition(**motion["limits"]), physical)
    other = read_rows(opening / "trace", "control.jsonl")
    arms = sum(j["name"] != "gripper" for r in rows + other for j in (r.get("per_joint_results") or []))
    if (
        arms
        or any(motion["limits"][k] != v for k, v in plan["return_limits"].items())
        or not motion["valid"]
        or not opened["reached"]
        or proof != result["opening"]
        or motion["hashes"] != opened["hashes"]
        or motion["physical"] != physical
    ):
        raise ValueError("额外轴指令或未核实卸载")
    stats = validation["statistics"]
    return {
        "run_uid": uid,
        "backend": plan["backend"],
        "target_N": item["target_N"],
        "targets_N": goals,
        "arm_commands": arms,
        "raw": len(raw),
        "control_rows": len(rows),
        "control_hz": stats["measured_control_hz"],
        "force_hz": stats["raw_valid_response_hz"],
        "labels": len(samples),
        "future_valid": {ms: sum(x["future_N"][ms] is not None for x in samples) for ms in HORIZONS},
        "returned_deg": opened["last_deg"],
    }, samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grasp", type=Path)
    print(json.dumps(check(parser.parse_args().grasp)[0], indent=2))
