"""Read one 01-A grasp without writing samples, labels or training artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from bisect import bisect_left, bisect_right
from pathlib import Path

import numpy as np

from lerobot.force_control.trace import CONTROL_FILE, RAW_FILE
from lerobot.force_student.feedback_history import WINDOW_NS, History, successful_write
from lerobot.force_student.fv01a import NS, scheduled_goals, shutdown_confirmed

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


def read_stream(path, span):
    """Read just one closed range. A later aborted grasp cannot invalidate an earlier save."""
    start, end = span["start"], span["end"]
    if not 0 <= start < end <= path.stat().st_size:
        raise ValueError(f"{path.name} 数据不完整")
    with path.open("rb") as f:
        f.seek(start)
        data = f.read(end - start)
    if hashlib.sha256(data).hexdigest() != span["sha256"]:
        raise ValueError(f"{path.name} 数据已变化")
    return [json.loads(line) for line in data.splitlines()]


def examples(rows, raw, goals, edges):
    """Build history before committing the current action. Keep physical history across target edges."""
    times = [s[1] for s in raw]
    history = History()
    previous = None
    segment = 0
    for row in rows:
        t = row["decision_anchor_ns"]
        if previous:
            if (
                previous["commit_check_ns"] >= t
                or row["q_prev_sent_deg"] != previous["q_sent_deg"]
                or row["prev_successful_tick_id"] != previous["tick_id"]
            ):
                raise ValueError("上一拍提交不连续")
            if row["target_segment"] != segment:
                segment += 1
                history.target_edge(row["target_version"])
        goal = goals[segment]
        if (
            row["target_segment"] != segment
            or row["force_target_effective_N"] != goal
            or row["force_target_requested_N"] != goal
            or row["close_sign"] != 1
            or row.get("student_prediction")
            or row.get("rl")
        ):
            raise ValueError("目标或控制来源不符")
        history.observe(row)
        if row["feedback_stage"] == "force_feedback":
            if (
                row["phase_before"] != "FORCE_TRACK"
                or row["phase"] != "FORCE_TRACK"
                or not row["teacher_active"]
                or row["gripper_action_source"] != "teacher"
                or not edges[segment] <= t < edges[segment + 1]
                or row["target_effective_ns"] != edges[segment]
            ):
                raise ValueError("控力来源或生效时间不符")
            (joint,) = row["per_joint_results"]
            if (
                row["action_label_valid"]
                and not row["clip_flags"]
                and not row.get("i_blocked")
                and abs(row["q_after_safety_deg"] - row["q_candidate_deg"]) <= 1e-8
                and joint["candidate_deg"] == joint["clipped_deg"]
            ):
                sent = successful_write(row)
                prefix = raw[bisect_right(times, t - WINDOW_NS) : bisect_right(times, t)]
                state = history.batch(row, prefix)
                yield {
                    "tick": row["tick_id"],
                    "state": state,
                    "target_version": row["target_version"],
                    "target_segment": segment,
                    "target_N": goal,
                    "error_N": goal - row["force_mean_N"],
                    "force_change": np.diff(state.force[0], axis=0),
                    "position_change": np.diff(state.position[0]),
                    "command_change": np.diff(state.command[0]),
                    "write_ns": sent,
                    "action_deg": row["q_sent_deg"] - row["q_prev_sent_deg"],
                    "future_N": future(raw, times, sent, edges[segment + 1]),
                }
        history.commit(row)
        previous = row


def quality(raw, goals, edges):
    """Descriptive errors only. The final 400 ms (or the available shorter segment) is reported separately."""
    times = [r[1] for r in raw]
    for goal, start, end in zip(goals, edges[:-1], edges[1:], strict=True):
        pairs = raw[bisect_left(times, start) : bisect_left(times, end)]
        error = [(left + right) / 2 - goal for _, _, _, left, right in pairs]
        tail = [e for e, pair in zip(error, pairs, strict=True) if pair[1] >= end - 400_000_000]
        yield {
            "target_N": goal,
            "effective_ns": start,
            "duration_s": (end - start) / NS,
            "raw_pairs": len(pairs),
            "expected_pairs": round((end - start) / PERIOD),
            "mae_N": float(np.mean(np.abs(error))) if error else None,
            "overshoot_N": max(0.0, max(error)) if error else None,
            "tail_mae_N": float(np.mean(np.abs(tail))) if tail else None,
            "finger_peaks_N": [max((r[i] for r in pairs), default=None) for i in (3, 4)],
        }


def check(folder):
    folder = Path(folder)
    plan_bytes = (folder.parent / "lock.json").read_bytes()
    plan = json.loads(plan_bytes)
    result = json.loads((folder / "result.json").read_bytes())
    if result["status"] != "complete":
        raise ValueError("当前抓次未完成")
    item = result["item"]
    goals = scheduled_goals(plan, item)
    path = folder.parent / "trace"
    manifest = json.loads((path / "manifest.json").read_bytes())
    meta = manifest["metadata"]
    config = meta["config"]
    uid = manifest["run_uid"]
    if (
        plan["purpose"] != "01-A"
        or result["batch"] != plan["batch"]
        or result["plan_sha256"] != hashlib.sha256(plan_bytes).hexdigest()
        or not 1 <= item["number"] <= plan["count"]
        or item != plan["order"][item["number"] - 1]
        or item["station"] != folder.name
        or result["run_uid"] != uid
        or meta["backend"] != plan["backend"]
        or meta["controller_algorithm"] != "ip"
        or config["runtime"]["object_id"] != plan["object"]
        or config["runtime"]["contact_condition_id"] != plan["placement"]
        or config["runtime"]["joint_names"] != ["gripper"]
        or config["teacher"]["kp_deg_per_N"] != plan["kp"]
        or config["teacher"]["ki_deg_per_N_s"] != plan["ki"]
        or config["initial_position_deg"] != plan["return_limits"]["goal_deg"]
    ):
        raise ValueError("抓次、配置或来源不符")
    # Earlier completed grasps have their own verified unloaded boundary even
    # if a later attempt is interrupted. The final grasp also needs a clean exit.
    if item["number"] == plan["count"] and (
        not manifest["complete"]
        or manifest["terminal_state"] != "DISABLED"
        or not shutdown_confirmed(meta.get("shutdown_evidence"), plan["backend"])
        or (folder.parent / "failure.json").exists()
    ):
        raise ValueError("末抓停机状态未确认")
    rows = read_stream(path / CONTROL_FILE, result["streams"][CONTROL_FILE])
    pairs = read_stream(path / RAW_FILE, result["streams"][RAW_FILE])
    if any(r["run_uid"] != uid for r in rows + pairs):
        raise ValueError("混合会话")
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
    if (
        not raw
        or len(raw) != len(pairs)
        or any(b[0] != a[0] + 1 or b[1] <= a[1] or b[2] < a[2] for a, b in zip(raw, raw[1:], strict=False))
    ):
        raise ValueError("双指原始采样无效或不连续")
    index = {s[0]: s for s in raw}
    if any(j["name"] != "gripper" for row in rows for j in row.get("per_joint_results") or []):
        raise ValueError("检测到额外轴指令")
    rows = [
        r for r in rows if r.get("grasp_number") == item["number"] and r["tick_id"] <= result["returned_tick"]
    ]
    for row in rows:
        pair = index.get(row["force_sequence"])
        if (
            successful_write(row) is None
            or pair is None
            or pair[1:]
            != (
                row["force_timestamp_ns"],
                row["force_arrival_timestamp_ns"],
                row["force_left_N"],
                row["force_right_N"],
            )
            or not pair[1] <= pair[2] <= row["decision_anchor_ns"]
        ):
            raise ValueError("原始力或提交回执不符")
    limits = plan["return_limits"]
    if not rows or (
        rows[-1]["tick_id"] != result["returned_tick"]
        or rows[-1]["grasp_stage"] != "interval"
        or not rows[-1]["position_reached"]
        or rows[-1]["unloaded_pairs"] < 5
        or abs(rows[-1]["q_measured_deg"] - limits["goal_deg"]) > limits["tolerance_deg"]
        or abs(rows[-1]["q_sent_deg"] - limits["goal_deg"]) > 1e-4
        or rows[-1]["q_measured_deg"] != result["returned_deg"]
        or max(abs(rows[-1][k]) for k in ("force_left_N", "force_right_N")) >= limits["unloaded_n"]
    ):
        raise ValueError("回开到位或双指卸载未核实")
    (approach,) = [i for i, r in enumerate(rows) if r.get("event") == "approach"]
    (opening,) = [i for i, r in enumerate(rows) if r.get("event") == "position"]
    active = rows[approach:opening]
    (reset,) = [i for i, r in enumerate(active) if r.get("feedback_stage") == "reset"]
    if (
        not reset
        or any(r["feedback_stage"] != "pre_contact" for r in active[:reset])
        or any(r["feedback_stage"] != "force_feedback" for r in active[reset + 1 :])
        or active[reset]["phase_before"] != "APPROACH"
        or active[reset]["phase"] != "FORCE_TRACK"
        or active[reset]["delta_i_deg"]
        or active[reset]["delta_p_deg"]
        or active[reset]["force_mean_N"] < active[reset]["contact_force_threshold_N"]
    ):
        raise ValueError("接触交接不完整")
    edges = [
        r["decision_anchor_ns"]
        for r in active
        if r.get("event") == "target" or r["feedback_stage"] == "reset"
    ]
    edges.append(rows[opening]["decision_anchor_ns"])
    if len(edges) != len(goals) + 1 or any(
        b - a < round(plan["hold_s"] * NS) for a, b in zip(edges, edges[1:], strict=False)
    ):
        raise ValueError("目标力段与计划不符")
    samples = list(examples(active, raw, goals, edges))
    return {
        "run_uid": uid,
        "grasp": item["number"],
        "backend": plan["backend"],
        "target_N": item["target_N"],
        "targets_N": goals,
        "arm_commands": 0,
        "raw": len(raw),
        "control_rows": len(rows),
        "control_hz": (len(rows) - 1) * NS / (rows[-1]["decision_anchor_ns"] - rows[0]["decision_anchor_ns"]),
        "force_hz": (len(raw) - 1) * NS / (raw[-1][1] - raw[0][1]),
        "quality": list(quality(raw, goals, edges)),
        "labels": len(samples),
        "future_valid": {ms: sum(x["future_N"][ms] is not None for x in samples) for ms in HORIZONS},
        "returned_deg": result["returned_deg"],
    }, samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grasp", type=Path)
    print(json.dumps(check(parser.parse_args().grasp)[0], indent=2))
