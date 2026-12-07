"""只读复算方案评审使用的旧示范标签、退出条件和本机时序."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from lerobot.force_control.config import TeacherConfig
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_control.types import ContactReference, ControlInputs, ForceObservation, PolicyGripperIntent

OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"


def read_rows(path):
    """按保存顺序读取原生 JSONL 记录."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def policy_inputs(row, gripper_goal):
    """在记录的决策时刻构造一步策略输入，沿用原力和关节观测."""
    anchor = row["decision_anchor_ns"]
    return ControlInputs(
        now_ns=anchor,
        dt_control_s=row["dt_control_s"],
        q_measured_deg=row["q_measured_deg"],
        q_prev_sent_deg=row["q_prev_sent_deg"],
        force=ForceObservation(
            row["force_left_N"],
            row["force_right_N"],
            row["force_timestamp_ns"],
            row["force_arrival_timestamp_ns"],
            row["force_sequence"],
        ),
        joint_received_ns=row["joint_receive_timestamp_ns"],
        joint_sequence=row["joint_receive_sequence"],
        policy_intent=PolicyGripperIntent(float(np.float32(gripper_goal)), row["tick_id"], anchor),
    )


def check_episode(root, manifest, main_actions, gripper_index):
    """在同一条已记录轨迹上替换意图输入，只调用实际退出判据."""
    capture = root / "teacher" / manifest["episode_uid"]
    cfg = manifest["provenance"]["run_config"]
    candidates = ("submitted", "operator_intent")
    controllers = {k: ForceTeacher(TeacherConfig(**cfg["teacher"]), cfg["close_sign"]) for k in candidates}
    controls = {
        r["tick_id"]: r for r in read_rows(capture / "control.jsonl") if r["send_status"] == "submitted"
    }
    count = 0
    last_tick = None
    last_anchor = None
    first_trigger = None
    events = []
    gaps_deg = []
    for frame in read_rows(capture / "frames.jsonl"):
        tick = frame["control_tick_id"]
        row = controls[tick]
        anchor = row["decision_anchor_ns"]
        assert anchor == frame["decision_anchor_ns"] and row["phase_after"] == frame["teacher_phase"]
        assert last_tick is None or (tick > last_tick and anchor > last_anchor)
        if first_trigger is not None:
            assert tick == last_tick + 1, "接触段缺帧，不能核对首次触发拍"
        last_tick, last_anchor = tick, anchor
        count += 1
        submitted = row["submitted_action"]["gripper.pos"]
        assert frame["action_deg"][gripper_index] == submitted
        label = main_actions[frame["frame_index"]]
        assert label == float(np.float32(submitted)), "主表与控制日志的夹爪目标不一致"
        nominal = row["arm_intent"]["gripper.pos"]
        if row["phase_after"] == "FORCE_TRACK":
            gaps_deg.append(abs(label - nominal))

        opened = (row["phase_before"], row["phase_after"]) == ("FOLLOW", "FORCE_TRACK")
        exited = (row["phase_before"], row["phase_after"]) == ("FORCE_TRACK", "FOLLOW_WAIT_CLEAR")
        if opened:
            assert first_trigger is None
            first_trigger = dict.fromkeys(candidates)
        if first_trigger is None:
            continue
        for key, value in (("submitted", label), ("operator_intent", nominal)):
            teacher = controllers[key]
            inputs = policy_inputs(row, value)
            if opened:
                teacher._contact_reference = ContactReference(
                    timestamp_ns=anchor,
                    leader_gripper_deg=None,
                    leader_raw_gripper_deg=None,
                    leader_sequence=None,
                    leader_captured_ns=None,
                    follower_gripper_deg=inputs.q_measured_deg,
                    q_prev_sent_deg=inputs.q_prev_sent_deg,
                    policy_intent=inputs.policy_intent,
                )
            elif first_trigger[key] is None and teacher._opening_past_contact(inputs):
                first_trigger[key] = (tick, anchor)
            teacher._last_leader_inputs = inputs
        if exited:
            event = {"recorded_exit_tick": tick}
            for key, triggered in first_trigger.items():
                event[key] = (
                    None
                    if triggered is None
                    else {
                        "tick": triggered[0],
                        "lead_s": round((anchor - triggered[1]) / 1e9, 5),
                    }
                )
            events.append(event)
            first_trigger = None
    assert first_trigger is None, "存在未闭合的接触段"
    assert count == manifest["frame_count"] == len(main_actions)
    return {
        "root": root.name,
        "episode": manifest["episode_index"],
        "uid": manifest["episode_uid"],
        "frames": count,
        "track_frames": len(gaps_deg),
        "median_abs_intent_gap_deg": round(float(np.median(gaps_deg)), 3),
        "events": events,
    }


def check_training_labels():
    """按真实 episode 和帧索引关联 Parquet 主表与两个历史数据根的控制日志."""
    episodes = []
    for root_name in ("teacher_bottle_grasp_3n_home_20261103", "teacher_bottle_grasp_5n_home_20261103"):
        root = OUTPUTS / root_name
        capture = json.loads((root / "meta/teacher_capture.json").read_text(encoding="utf-8"))
        gripper_index = capture["joint_order"].index("gripper")
        actions = defaultdict(dict)
        for part in sorted((root / "data").rglob("*.parquet")):
            for row in pq.read_table(part, columns=["episode_index", "frame_index", "action"]).to_pylist():
                actions[row["episode_index"]][row["frame_index"]] = row["action"][gripper_index]
        for part in sorted((root / "meta/teacher_episodes").glob("*.json")):
            manifest = json.loads(part.read_text(encoding="utf-8"))
            episodes.append(check_episode(root, manifest, actions[manifest["episode_index"]], gripper_index))
    return episodes


def check_timing(run_id):
    """按预测拍和完整提交拍各自的分母汇总一个运行段的时序."""
    metrics = defaultdict(list)
    status = Counter()
    identifiers = set()
    misses = Counter()
    last_start = None
    for row in read_rows(OUTPUTS / "force_teacher_tuning" / run_id / "run/stream/control.jsonl"):
        status[row["send_status"]] += 1
        identifiers.add((row["object_id"], row["contact_condition_id"]))
        for field in ("deadline_miss", "soft_deadline_miss"):
            misses[field] += int(row.get(field) is True)
        if prediction := row.get("student_prediction"):
            metrics["inference_ms"].append(prediction["inference_ms"])
        if row["send_status"] != "submitted":
            last_start = None
            continue
        end = row["send_end_ns"]
        anchor = row["decision_anchor_ns"]
        start = row["tick_start_ns"]
        metrics["send_ms"].append((end - row["send_start_ns"]) / 1e6)
        metrics["anchor_to_sent_ms"].append((end - anchor) / 1e6)
        metrics["joint_age_at_anchor_ms"].append((anchor - row["joint_receive_timestamp_ns"]) / 1e6)
        metrics["force_age_at_anchor_ms"].append((anchor - row["force_timestamp_ns"]) / 1e6)
        if last_start is not None:
            metrics["adjacent_tick_gap_ms"].append((start - last_start) / 1e6)
        last_start = start
    result = {}
    for key, values in metrics.items():
        percentiles = np.round(np.percentile(values, [50, 95, 99, 100]), 4).tolist()
        result[key] = dict(zip(("p50", "p95", "p99", "max"), percentiles, strict=True))
        result[key]["n"] = len(values)
    return {
        "run": run_id,
        "send_status": dict(status),
        "deadline_flags": dict(misses),
        "object_and_condition": sorted(identifiers),
        "metrics": result,
    }


if __name__ == "__main__":
    report = {
        "legacy_episodes": check_training_labels(),
        "dynamic_20s": check_timing("1a24b381947649adba77335459de2567"),
        "static_180s": check_timing("49269781d41e42e3920aedec9ad921e3"),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
