"""Offline branch-routing rehearsal on the original Teacher's measured contact and force histories."""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from lerobot.force_control import runtime as runtime_module
from lerobot.force_control.config import SafetyConfig
from lerobot.force_control.runtime import ForceRuntime, RuntimeConfig
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_student.causal import (
    CONTRACT,
    PREDECISION_FIELDS,
    OwnerObservationContext,
)
from lerobot.force_student.inference import load_inference

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "b601-execution-replay-20261201"
sys.path.insert(0, str(PREVIOUS))
from replay_execution import (
    commit_recorded,
    held_annotations,
    inputs_from_row,
    load_recording,
    make_teacher,
)

CONTROL = HERE.parent / "pi0-b601-release-sampling-20261201"
HISTORY = HERE.parent / "pi0-b601-history-learning-20261201"
ARMS = {"A": "current", "B": "concat", "C": "history"}


def parse_requested_force(task):
    # Engineering parser for the two recorded English commands. The model does not emit a numeric force head.
    match = re.fullmatch(
        r"Grasp the (red cap bottle|small plush toy) at ([0-9]+(?:\.[0-9]+)?) N, carry it, set it down stably and then release it\.",
        task,
    )
    if match is None:
        raise ValueError("Unsupported recorded instruction")
    return float(match.group(2))


def student_shadow(meta, controls, model):
    cfg = meta["provenance"]["run_config"]
    task = meta["config"]["task"]
    target = parse_requested_force(task)
    assert target == 5 and target == cfg["teacher"]["force_target_N"]
    from_task = dict(cfg, teacher={**cfg["teacher"], "force_target_N": target})
    teacher = make_teacher({"provenance": {"run_config": from_task}}, controls[0])
    calibration = cfg["b601"]["operator_teleoperation"]["calibration_sha256"]
    context = OwnerObservationContext(
        controls[0]["run_uid"],
        "b601_calibration_sha256:" + calibration,
        round(cfg["safety"]["max_dt_s"] * 1e9),
    )
    model.bind_context(context)
    owner = SimpleNamespace(
        controller=teacher,
        student=model,
        student_mode="student",
        mode="TEACHER",
        config=RuntimeConfig(**cfg["runtime"]),
        safety=SafetySupervisor(SafetyConfig(**cfg["safety"]), cfg["close_sign"]),
        rl_control=None,
        _causal_student=True,
        _shadow_error=None,
    )
    bank = []
    for c in controls:
        assert c["force_target_effective_N"] == target
        owner.event = c["event"]
        owner.epoch = c["epoch"]
        owner.last_tick_start = c["tick_start_ns"]
        proposal = teacher.propose(inputs_from_row(c), force_feedback=False)
        assert (
            str(proposal.phase) == c["phase_before"]
            and str(proposal.next_phase) == c["phase_after"]
        )
        row = {key: c.get(key) for key in PREDECISION_FIELDS}
        # Pass only pre-decision inputs into the native receiver. The historical phase is reconstructed
        # from the real leader and incoming sensor data, not supplied as a feature to pi0.
        row.update(
            phase_before=str(proposal.phase),
            transition=proposal.transition,
            feedback_stage=str(proposal.feedback_stage),
            delta_contact_deg=proposal.delta_contact_deg,
            force_target_effective_N=target,
            student_mode_before="student",
            student_mode="student",
            arm_intent_metadata={"source": "policy"},
            q_candidate_deg=proposal.q_candidate_deg,
        )
        chosen = ForceRuntime._select_gripper_candidate(owner, row, proposal)
        obs = row["student_observation"]
        assert (
            obs["predecision"]["force_target_effective_N"] == target
            and obs["checkpoint_sha256"] == model.identity["sha256"]
        )
        pred = row.get("student_prediction")
        if pred is not None:
            assert (
                row["gripper_action_source"] == "student"
                and row["controller_algorithm"] == "student"
            )
            assert (
                row["delta_i_deg"]
                == row["delta_p_deg"]
                == row["delta_setpoint_deg"]
                == 0
            )
            assert chosen.q_candidate_deg == pred["candidate_deg"]
            assert 1 <= pred["history_count"] <= 20 and np.isfinite(
                pred["candidate_deg"]
            )
        reset = proposal.feedback_stage.value == "reset"
        if reset:
            assert pred is None and row["gripper_action_source"] == "transition"
        bank.append(
            {
                "feedback": None if pred is None else pred["candidate_deg"],
                "window": obs["window_sha256"],
                "count": obs["count"],
                "reset": chosen.q_candidate_deg if reset else None,
            }
        )
        model.finish(
            {**row, "phase": str(proposal.next_phase), "send_status": c["send_status"]}
        )
        commit_recorded(teacher, proposal, c)
    return bank, {
        "instruction": task,
        "target_N": target,
        "target_source": "restricted recorded-English template parser",
        "shadow_feedback_candidates": sum(x["feedback"] is not None for x in bank),
        "local_reset_frames": [i for i, x in enumerate(bank) if x["reset"] is not None],
        "max_history_count": max(x["count"] for x in bank),
        "coordinate_token": context.coordinate_token,
    }


def load_arm(arm, key, n):
    field = ARMS[arm]
    if arm == "B":
        action = HERE / f"joint_concat_{key}.npz"
        mode = HERE / f"concat_{key}.npz"
    else:
        action = PREVIOUS / f"joint_{key}.npz"
        mode = (
            CONTROL / f"mode_{key}.npz"
            if arm == "A"
            else HISTORY / f"history_{key}.npz"
        )
    with np.load(action, allow_pickle=False) as z:
        q = z[field]
        origins = z["source_frame"]
        np.testing.assert_array_equal(origins, np.arange(n) // 50 * 50)
        assert z["joint_names"][-1] == "gripper.pos"
        if arm == "B":
            sig = str(z["signature"])
    with np.load(mode, allow_pickle=False) as z:
        p = z["probabilities"][1] if arm == "A" else z["probabilities"]
        if arm == "B":
            assert str(z["signature"]) == sig
    assert q.shape == (n, 7) and p.shape == (n, 50)
    return q, p[origins, np.arange(n) - origins], origins


def route(goals, hold, local):
    result = goals.copy().astype(np.float64)
    if local["reset"] is not None:
        source = "local_contact_reset"
        result[6] = local["reset"]
    elif not hold:
        source = "brain_follow"
    elif local["feedback"] is not None:
        source = "frozen_student"
        result[6] = local["feedback"]
    else:
        return "hold_without_local_feedback_window", None
    np.testing.assert_array_equal(result[:6], goals[:6])
    assert np.isfinite(result).all()
    return source, result


def check_packet(goals, prob, local, source_ns, tick_ns, send_ns, ttl_ns):
    assert source_ns <= tick_ns <= send_ns
    if send_ns - source_ns > ttl_ns:
        return "expired", None
    return route(goals, prob >= 0.5, local)


def whole_rehearsal(q, p, origins, frames, controls, bank, ttl_ns, arm, ann, rows):
    stats = Counter()
    n = len(frames)
    chunks_with_discarded_release = set()
    key = ann["run"]
    air0, air1 = int(ann["air_start"]), int(ann["air_stop_exclusive"])
    air = Counter()
    first_expired = None
    full_vectors = 0
    contact_reset_admissions = []
    for t in range(n):
        anchor = int(origins[t])
        hold = bool(p[t] >= 0.5)
        origin_ns = frames[anchor]["decision_anchor_ns"]
        now = frames[t]["decision_anchor_ns"]
        send = controls[t]["send_start_ns"]
        source, goals = check_packet(q[t], p[t], bank[t], origin_ns, now, send, ttl_ns)
        if bank[t]["reset"] is not None:
            contact_reset_admissions.append(
                {
                    "frame": t,
                    "request_age_ms": (send - origin_ns) / 1e6,
                    "source": source,
                }
            )
        if source == "expired" and first_expired is None:
            first_expired = t
        if source == "expired" and t > anchor and p[t - 1] >= 0.5 and not hold:
            chunks_with_discarded_release.add(anchor)
            stats["expired_planned_hold_to_follow_offsets"] += 1
        if source == "expired":
            assert goals is None
            if not hold:
                stats["expired_follow_slots"] += 1
        elif goals is not None:
            full_vectors += 1
            assert source != "brain_follow" or goals[6] == q[t, 6]
            assert source != "frozen_student" or goals[6] == bank[t]["feedback"]
        stats[source] += 1
        if air0 <= t < air1:
            air[source] += 1
        rows.append(
            {
                "run": key,
                "arm": arm,
                "frame": t,
                "source_frame": anchor,
                "source_anchor_ns": origin_ns,
                "decision_anchor_ns": now,
                "send_start_ns_proxy": send,
                "age_at_send_ms": (send - origin_ns) / 1e6,
                "requested_hold": int(hold),
                "routing_result": source,
                "six_arm_source": "brain" if goals is not None else "",
                "brain_gripper_goal_deg": float(q[t, 6]),
                "local_gru_candidate_deg": bank[t]["feedback"],
                "routed_gripper_goal_deg": float(goals[6]) if goals is not None else "",
                "shadow_student_window_sha256": bank[t]["window"]
                if source == "frozen_student"
                else "",
                **{
                    f"routed_joint_{i}_deg": float(goals[i])
                    if goals is not None
                    else ""
                    for i in range(6)
                },
            }
        )
    return {
        "n_slots": n,
        "counts": dict(stats),
        "air_counts": dict(air),
        "matched_six_brain_axes": full_vectors,
        "first_expired_frame_with_no_refill_until_50": first_expired,
        "independent_slot_at_recorded_contact_reset": contact_reset_admissions,
        "chunks_with_expired_hold_to_follow": sorted(chunks_with_discarded_release),
    }


def measured_rehearsal(timing, episodes):
    packets = []
    outputs = {(o["arm"], o["run_uid"], o["frame"]): o for o in timing["outputs"]}
    for r in timing["requests"]:
        key = r["run_uid"][:8]
        if key not in episodes:
            continue
        meta, fr, ctrl, bank = episodes[key]
        arm = r["arm"]
        frame = r["frame"]
        out = outputs[arm, r["run_uid"], frame]
        source = out["origin_anchor_ns"]
        assert source == fr[frame]["decision_anchor_ns"]
        ttl = round(float(r["ttl_ms"]) * 1e6)
        assert (r["duration_ms"] <= r["ttl_ms"]) == r["response_within_ttl"]
        assert ttl == round(
            meta["provenance"]["run_config"]["runtime"]["command_ttl_ms"] * 1e6
        )
        slot = r["first_eligible_action_slot"]
        if slot is None:
            status = (
                "no_eligible_execution_slot"
                if r["response_within_ttl"]
                else "expired_at_return"
            )
            routed = False
        else:
            t = frame + slot
            assert int(slot) >= 0 and fr[t]["decision_anchor_ns"] - source <= ttl
            status, q = check_packet(
                np.asarray(out["joint_goals_deg"][slot]),
                out["p_hold"][slot],
                bank[t],
                source,
                fr[t]["decision_anchor_ns"],
                ctrl[t]["send_start_ns"],
                ttl,
            )
            routed = q is not None
        packets.append(
            {
                "arm": arm,
                "run": key,
                "frame": frame,
                "repeat": r["repeat"],
                "duration_ms": r["duration_ms"],
                "response_within_ttl": r["response_within_ttl"],
                "first_eligible_action_slot": slot,
                "result": status,
                "assembled_shadow_candidate": routed,
            }
        )
    return {
        "requests": packets,
        "n": len(packets),
        "candidates": sum(r["assembled_shadow_candidate"] for r in packets),
        "note": "Measured CPU-input-to-CPU-output compute, no camera decode or network. Compared independently at each measured origin only.",
    }


def handoff_report(results):
    counts = results["episodes"]
    timing = results["measured_request_shadow"]
    lines = [
        "# 大脑和本地夹爪控制交接的离线复核",
        "",
        (
            "沿用两次真实抓放的接触状态、双指测力、实测关节和上次实际发送的夹爪位置。"
            "先用原本地控制器复现接触和首次重置，再把同一份大脑计划的六轴目标、夹爪目标和逐步保力位放进影子接收器。"
            "两条原始英文任务中的 5 N 由限定模板读出并送到冻结小脑。这个数字没有使用第二次人工输入。"
        ),
        "",
        (
            "在有效期内，跟随位选用大脑的夹爪角度，保力位在本地有有效反馈窗口时选用冻结 GRU 的夹爪建议。"
            "有效的首次接触重置按原合同优先。输出一个七轴候选时，六个臂轴逐值等于同一份大脑指令。"
            "模型的动作和模式共享原观察时间戳。指令过期时，该槽没有新的六轴、夹爪目标或松手请求。"
        ),
        "",
        "| 录像 | 版本 | 完整七轴候选 | 其中 GRU 夹爪 | 其中大脑跟随夹爪 | 本地接触重置 | 过期槽 | 新鲜保力但没有本地反馈窗 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, episode in counts.items():
        for arm, v in episode["arms"].items():
            c = v["counts"]
            lines.append(
                f"| {'瓶子' if key == '7816e7b8' else '玩偶'} | {arm} | {v['matched_six_brain_axes']} | "
                f"{c.get('frozen_student', 0)} | {c.get('brain_follow', 0)} | {c.get('local_contact_reset', 0)} | "
                f"{c.get('expired', 0)} | {c.get('hold_without_local_feedback_window', 0)} |"
            )
    lines.extend(
        [
            "",
            (
                "表中 A 读当前夹力，B 将历史拼入状态，C 使用独立历史 token。按原录像帧号每 50 拍才发起一份新计划，"
                "这里先假设推理即时完成。每个执行槽仍在实录发送起点核对 200 毫秒有效期。"
                "两段的第 0 帧计划到第 10 帧已过期。瓶子的实际接触重置帧落在过期槽内，玩偶的重置帧落在有效槽内。"
                "后面仍逐槽核对候选，以检查各分支的数据流。实机 Owner 在必需的指令过期时会走故障处理，"
                "所以这些计数不能连成一次成功执行轨迹。"
            ),
            "",
            "瓶子原轨迹有 268 拍、玩偶有 230 拍形成了有效的原生反馈候选。每次推理使用决策时已到达的真实传感器读数，"
            "最多保留 20 拍。两段都使用同一冻结权重，其 SHA256 为 `"
            + results["frozen_student_sha256"]
            + "`。",
        ]
    )
    if timing is not None:
        lines.extend(
            [
                "",
                (
                    f"另外单独检查了 {timing['n']} 个实测请求。按各自的实测返回耗时和固定源时间戳，"
                    f"其中 {timing['candidates']} 个能在相应原始执行槽组装出有效七轴候选。"
                    "这个结果只覆盖计时的请求。计时从已解码输入到返回 CPU 的输出，未加入未测得的相机、网络和设备发送耗时。"
                ),
            ]
        )
    lines.extend(
        [
            "",
            (
                "这次复核产生的是安全检查之前的候选。没有发送任何设备命令，也没有把模型动作后的机械状态或夹力变化当成实测。"
                "局部接触阶段取自真实示范的控制器回放，候选是否能安全举起物体、是否跟踪未见目标力仍需独立实物试次。"
                "[逐槽路由记录](shadow_handoff_frames.csv) · [模型身份、时效和接触复核](shadow_handoff.json)"
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main(stage_ac):
    torch.set_num_threads(1)
    repo = Path(runtime_module.__file__).resolve().parents[3]
    settings = json.loads(
        (repo / "b601_student_default.json").read_text(encoding="utf-8")
    )
    weight = (repo / settings["checkpoint"]).resolve()
    model = load_inference(weight, history_contract=CONTRACT)
    assert model.identity["sha256"] == settings["sha256"]
    episodes = {}
    details = {}
    rows = []
    for ann in held_annotations():
        key = ann["run"]
        meta, frames, controls = load_recording(ann)
        bank, summary = student_shadow(meta, controls, model)
        episodes[key] = meta, frames, controls, bank
        ttl = round(meta["provenance"]["run_config"]["runtime"]["command_ttl_ms"] * 1e6)
        by_arm = {}
        for arm in ("A", "C") if stage_ac else ("A", "B", "C"):
            q, p, origin = load_arm(arm, key, len(frames))
            by_arm[arm] = whole_rehearsal(
                q, p, origin, frames, controls, bank, ttl, arm, ann, rows
            )
        details[key] = {"student": summary, "ttl_ms": ttl / 1e6, "arms": by_arm}
    timing_path = HERE / "timed_mode_freshness.json"
    measured = (
        measured_rehearsal(json.loads(timing_path.read_text()), episodes)
        if timing_path.exists()
        else None
    )
    results = {
        "frozen_student_sha256": model.identity["sha256"],
        "frozen_student_contract": CONTRACT,
        "student_features": model.identity["features"],
        "episodes": details,
        "measured_request_shadow": measured,
        "source_and_scope": {
            "student_basis": "Original contact/reset/feedback phases replayed with actual leader, observed q_prev_sent and measured force; the native causal Student computes shadow candidates on those same recorded windows and the actual target is taken from the original language. Physical feedback and prior sent actions always follow the human demo.",
            "slot_rehearsal": "Assume the model output is available at its original observation. Slot-aligned mode and seven targets share source_frame; 200ms TTL checked at logged send start. Once old, no new six axes, gripper, or release is generated from that packet. We still analyze later slots independently; this does not bypass or simulate actual Owner's stale-intent fault.",
            "priority": "Native contact reset takes precedence on its own recorded tick. For fresh HOLD a valid native Student force-feedback window is required. For fresh FOLLOW, forward brain gripper. Six joints always use the same brain packet. Result is a pre-Safety candidate, not an actual submission.",
            "deployment": "Offline replay only. No robot/network writes. Manual task parsing to a numeric target is an explicitly limited engineering baseline. Physics, changed future observations, hardware acknowledgement, and real startup are not reproduced.",
        },
    }
    if stage_ac:
        print(json.dumps(details, indent=2))
        return
    with (HERE / "shadow_handoff.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    with (HERE / "shadow_handoff_frames.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (HERE / "HANDOFF.md").write_text(handoff_report(results), encoding="utf-8")
    print(
        {k: {a: v["counts"] for a, v in e["arms"].items()} for k, e in details.items()}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-ac", action="store_true")
    main(p.parse_args().check_ac)
