"""Score the fixed current-force / state-concatenated / independent-token comparison."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
HISTORY = RUNS / "pi0-b601-history-learning-20261201"
CONTROL = RUNS / "pi0-b601-release-sampling-20261201"
EXEC = RUNS / "b601-execution-replay-20261201"
sys.path[:0] = [str(HISTORY), str(EXEC)]
from replay_execution import (
    consume_horizon,
    held_annotations,
    load_recording,
    mode_score,
)
from score_history import OBJECTS, H, metrics, read_rows, save_rows
from score_joint_queue import simulate

NAMES = {"A": "A 当前夹力", "B": "B 历史拼入状态", "C": "C 独立历史输入"}
ARCHIVED_ARMS = {"A": "current", "C": "history"}
SENSITIVITY_PROTOCOL = {
    "version": 1,
    "cohort": "Use exactly the frozen primary hold_from_hold_refill mask.",
    "comparison": "Freeze the measured gripper opening q_measured_deg at the same chunk origin for all subsequent targets in that chunk. Verify it is the measurement in the public state. Compute mean absolute error in degrees against the same successful demonstration commands.",
    "purpose": "Secondary comparison using exclusively a scalar seen by all policies. Preserve the official keep-last-submitted baseline and primary protocol.",
}
PROTOCOL = {
    "version": 1,
    "units": "absolute gripper goal in physical degrees",
    "outcome": "Mean absolute difference from successful demonstration gripper command, per held-out recording. Smaller is better.",
    "scope": "Synchronous 50-action queue refilled at 0,50,...; one output for each genuine recorded tick until episode end. No padded slots and no duplicate overlaps.",
    "primary": "Only valid Teacher force-control targets where every tick from the plan origin through target already has phase_before == phase_after == FORCE_TRACK, gripper_action_source==teacher and valid action/force-control labels. Excludes initial contact reset and release.",
    "persistence": "Hold q_prev_sent_deg from the source/decision frame for the whole chunk. This is the last successfully submitted goal known when the model makes its prediction. Never use future demonstration actions to refresh the baseline inside the chunk.",
    "available_observations": "The runtime has a memory of the last submitted target. The three policies see the measured gripper position as part of the joint observations. The constant target is a deployable controller reference.",
    "secondary": [
        "All Teacher-owned steady force-control target ticks under same actual queue, including chunks predicted before contact.",
        "Same hold-origin refill ticks at offset 0; compare all methods and the one-step keep-last control at exactly these ticks.",
    ],
    "mode": "Hold probability >=0.5; measure first-entry and first-exit error, any early exits, visibly airborne frame-wise HOLD, erroneous entire-in-air forecasts, and release at confirmed settled phase using previously frozen annotations.",
    "controller": "Replay ForceTeacher.propose/commit with predicted absolute joint goals on recorded proprioception and force. Assume each queued step accepted; no physical rollout, inferred transport delay or safety-envelope replay.",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def tensor_signature(path):
    digest = hashlib.sha256()
    for name, arr in sorted(load_file(path).items()):
        digest.update(name.encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def trained_probe():
    probe = read_json(HERE / "trained_history_probe.json")
    assert (
        probe["n_early_pairs"],
        probe["n_recent_pairs_held_fixed"],
        probe["fixed_noise"],
    ) == (580, 20, 417)
    sample_ids = {
        ("7816e7b8", 522),
        ("7816e7b8", 656),
        ("9d6d8602", 567),
        ("9d6d8602", 682),
    }
    stats = {}
    for arm in ("B", "C"):
        records = [r for r in probe["records"] if r["arm"] == arm]
        repeats = {
            (r["run_uid"][:8], r["frame"]): r
            for r in records
            if r["condition"] == "repeat"
        }
        swaps = {
            (r["run_uid"][:8], r["frame"]): r
            for r in records
            if r["condition"] == "exchange"
        }
        assert set(repeats) == set(swaps) == sample_ids
        assert all(
            r["max_abs_p_hold"]
            == r["max_abs_gripper_deg"]
            == r["max_abs_six_arm_deg"]
            == 0
            for r in repeats.values()
        )
        stats[arm] = {
            "frames": len(swaps),
            "score_changed_beyond_repeat": sum(
                r["max_abs_p_hold"] > repeats[k]["max_abs_p_hold"]
                for k, r in swaps.items()
            ),
            "changed_current_decisions": sum(
                r["current_mode_flipped"] for r in swaps.values()
            ),
        }
    return stats


def verify_training(final):
    reference = read_rows(CONTROL / "new_training.csv")
    a = read_json(CONTROL / "new_train.json")
    c = read_json(HISTORY / "training.json")
    schedules = {"C": read_rows(HISTORY / "history_training.csv")}
    records = {"A": a, "C": c}
    files = {
        "A": CONTROL / "new_heads.safetensors",
        "C": HISTORY / "history_heads.safetensors",
    }
    if final:
        records["B"] = read_json(HERE / "training.json")
        schedules["B"] = read_rows(HERE / "b_training.csv")
        files["B"] = HERE / "b_heads.safetensors"
    assert {uid["run_uid"] for uid in held_annotations()}.isdisjoint(
        {x["run_uid"] for x in reference}
    )
    crossed = {x["run_uid"] for x in reference if int(x["crosses_release"])}
    assert len(crossed) == 8 and sum(int(x["crosses_release"]) for x in reference) == 66
    common = (
        "step",
        "run_uid",
        "frame",
        "draw",
        "crosses_release",
        "valid_steps",
        "hold_steps",
    )
    schedule_sha = hashlib.sha256((CONTROL / "sampling.csv").read_bytes()).hexdigest()
    for arm, rec in records.items():
        sig = rec["final_parameter_sha"] if arm == "A" else rec["head_signature"]
        initial = (
            rec["initial_parameter_sha"]
            if arm == "A"
            else rec["common_base_initial_sha"]
        )
        assert (
            rec["updates"] == len(reference) == 512
            and rec["schedule_sha"] == schedule_sha
        )
        assert (
            tensor_signature(files[arm]) == sig
            and initial == a["initial_parameter_sha"]
        )
        if arm == "A":
            continue
        assert set(rec["training_release_runs"]) == crossed
        for original, trial in zip(reference, schedules[arm], strict=True):
            assert all(original[k] == trial[k] for k in common)
            assert float(original["lr"]) == float(trial["lr"])
    if final:
        b = records["B"]
        assert b["encoder_param_initial_sha"] == c["encoder_param_initial_sha"]
        assert b["parameters"] == c["parameters"]
        assert b["init_encoder_file_sha"] == c["init_encoder_file_sha"]
        assert b["encoder_param_initial_sha"] != b["encoder_param_final_sha"]
        assert b["nonzero_encoder_gradient_steps"] > 0
        for first, second in zip(schedules["B"], schedules["C"], strict=True):
            for key in ("history_samples", "has_token"):
                assert first[key] == second[key]
    return records


def mode_inputs(ann, truth, records):
    k = ann["run"]
    paths = {
        "A": CONTROL / f"mode_{k}.npz",
        "C": HISTORY / f"history_{k}.npz",
        "B": HERE / f"concat_{k}.npz",
    }
    out = {}
    for arm in records:
        with np.load(paths[arm], allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw["truth"], truth)
            p = raw["probabilities"][1] if arm == "A" else raw["probabilities"]
            assert (
                p.shape == (len(truth), H)
                and np.isfinite(p).all()
                and ((p >= 0) & (p <= 1)).all()
            )
            if arm == "B":
                audit = read_json(HERE / f"evaluation_{k}.json")
                assert str(raw["run_uid"]) == audit["run_uid"] == ann["run_uid"]
                assert (
                    audit["frames"] == len(truth)
                    and audit["max_reference_delta"] < 5e-5
                )
                assert (
                    str(raw["signature"])
                    == audit["head_signature"]
                    == records["B"]["head_signature"]
                )
            out[arm] = p
    return out


def joint_inputs(ann, origins, records):
    k = ann["run"]
    out = {}
    for filename, keys in [
        (EXEC / f"joint_{k}.npz", ARCHIVED_ARMS),
        (HERE / f"joint_concat_{k}.npz", {"B": "concat"}),
    ]:
        if not all(arm in records for arm in keys):
            continue
        with np.load(filename, allow_pickle=False) as archive:
            assert str(archive["run_uid"]) == ann["run_uid"] and archive[
                "joint_names"
            ].tolist() == [
                "shoulder_pan.pos",
                "shoulder_lift.pos",
                "elbow_flex.pos",
                "wrist_flex.pos",
                "wrist_yaw.pos",
                "wrist_roll.pos",
                "gripper.pos",
            ]
            np.testing.assert_array_equal(archive["source_frame"], origins)
            for arm, key in keys.items():
                q = archive[key]
                assert q.shape == (len(origins), 7) and np.isfinite(q).all()
                if arm == "B":
                    assert str(archive["signature"]) == records["B"]["head_signature"]
                out[arm] = q
    return out


def trajectory_masks(frames, controls, origins):
    target = np.array([c["q_sent_deg"] for c in controls])
    prev = np.array([c["q_prev_sent_deg"] for c in controls])
    np.testing.assert_array_equal(prev[1:], target[:-1])
    assert all(
        c["prev_successful_tick_id"] == p["tick_id"]
        for c, p in zip(controls[1:], controls[:-1], strict=True)
    )
    np.testing.assert_array_equal(target, [f["action_deg"][-1] for f in frames])
    np.testing.assert_array_equal(
        target, [c["submitted_action"]["gripper.pos"] for c in controls]
    )
    valid = np.array(
        [
            f["action_valid"]
            and c["action_label_valid"]
            and c["send_status"] == "submitted"
            for f, c in zip(frames, controls, strict=True)
        ]
    )
    assert valid.all()
    steady = valid & np.array(
        [
            c["phase_before"] == c["phase_after"] == "FORCE_TRACK"
            and c["gripper_action_source"] == "teacher"
            and c["label_valid"]
            for c in controls
        ]
    )
    prefix = np.r_[0, np.cumsum(~steady)]
    indices = np.arange(len(controls))
    steady_for_entire_prefix = (prefix[indices + 1] - prefix[origins]) == 0
    masks = {
        "hold_from_hold_refill": steady_for_entire_prefix,
        "all_teacher_hold": steady,
        "hold_refill_first_step": steady & (indices == origins),
    }
    return target, prev[origins], masks


def trajectory_score(target, predictions, origins, masks):
    scores = {}
    for cohort, mask in masks.items():
        assert mask.any()
        mae = {
            name: float(np.abs(values[mask] - target[mask]).mean())
            for name, values in predictions.items()
        }
        scores[cohort] = {
            "frames": int(mask.sum()),
            "distinct_refills": int(np.unique(origins[mask]).size),
            "mean_absolute_error_deg": mae,
            "difference_from_keep_last_deg": {
                k: e - mae["hold_last"] for k, e in mae.items() if k != "hold_last"
            },
        }
    return scores


def score_episode(ann, records, archived_mode, archived_gate, archived_schedules):
    k = ann["run"]
    meta, frames, controls = load_recording(ann)
    n = len(controls)
    origins = np.arange(n) // H * H
    truth = np.array([c["phase_after"] == "FORCE_TRACK" for c in controls])
    stamps = np.array([c["decision_anchor_ns"] for c in controls])
    force = np.array([c["force_mean_N"] for c in controls])
    p = mode_inputs(ann, truth, records)
    q = joint_inputs(ann, origins, records)
    air = np.arange(int(ann["air_start"]), int(ann["air_stop_exclusive"]) - H + 1)
    full = np.flatnonzero(
        np.lib.stride_tricks.sliding_window_view(truth, H).all(axis=1)
    )
    common = full[p["A"][full, 0] >= 0.5]
    target, keep_last, masks = trajectory_masks(frames, controls, origins)
    predictions = {
        "hold_last": keep_last,
        **{arm: positions[:, -1] for arm, positions in q.items()},
    }
    scores = trajectory_score(target, predictions, origins, masks)
    measured = np.array([c["q_measured_deg"] for c in controls], dtype=float)
    np.testing.assert_array_equal(measured, [f["state_deg"][-1] for f in frames])
    fixed_measured = measured[origins]
    primary = masks["hold_from_hold_refill"]
    measured_mae = float(np.abs(fixed_measured[primary] - target[primary]).mean())
    modes, gates, queued = {}, {}, {}
    gate_rows = {}
    queued_ps = {}
    for arm, pr in p.items():
        sc, _ = metrics(pr, truth, ann, stamps, force, common, air, full)
        modes[arm] = sc
        sampled, src, off = consume_horizon(pr, H)
        np.testing.assert_array_equal(src, origins)
        qs = mode_score(sampled, ann, src, off, stamps)
        queued[arm] = qs
        queued_ps[arm] = sampled
        gate, steps = simulate(ann, meta, controls, q[arm])
        gate_rows[arm] = steps
        gates[arm] = gate
        if arm in ARCHIVED_ARMS:
            original = ARCHIVED_ARMS[arm]
            assert sc == archived_mode["models"][original]
            assert qs == archived_schedules["models"][original]["queued_50"]
            assert gate == archived_gate["arms"][original]
    rows = []
    for t in range(n):
        row = {
            "run": k,
            "frame": t,
            "chunk_origin": int(origins[t]),
            "true_hold": int(truth[t]),
            "true_gripper_goal_deg": float(target[t]),
            "hold_last_at_origin_deg": float(keep_last[t]),
            "measured_at_origin_deg": float(fixed_measured[t]),
            **{name: int(mask[t]) for name, mask in masks.items()},
        }
        for arm in records:
            row.update(
                {
                    f"{arm}_hold_now": float(p[arm][t, 0]),
                    f"{arm}_queued_hold_probability": float(queued_ps[arm][t]),
                    f"{arm}_queued_gripper_deg": float(predictions[arm][t]),
                    f"{arm}_gate_phase_after": gate_rows[arm][t]["phase_after"],
                }
            )
        rows.append(row)
    return {
        "run_uid": ann["run_uid"],
        "frames": n,
        "human_contact": int(ann["teacher_hold_on"]),
        "human_release": int(ann["teacher_effective_open"]),
        "air_interval": [int(ann["air_start"]), int(ann["air_stop_exclusive"])],
        "visually_settled_frame": int(ann["stable_start"]),
        "modes": modes,
        "queued_mode_counterfactual": queued,
        "joint_gate": gates,
        "trajectory": scores,
        "measured_position_sensitivity": {
            "cohort": "hold_from_hold_refill",
            "frames": int(primary.sum()),
            "hold_measured_at_origin_mae_deg": measured_mae,
            "model_minus_hold_measured_mae_deg": {
                arm: scores["hold_from_hold_refill"]["mean_absolute_error_deg"][arm]
                - measured_mae
                for arm in records
            },
        },
    }, rows


def event_description(ann, gate):
    exits = gate["hold_exits"]
    if not gate["hold_entries"]:
        return "全片未进入保力"
    if not exits:
        return "进入保力后，到片尾都没有退出"
    event = exits[0]
    air0, air1 = ann["air_interval"]
    if event < air0:
        position = "可确认搬运段之前"
    elif event < air1:
        position = "搬运途中"
    elif event < ann["visually_settled_frame"]:
        position = "搬运标注结束、画面判稳之前"
    else:
        position = "画面判稳后"
    return f"第 {event} 帧退出，{position}"


def mode_time(m):
    if m["first_release_frame"] is None:
        return (
            "示范保力时未进入保力"
            if m["first_held_frame"] is None
            else "进入保力后一直没有退出"
        )
    lag = m["first_release_error_ms"] / 1000
    return (
        f"第 {m['first_release_frame']} 帧，{'早' if lag < 0 else '晚'} {abs(lag):.2f} 秒"
        if lag
        else f"第 {m['first_release_frame']} 帧，与示范同时"
    )


def report(result):
    episodes = result["episodes"]
    lines = [
        "# 双指力历史三种接法，用同一份录像打分",
        "",
        "三版都看双摄、原始指令、七个关节和当前左右指力。A 只用当前指力。B 把 1.5 秒的触觉历史和当前状态放进同一个动作专家输入位置。C 给同一段历史一个独立的输入位置。B、C 使用相同初始参数的历史编码器。三版从同一基座出发，训练采用同一顺序的 512 道题，覆盖 8 条训练录像的全部 8 次退出。测试用另外两段完整录像，一段瓶子、一段玩偶。",
        "",
        "## 搬运时会不会退出保力",
        "",
        "用 50 步关节动作队列回放，夹爪每一拍都根据模型给出的关节角和原本的本地控制规则判断要不要退出。表内时刻均为录像帧，瓶子示范在第 656 帧开夹，玩偶在第 682 帧开夹。",
        "",
        "| 录像 | 模型 | 明确搬运段保持保力的帧数 | 本地控制器第一次退出 | 画面放稳后到片尾的退出帧 |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for k, e in episodes.items():
        for arm, label in NAMES.items():
            g = e["joint_gate"][arm]
            after_stable = (
                "、".join(map(str, g["hold_exits_on_or_after_visually_stable"])) or "无"
            )
            lines.append(
                f"| {OBJECTS[k]} | {label} | {g['core_air_frames_under_hold']}/{g['core_air_frames']} | {event_description(e, g)} | {after_stable} |"
            )
    lines += [
        "",
        "回放使用人示范时实际测到的位置和夹力，假定队列里的目标都及时获准提交。偏离人工动作后，后面的观测仍来自原录像。这里观察到的是本地控制器退出保力，实物是否掉落仍待独立实测。",
        "",
        "## 保力中，预测夹爪位置比保持原位准吗？",
        "",
        "每次模型看画面生成 50 步时，参照方法记住那一刻控制器已知的上次成功提交的夹爪目标，后续 50 步都给出这个角度。三种模型的关节输入给的是实测角度。评分答案取原示范实际提交的夹爪角度，对每一步算相差几度，再取平均。数值越小越接近示范。主表只取产生计划时就已由 Teacher 控力，且到该步一直在保力的真实帧。",
        "",
        "| 录像 | 计划数 / 有效步数 | 保持原位 | A 当前夹力 | B 历史拼入状态 | C 独立历史输入 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, e in episodes.items():
        t = e["trajectory"]["hold_from_hold_refill"]
        errs = t["mean_absolute_error_deg"]
        lines.append(
            f"| {OBJECTS[k]} | {t['distinct_refills']} / {t['frames']} | "
            + " | ".join(f"{errs[a]:.2f}°" for a in ("hold_last", "A", "B", "C"))
            + " |"
        )
    if all(
        e["trajectory"]["hold_from_hold_refill"]["difference_from_keep_last_deg"][a] > 0
        for e in episodes.values()
        for a in NAMES
    ):
        lines.extend(
            ["", "两条录像中，保持上一步目标都比三种模型预测的整段保力轨迹更接近示范。"]
        )
    lines.extend(
        [
            "",
            "额外核对了模型直接看得到的参照。若固定计划起点那一刻手指实际张开的角度，仍在主表的同一批帧上比较实际提交目标，"
            + "，".join(
                f"{OBJECTS[k]}的平均误差是 {e['measured_position_sensitivity']['hold_measured_at_origin_mae_deg']:.2f}°"
                for k, e in episodes.items()
            )
            + "。实测角度和上次下发的目标分别来自关节反馈和控制器记录。",
        ]
    )
    lines += [
        "",
        "单看每次保力中重新规划的第一步，或将全部 Teacher 保力帧纳入同步队列，结果如下。后一个口径也包含接触前预测、接触后才执行的步。",
        "",
        "| 录像和口径 | 计划数 / 有效步数 | 保持原位 | A | B | C |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, e in episodes.items():
        for cohort, txt in (
            ("hold_refill_first_step", "重新规划第一步"),
            ("all_teacher_hold", "全部保力帧"),
        ):
            t = e["trajectory"][cohort]
            lines.append(
                f"| {OBJECTS[k]}，{txt} | {t['distinct_refills']} / {t['frames']} | "
                + " | ".join(
                    f"{t['mean_absolute_error_deg'][a]:.2f}°"
                    for a in ("hold_last", "A", "B", "C")
                )
                + " |"
            )
    lines += [
        "",
        "## 模型单独报出的夹住和松手意图",
        "",
        "模型每次还给出 50 个保力分数。沿用先前的 0.5 判断线。下表同时列出每帧此刻的判断，以及下一秒完全处于可见搬运段时、计划中出现跟随的位置数。它们是两条视频里的重叠预测位置。",
        "",
        "| 录像 | 模型 | 搬运时此刻答保力 | 1 秒计划含跟随 | 进入保力后的首次退出 | 示范开夹前的提前退出次数 |",
        "| --- | --- | ---: | ---: | --- | ---: |",
    ]
    for k, e in episodes.items():
        for a, label in NAMES.items():
            m = e["modes"][a]
            plan = m["air_whole_plan"]
            lines.append(
                f"| {OBJECTS[k]} | {label} | {m['air_frames_with_hold_now']}/{m['air_visible_frames']} | {plan['incorrect_any_follow_0_to_49']}/{plan['windows']} | {mode_time(m)} | {m['early_drop_count']} |"
            )
    lines += [
        "",
        "以上模型意图单独评分。前面的控制器回放实际读取七轴中的夹爪角度。两种读出对同一帧可能有不同结果。",
        "",
        "## 训练后还能读到较早的触觉吗？",
        "",
        "沿用第一轮的四帧，固定最近 20 对夹力和其它输入，只互换更早的 580 对读数。冻结 000016 时实际输出的保力概率在四帧中的两帧发生变化。"
        + "512 次训练后，"
        + "，".join(
            f"{arm} 有 {x['score_changed_beyond_repeat']}/4 帧的概率变化超过同输入重跑差异，当前保力判断改变 {x['changed_current_decisions']} 次"
            for arm, x in result["trained_history_perturbation"].items()
        )
        + "。两版同输入重跑的差异都是零。这项检查回答早期夹力能否影响模型，搬运表现见前面的独立录像评分。[训练后探针](trained_history_probe.json) · [冻结检查点四帧和测速](../pi0-b601-history-20261201/REPORT.md)",
        "",
        "训练归一化只用 8 条训练录像，后两段没有参与更新。三版都在损失汇总时遮蔽填充位置，动作评分截在各段真实末帧。原 000016 的检查发现，补齐的带噪动作仍可能经动作间注意力影响有效步的预测。三版沿用同一实现。两次独立抓放各只有一次真实退出。[段尾填充核对](../pi0-b601-current-force-000016-20261201/REPORT.md)",
        "带原观察时间戳的动作、模式交接另做了离线联调。接收条件、过期判断和结果见对应回执。三种模型接管实物后，夹爪、物体和传感器会怎样响应，仍待现场验证。[交接说明](HANDOFF.md) · [时效回执](timed_mode_freshness.json)",
        "",
        "[逐帧对照](frame_scores.csv) · [原始评分](abc_scores.json) · [固定评分规则](trajectory_protocol.json) · [训练回执](training.json)",
    ]
    return "\n".join(lines) + "\n"


def main(references):
    dump(HERE / "trajectory_protocol.json", PROTOCOL)
    dump(HERE / "sensitivity_protocol.json", SENSITIVITY_PROTOCOL)
    records = verify_training(not references)
    mode = read_json(HISTORY / "trial_scores.json")["episodes"]
    gate = read_json(EXEC / "joint_gate_scores.json")["episodes"]
    sched = read_json(EXEC / "execution_replay.json")["episodes"]
    out = {
        "training": records,
        "protocol": PROTOCOL,
        "sensitivity_protocol": SENSITIVITY_PROTOCOL,
        "episodes": {},
    }
    rows = []
    for ann in held_annotations():
        k = ann["run"]
        ep, fr = score_episode(ann, records, mode[k], gate[k], sched[k])
        out["episodes"][k] = ep
        rows.extend(fr)
        print(
            k,
            "primary trajectory deg",
            ep["trajectory"]["hold_from_hold_refill"]["mean_absolute_error_deg"],
            "alternate measured hold baseline",
            ep["measured_position_sensitivity"]["hold_measured_at_origin_mae_deg"],
        )
        for a, g in ep["joint_gate"].items():
            print(
                a,
                "gate exit frames",
                g["hold_exits"],
                "air hold",
                g["core_air_frames_under_hold"],
                "/",
                g["core_air_frames"],
            )
    if references:
        return
    assert len(rows) == 2667
    out["trained_history_perturbation"] = trained_probe()
    save_rows(HERE / "frame_scores.csv", rows)
    dump(HERE / "abc_scores.json", out)
    (HERE / "RESULTS.md").write_text(report(out), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-references", action="store_true")
    main(parser.parse_args().check_references)
