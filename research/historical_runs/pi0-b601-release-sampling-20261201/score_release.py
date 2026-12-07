"""Score learned ownership changes against the Teacher timeline at every held-out frame."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

OUT = Path(__file__).resolve().parent
ARMS = ("old", "new")
NAMES = {"old": "旧抽法", "new": "新抽法"}


def first_or_none(items):
    return int(items[0]) if len(items) else None


def score(truth, pred, anchors=None):
    truth = np.asarray(truth, dtype=bool)
    pred = np.asarray(pred, dtype=bool)
    assert truth.shape == pred.shape and truth.ndim == 1
    frames = np.flatnonzero(truth)
    begin, exit_frame = int(frames[0]), int(frames[-1]) + 1
    assert len(frames) == exit_frame - begin and 0 < begin < exit_frame < len(truth)
    ns = (
        np.asarray(anchors)
        if anchors is not None
        else np.arange(len(truth)) * 20_000_000
    )
    assert ns.shape == truth.shape and np.all(np.diff(ns) > 0)
    first_hold = first_or_none(np.flatnonzero(truth & pred))
    drops = np.flatnonzero(pred[:-1] & ~pred[1:]) + 1
    early = drops[(drops > begin) & (drops < exit_frame)]
    early_details = []
    for edge in early:
        rest = np.flatnonzero(pred[edge:exit_frame])
        stop = int(edge + rest[0]) if len(rest) else exit_frame
        early_details.append(
            {
                "first_follow_frame": int(edge),
                "lead_to_teacher_exit_ms": (int(ns[exit_frame]) - int(ns[edge])) / 1e6,
                "consecutive_follow_frames_within_teacher_hold": int(stop - edge),
                "returned_to_hold_before_teacher_exit": bool(len(rest)),
            }
        )
    first_release = (
        None if first_hold is None else first_or_none(drops[drops > first_hold])
    )
    after = first_or_none(drops[drops >= exit_frame]) if pred[exit_frame - 1] else None
    on_time = after is not None and after - exit_frame <= 5
    if first_hold is None:
        outcome = "never_entered_hold"
    elif first_release is None:
        outcome = "did_not_release"
    elif first_release < exit_frame:
        outcome = "early"
    elif first_release - exit_frame <= 5:
        outcome = "on_time"
    else:
        outcome = "late"
    return {
        "teacher_start": begin,
        "teacher_exit": exit_frame,
        "teacher_exit_s": (int(ns[exit_frame]) - int(ns[0])) / 1e9,
        "holding_frames": len(frames),
        "correct_hold_frames": int((pred & truth).sum()),
        "first_held_frame": first_hold,
        "entry_lag_frames": None if first_hold is None else first_hold - begin,
        "entry_lag_ms": None
        if first_hold is None
        else (int(ns[first_hold]) - int(ns[begin])) / 1e6,
        "early_drops": early.tolist(),
        "early_drop_details": early_details,
        "early_drop_count": len(early),
        "all_drops": drops.tolist(),
        "first_release_frame": first_release,
        "first_release_status": outcome,
        "first_release_error_frames": None
        if first_release is None
        else first_release - exit_frame,
        "first_release_error_ms": None
        if first_release is None
        else (int(ns[first_release]) - int(ns[exit_frame])) / 1e6,
        "hold_at_exit_minus_one": bool(pred[exit_frame - 1]),
        "hold_at_exit": bool(pred[exit_frame]),
        "release_from_hold_at_true_exit_or_after": after,
        "release_from_hold_after_delay_ms": None
        if after is None
        else (int(ns[after]) - int(ns[exit_frame])) / 1e6,
        "release_in_five_frame_window": on_time,
        "held_without_early_drop_and_released_in_window": bool(
            first_hold is not None and not len(early) and on_time
        ),
        "held_for_entire_teacher_hold_and_released_in_window": bool(
            pred[begin:exit_frame].all() and on_time
        ),
        "follow_frames_before_entry_predicted_hold": int(pred[:begin].sum()),
        "after_exit_predicted_hold_frames": int(pred[exit_frame:].sum()),
    }


def read_csv(filename):
    with (OUT / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def early_description(s):
    if s["first_held_frame"] is None:
        return "—"
    if s["early_drop_count"]:
        return f"{s['early_drop_count']} 次，最早提前 {-s['first_release_error_ms'] / 1000:.2f} 秒"
    return "0 次"


def exit_description(s):
    if s["first_held_frame"] is None:
        return "无有效松手信号"
    if not s["hold_at_exit_minus_one"]:
        return "示范松手前已处于跟随"
    lag = s["release_from_hold_after_delay_ms"]
    if lag is None:
        return "录像结束仍未发出松手信号"
    if s["release_from_hold_at_true_exit_or_after"] == s["teacher_exit"]:
        return "同一帧松手"
    return f"晚 {lag / 1000:.2f} 秒（{s['release_from_hold_at_true_exit_or_after'] - s['teacher_exit']} 帧）"


def selfcheck():
    truth = [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    assert score(truth, truth)["held_without_early_drop_and_released_in_window"]
    assert (
        score(truth, [0] * len(truth))["first_release_status"] == "never_entered_hold"
    )
    assert score(truth, [1] * len(truth))["first_release_status"] == "did_not_release"
    early = score(truth, [0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    assert (
        early["early_drops"] == [3]
        and early["first_release_error_frames"] == -3
        and early["release_in_five_frame_window"]
    )
    assert not early["held_without_early_drop_and_released_in_window"]
    late = score(truth, [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0])
    assert (
        late["first_release_status"] == "late"
        and late["first_release_error_frames"] == 6
    )


def run(index, corpus):
    selfcheck()
    eval_info = json.loads((OUT / "evaluation.json").read_text())
    protocol = json.loads((OUT / "protocol.json").read_text())
    entries = {
        e["run_uid"]: e
        for e in json.loads(index.read_text(encoding="utf-8-sig"))["episodes"]
    }
    schedule = read_csv("sampling.csv")
    preds = read_csv("frame_predictions.csv")
    assert len(preds) == eval_info["frames_per_arm"] == 2667
    results = {"training": {}, "held_out": {}, "inference_checks": eval_info}
    logs = {arm: json.loads((OUT / f"{arm}_train.json").read_text()) for arm in ARMS}
    assert logs["old"]["initial_parameter_sha"] == logs["new"]["initial_parameter_sha"]
    assert logs["old"]["schedule_sha"] == logs["new"]["schedule_sha"]
    learning_rates = {}
    for arm in ARMS:
        planned = [r for r in schedule if r["arm"] == arm]
        used = read_csv(f"{arm}_training.csv")
        learning_rates[arm] = [float(r["lr"]) for r in used]
        tensors = load_file(OUT / f"{arm}_heads.safetensors")
        mode_rows = np.column_stack(
            (tensors["model.mode_head.weight"], tensors["model.mode_head.bias"])
        )
        assert (
            len(used)
            == len(planned)
            == logs[arm]["updates"]
            == protocol["updates_per_arm"]
        )
        for i, (plan, actual) in enumerate(zip(planned, used, strict=True), 1):
            assert int(actual["step"]) == i and all(
                plan[k] == actual[k]
                for k in (
                    "run_uid",
                    "frame",
                    "draw",
                    "crosses_release",
                    "hold_steps",
                    "valid_steps",
                )
            )
        results["training"][arm] = {
            "steps": len(used),
            "distinct_mode_readout_rows": len(np.unique(mode_rows, axis=0)),
            "distinct_starts": len({(r["run_uid"], r["frame"]) for r in used}),
            "release_windows": logs[arm]["sampled_release_windows"],
            "release_runs": len(logs[arm]["distinct_release_runs"]),
            "draws": dict(Counter(r["draw"] for r in used)),
            "train_valid_hold_fraction": sum(int(r["hold_steps"]) for r in used)
            / sum(int(r["valid_steps"]) for r in used),
            "valid_supervision_steps": sum(int(r["valid_steps"]) for r in used),
            "initial_parameter_sha": logs[arm]["initial_parameter_sha"],
            "final_parameter_sha": logs[arm]["final_parameter_sha"],
        }
    np.testing.assert_array_equal(learning_rates["old"], learning_rates["new"])
    lines = [
        "# 两种抽样方法能否教会 π0 在合适的时候松手",
        "",
        "两组从同一份 π0 基础权重开始，各训练 512 次，每次一个时刻。使用同样的八条录像、原句、双摄、七轴状态和当前双指力，更新相同的状态投影、动作读出和保力读出三层。只改变训练时选取哪些时刻。",
        "",
        "| 训练方法 | 实际训练次数 | 跨过松手的题数 | 覆盖的独立松手次数 |",
        "|---|---:|---:|---:|",
    ]
    for arm in ARMS:
        t = results["training"][arm]
        lines.append(
            f"| {NAMES[arm]} | {t['steps']} | {t['release_windows']} | {t['release_runs']} / 8 |"
        )
    lines.extend(
        [
            "",
            "新组有 256 道普通题、64 道专选松手前的题、64 道松手当帧及刚松手的题，以及 128 道仍在保力的夹爪微开题。"
            "其中部分普通题也跨过松手，已计入上表。每种方法的 512 个起始时刻各不重复。",
            "",
            f"段尾填充从训练损失中排除。旧组共见 {results['training']['old']['valid_supervision_steps']:,} 个有效动作步，"
            f"其中 {results['training']['old']['train_valid_hold_fraction']:.1%} 标为保力。新组共见 "
            f"{results['training']['new']['valid_supervision_steps']:,} 个有效动作步，其中 "
            f"{results['training']['new']['train_valid_hold_fraction']:.1%} 标为保力。",
            "",
            "新组第 384 次更新保存后，首个作业被系统终止。续训在同一张 V100 上恢复权重、优化器和学习率，"
            "从原题单第 385 题完成到第 512 题。两组逐题对得上各自的预定题单，最后一次更新的学习率相同。",
            "",
            "## 两条完整留出录像",
            "",
            "以每帧当前的第一个保力概率评分，达到 0.5 判保力。模型从保力切回跟随记一次松手信号。"
            "示范松手前的退出逐次计数。示范退出当帧至其后 5 帧是预先约定的及时窗口。若模型自始至终未进入保力，单独记为漏抓。"
            "秒数使用采集时保存的决策时间戳。",
            "",
            "| 录像 | 方法 | 示范保力段中判为保力 | 比示范晚多久进入保力 | 提前松手 | 示范该松时模型的反应 |",
            "|---|---|---:|---|---|---|",
        ]
    )
    traces = []
    for uid in protocol["run_split"]["evaluation"]:
        e = entries[uid]
        rows = [r for r in preds if r["run_uid"] == uid]
        assert [int(r["frame"]) for r in rows] == list(range(e["frames"]))
        folder = corpus / e["root"] / "teacher" / e["episode_uid"]
        with (folder / "frames.jsonl").open(encoding="utf-8") as f:
            stamps = [
                (r["frame_index"], r["decision_anchor_ns"], sum(r["tactile_N"]) / 2)
                for s in f
                if (r := json.loads(s))
            ]
        assert [i for i, _, _ in stamps] == list(range(len(rows)))
        ns = np.array([t for _, t, _ in stamps], dtype=np.int64)
        force = np.array([value for _, _, value in stamps])
        assert np.isfinite(force).all()
        truth = np.array([int(r["teacher_hold"]) for r in rows], dtype=bool)
        name = "红盖瓶" if uid.startswith("7816") else "小玩偶"
        res = {"object": name, "frames": len(rows), "arms": {}}
        with np.load(OUT / f"mode_{uid[:8]}.npz") as stored:
            assert str(stored["signature"]) == "/".join(
                logs[a]["final_parameter_sha"] for a in ARMS
            )
            np.testing.assert_array_equal(truth, stored["truth"])
            for j, arm in enumerate(ARMS):
                proba = np.array([float(r[arm + "_p_hold"]) for r in rows])
                np.testing.assert_allclose(
                    proba, stored["probabilities"][j, :, 0], atol=0, rtol=0
                )
                p = proba >= 0.5
                np.testing.assert_array_equal(p, [int(r[arm + "_hold"]) for r in rows])
                s = score(truth, p, ns)
                release_prediction = s["first_release_frame"]
                s["recorded_force_at_teacher_exit_N"] = float(force[s["teacher_exit"]])
                s["recorded_force_at_first_model_exit_N"] = (
                    float(force[release_prediction])
                    if release_prediction is not None
                    else None
                )
                assert [s["teacher_exit"]] == e["exit_force_track_frame_indices"]
                s.update(
                    {
                        "p_hold_at_teacher_exit": float(proba[s["teacher_exit"]]),
                        "p_hold_range": [float(proba.min()), float(proba.max())],
                    }
                )
                res["arms"][arm] = s
                entry_lag = (
                    "全段未进入"
                    if s["first_held_frame"] is None
                    else f"{s['entry_lag_frames']} 帧（{s['entry_lag_ms'] / 1000:.2f} 秒）"
                )
                lines.append(
                    f"| {name} | {NAMES[arm]} | {s['correct_hold_frames']} / {s['holding_frames']} | {entry_lag} | {early_description(s)} | {exit_description(s)} |"
                )
        results["held_out"][uid] = res
        traces.extend(
            [
                dict(
                    r,
                    anchor_ns=int(ns[i]),
                    recorded_force_mean_N=float(force[i]),
                    recorded_t_s=(int(ns[i]) - int(ns[0])) / 1e9,
                )
                for i, r in enumerate(rows)
            ]
        )
    trials = list(results["held_out"].values())
    missed = sum(t["arms"]["old"]["first_held_frame"] is None for t in trials)
    learned = sum(t["arms"]["new"]["first_release_frame"] is not None for t in trials)
    early = sum(t["arms"]["new"]["early_drop_count"] for t in trials)
    timely = sum(
        t["arms"]["new"]["held_without_early_drop_and_released_in_window"]
        for t in trials
    )
    lines[2:2] = [
        f"旧抽法在 {missed}/{len(trials)} 条录像里始终没有进入保力。新抽法在 {learned}/{len(trials)} 条里给出了先抓住、再松手的信号。"
        f"从开始保力到人示范松手，模型共提前退出 {early} 次。按事先约定的 5 帧时间窗，及时松手 {timely}/{len(trials)} 次。",
        "",
    ]
    with (OUT / "timelines.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=traces[0].keys())
        writer.writeheader()
        writer.writerows(traces)
    lines.append("")
    for rec in results["held_out"].values():
        s = rec["arms"]["new"]
        if s["first_release_frame"] is not None:
            lines.append(
                f"{rec['object']}示范第 {s['teacher_exit']} 帧退出，实测双指平均夹力 {s['recorded_force_at_teacher_exit_N']:.2f} N。"
                f"新组在第 {s['first_release_frame']} 帧首次发出松手信号，此时录像中的双指夹力为 {s['recorded_force_at_first_model_exit_N']:.2f} N。"
            )
            lines.append("")
    lines.append(
        "回放中，模型接收到人实际执行动作后留下的画面和手感。真机由模型主动发起松手的能力需另行检验。"
    )
    lines.extend(
        [
            "",
            "![逐帧跟随与保力](release_timeline.png)",
            "",
            "实心色带表示该段时间处于保力。每行同一时刻纵向对齐，虚线是示范实际退出的时刻。",
            "",
            "## 核对和复用",
            "",
            "两组均用整段留出的红盖瓶与小玩偶，各 1 条、共同目标 5 N。总计每组 2,667 帧。"
            f"考试时只用当帧的原句、双摄、从臂状态和实测双指力。视觉语言主干冻结，每帧共用其结果，两组各自计算模式。"
            f"在起始、接触、退出前后、段尾及靠近阈值的时刻，另外重跑完整的单帧 10 步推理核对，"
            f"共 {eval_info['full_10_step_checks']} 组，50 个输出的最大概率差为 {eval_info['maximum_verified_error']:.3g}。"
            "本次评分反映两条示范上的模型松手请求。机械臂实际持物与松手仍需单独检验。",
            "",
            f"回放作业中断时已经保存红盖瓶 {eval_info['starting_saved_frames'].get('7816e7b8-4bfe-4650-ac69-aa9c9383cb0c', 0)} 帧、"
            f"小玩偶 {eval_info['starting_saved_frames'].get('9d6d8602-f8c4-4377-bbde-326fb7bc955a', 0)} 帧。"
            f"续算时在新分配的 V100 上重算已保存时刻，与已保存概率的最大抽查差为 "
            f"{max(eval_info['max_cached_probability_differences'].values(), default=0):.3g}，再完成剩余帧。",
            "",
            "逐帧概率与决策见 [时间线数据](timelines.csv)，每个试次的提前退出帧号和延迟见 [评分明细](scores.json)。"
            "抽样明细见 [题单](sampling.csv)，两个训练过程见 [旧抽法](old_training.csv) 和 [新抽法](new_training.csv)。",
            "",
            "可复用权重由服务器原始 pi0_base、旧试验中保存的训练集预处理器和本次学到的六个张量组成。"
            "两组各自的张量文件为 [旧抽法权重](old_heads.safetensors) 和 [新抽法权重](new_heads.safetensors)，加载方式见 [运行代码](comparison.py)。",
        ]
    )
    (OUT / "scores.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for uid, res in results["held_out"].items():
        for arm, s in res["arms"].items():
            print(
                uid,
                arm,
                s["first_release_status"],
                s["first_held_frame"],
                s["early_drop_count"],
                s["first_release_error_ms"],
                s["release_from_hold_after_delay_ms"],
                s["correct_hold_frames"],
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path)
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        selfcheck()
        print("Five event scoring cases passed")
    else:
        if args.index is None or args.corpus is None:
            ap.error("--index and --corpus are required for scoring")
        run(args.index, args.corpus)
