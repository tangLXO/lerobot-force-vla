"""Score three B601 input conditions with the frozen event definitions and the same held-out runs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent / "pi0-b601-history-learning-20261201"
sys.path.insert(0, str(HISTORY))
from score_history import (
    CONTROL,
    FROZEN_ANNOTATIONS,
    OBJECTS,
    H,
    metrics,
    read_rows,
    save_rows,
)

NAMES = {
    "no_tactile": "无触觉",
    "current": "当前双指力",
    "history": "当前力＋1.5 秒触觉历史",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_training(annotations):
    reference = read_rows(CONTROL / "new_training.csv")
    new = read_rows(HERE / "no_tactile_training.csv")
    old_meta = read_json(CONTROL / "new_train.json")
    meta = read_json(HERE / "training.json")
    assert len(new) == len(reference) == meta["updates"] == 512
    assert (
        meta["schedule_sha"]
        == old_meta["schedule_sha"]
        == hashlib.sha256((CONTROL / "sampling.csv").read_bytes()).hexdigest()
    )
    assert meta["common_base_initial_sha"] == old_meta["initial_parameter_sha"]
    common_fields = (
        "step",
        "run_uid",
        "frame",
        "draw",
        "crosses_release",
        "valid_steps",
        "hold_steps",
    )
    for x, y in zip(new, reference, strict=True):
        assert all(x[k] == y[k] for k in common_fields)
        assert float(x["lr"]) == float(y["lr"])
    train = {r["run_uid"] for r in annotations if r["split"] == "train"}
    examined = {r["run_uid"] for r in annotations if r["split"] == "held_out"}
    assert len(train) == 8 and len(examined) == 2 and train.isdisjoint(examined)
    assert {r["run_uid"] for r in new} == train
    crossings = [r for r in new if int(r["crosses_release"])]
    assert len(crossings) == 66 and {r["run_uid"] for r in crossings} == train
    weights = load_file(HERE / "no_tactile_heads.safetensors")
    signature = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        signature.update(name.encode())
        signature.update(tensor.tobytes())
    assert signature.hexdigest() == meta["head_signature"]
    return meta


def hold_intervals(p):
    current = p[:, 0] >= 0.5
    padded = np.r_[False, current, False]
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    return list(map(list, zip(starts.tolist(), ends.tolist(), strict=True)))


def timed_signal(s):
    status = s["first_release_status"]
    if status == "never_entered_hold":
        return "示范保力期间从未答“夹住”，无有效松手信号"
    if status == "did_not_release":
        return "进入保力后，直到片尾都没切回跟随"
    frame = s["first_release_frame"]
    ms = s["first_release_error_ms"]
    timing = (
        "与示范同帧"
        if ms == 0
        else f"{'早' if ms < 0 else '晚'} {abs(ms) / 1000:.2f} 秒"
    )
    return f"第 {frame} 帧，{timing}"


def report(result):
    episodes = result["episodes"].values()
    never_held = [
        e["object"]
        for e in episodes
        if e["models"]["no_tactile"]["first_held_frame"] is None
    ]
    if len(never_held) == len(result["episodes"]):
        finding = (
            "无触觉版在瓶子和玩偶本该夹住的时段都一直答“不用保力”，所以两条录像都没有可计时的“从夹住到松手”。"
            "带当前指力的两版都能在搬运段持续答“夹住”，瓶子和玩偶各在示范开夹后 0.08 秒和 0.16 秒切回跟随。"
        )
    else:
        finding = (
            "。".join(
                f"{e['object']}录像中，无触觉版{timed_signal(e['models']['no_tactile'])}"
                for e in episodes
            )
            + "。"
        )
    lines = [
        "# 机器人只看画面和关节位置，能在合适的时候松手吗？",
        "",
        finding,
        "",
        "三版都看双摄画面、七个关节位置和同一句任务指令。它们用同样的 8 条录像，按同一顺序练 512 次。66 道题跨过松手时刻，8 次真实松手都覆盖到了。无触觉版从训练到考试都看不到实测夹力。两版触觉对照沿用之前保存的权重和逐帧预测。",
        "",
        "## 在半空能否夹住，放好后何时松？",
        "",
        "第一列计数问每一帧“现在还要夹住吗”。第二列计数只选接下来约一秒都在搬运的位置，问模型这段计划里是否出现“不用再保力”。相邻画面会重叠，全部计数都来自瓶子和玩偶各一次抓放。",
        "",
        "| 录像 | 模型 | 搬运时答“夹住”的帧数 | 空中计划含“不用保力”的位置 | 进入保力后第一次切到跟随 |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for e in result["episodes"].values():
        for arm, label in NAMES.items():
            s = e["models"][arm]
            plan = s["air_whole_plan"]
            lines.append(
                f"| {e['object']} | {label} | {s['air_frames_with_hold_now']}/{s['air_visible_frames']} | "
                f"{plan['incorrect_any_follow_0_to_49']}/{plan['windows']} | {timed_signal(s)} |"
            )
    lines += ["", "## 看清无触觉版的动作顺序", ""]
    for e in result["episodes"].values():
        s = e["models"]["no_tactile"]
        ranges = s["hold_intervals_start_inclusive_stop_exclusive"]
        spans = "、".join(f"{a}–{b - 1}" if b > a + 1 else str(a) for a, b in ranges)
        ann = e["annotation"]
        start, release = s["teacher_start"], s["teacher_exit"]
        entry = s["first_held_frame"]
        text = (
            f"**{e['object']}**。示范从第 {start} 帧开始保力，第 {release} 帧开始开夹。"
        )
        text += f"无触觉版在示范保力期间有 {s['correct_hold_frames']}/{s['holding_frames']} 帧答“夹住”。"
        text += (
            f"这段的“现在夹住”分数最高为 {s['peak_p_hold_now_teacher_hold']:.4f}，"
            f"完整录像的最高分为 {s['peak_p_hold_now_full_run']:.4f}。三版都沿用 0.5 的判断线。"
        )
        if entry is not None:
            text += f"第一次答对在第 {entry} 帧。"
        if len(ranges) <= 6:
            text += (
                f"全片答“夹住”的帧段为 {spans}（含两端）。"
                if ranges
                else "全片一直处于跟随。"
            )
        else:
            text += f"全片有 {len(ranges)} 段连续答“夹住”，所有切换都保存在逐帧结果中。"
        if s["early_drop_count"]:
            text += f"示范开夹前已经退出保力 {s['early_drop_count']} 次。"
            restored = [
                v
                for v in s["early_drop_details"]
                if v["returned_to_hold_before_teacher_exit"]
            ]
            if restored:
                text += f"其中 {len(restored)} 次又在示范开夹前重新进入保力。"
        if (
            s["first_release_status"] == "early"
            and s["release_from_hold_at_true_exit_or_after"] is not None
        ):
            text += f"示范开夹后，无触觉版在第 {s['release_from_hold_at_true_exit_or_after']} 帧又发出松手信号。"
        text += f"画面从第 {ann['stable_start']} 帧起看起来已放稳，到示范开夹前有 {s['pre_effective']['frames']} 帧。"
        st_drops = s["pre_effective"]["drops"]
        text += (
            f"这段内它从保力切到跟随 {len(st_drops)} 次，第一次在第 {st_drops[0]} 帧。"
            if st_drops
            else f"这段内它有 {s['pre_effective']['hold_frames']} 帧答“夹住”，没有发生从保力到跟随的切换。"
        )
        if s["pre_leader"]["frames"]:
            pre = s["pre_leader"]
            text += f"其中有 {pre['frames']} 帧早于人最后一次持续张手，这几帧内它从保力切到跟随 {len(pre['drops'])} 次。"
        lines += [text, ""]
    lines += [
        "## 这两条录像能回答什么？",
        "",
        "瓶子看起来放稳后约 0.12 秒，人就开始张手。玩偶是人先开始张手，约 0.10 秒后双摄画面才看得出放稳。画面只能估计桌子何时托住物体。这批录像适合比较三版能否复现示范者的松手时刻。要判断模型能否自己认出“已经可以松”，还需要把放稳和人的张手在时间上分开。",
        "",
        "无触觉版仍能看到夹爪开合和物体在画面里的变化。这个对照衡量实测指力给大脑带来的差别，无法单独区分画面与关节位置各自的作用。三个版本都在离线录像上打分，预测的是退出保力的请求。表里的提前或延后均相对于示范夹爪开始张开的时间。",
        "",
        "逐帧概率大于等于 0.5 时计为保力，一秒计划按 50 个动作时刻计。沿用看新结果之前已经确定的搬运和放稳时段。[三版逐帧结果](frame_comparison.csv) · [事件和评分](three_way_scores.json) · [双摄标注](../pi0-b601-history-learning-20261201/annotations.csv)",
    ]
    return "\n".join(lines) + "\n"


def run(references_only):
    ann_path = HISTORY / "annotations.csv"
    assert hashlib.sha256(ann_path.read_bytes()).hexdigest() == FROZEN_ANNOTATIONS
    annotations = read_rows(ann_path)
    held = {e["run"]: e for e in annotations if e["split"] == "held_out"}
    archive = read_json(HISTORY / "trial_scores.json")
    assert set(held) == set(OBJECTS) == set(archive["episodes"])
    timeline = read_rows(CONTROL / "timelines.csv")
    training = None if references_only else verify_training(annotations)
    result = {
        "annotation_sha256": FROZEN_ANNOTATIONS,
        "threshold": 0.5,
        "horizon": H,
        "training": training,
        "episodes": {},
    }
    rows = []
    for k, name in OBJECTS.items():
        ann = held[k]
        reference = archive["episodes"][k]
        assert ann == reference["annotation"]
        recorded = [r for r in timeline if r["run_uid"] == ann["run_uid"]]
        n = int(ann["frames"])
        assert [int(r["frame"]) for r in recorded] == list(range(n))
        ns = np.array([int(r["anchor_ns"]) for r in recorded])
        force = np.array([float(r["recorded_force_mean_N"]) for r in recorded])
        truth = np.array([int(r["teacher_hold"]) for r in recorded], dtype=bool)
        with (
            np.load(CONTROL / f"mode_{k}.npz") as baseline,
            np.load(HISTORY / f"history_{k}.npz") as history,
        ):
            arms = {
                "current": baseline["probabilities"][1],
                "history": history["probabilities"],
            }
            np.testing.assert_array_equal(truth, baseline["truth"])
            np.testing.assert_array_equal(truth, history["truth"])
        evaluation = None
        if not references_only:
            evaluation = read_json(HERE / f"evaluation_{k}.json")
            assert evaluation["frames"] == n and evaluation["run_uid"] == ann["run_uid"]
            assert (
                evaluation["max_reference_delta"] < 5e-5
                and evaluation["force_invariance_checks"] > 0
            )
            assert evaluation["force_invariance_max_abs"] < 5e-5
            with np.load(HERE / f"no_tactile_{k}.npz") as new:
                np.testing.assert_array_equal(truth, new["truth"])
                assert (
                    str(new["signature"])
                    == evaluation["head_signature"]
                    == training["head_signature"]
                )
                arms["no_tactile"] = new["probabilities"]
        a, b, stable, release = (
            int(ann[j])
            for j in (
                "air_start",
                "air_stop_exclusive",
                "stable_start",
                "teacher_effective_open",
            )
        )
        air = np.arange(a, b - H + 1)
        full = np.flatnonzero(
            np.lib.stride_tricks.sliding_window_view(truth, H).all(axis=1)
        )
        common = full[arms["current"][full, 0] >= 0.5]
        ep = {"object": name, "annotation": ann, "evaluation": evaluation, "models": {}}
        offsets = {}
        for arm, p in arms.items():
            assert (
                p.shape == (n, H)
                and np.isfinite(p).all()
                and (p >= 0).all()
                and (p <= 1).all()
            )
            sc, offsets[arm] = metrics(p, truth, ann, ns, force, common, air, full)
            if arm in reference["models"]:
                assert sc == reference["models"][arm], (k, arm)
            sc["hold_intervals_start_inclusive_stop_exclusive"] = hold_intervals(p)
            sc["peak_p_hold_now_teacher_hold"] = float(p[truth, 0].max())
            sc["peak_p_hold_now_full_run"] = float(p[:, 0].max())
            sc["peak_p_hold_now_visible_air"] = float(p[a:b, 0].max())
            ep["models"][arm] = sc
        result["episodes"][k] = ep
        if references_only:
            continue
        for i in range(n):
            row = {
                "run": k,
                "object": name,
                "frame": i,
                "recorded_t_s": (int(ns[i]) - int(ns[0])) / 1e9,
                "teacher_hold": int(truth[i]),
                "visually_air": int(a <= i < b),
                "whole_50_in_air": int(a <= i <= b - H),
                "stable_before_effective_open": int(stable <= i < release),
                "recorded_force_mean_N": float(force[i]),
            }
            for arm in NAMES:
                row[f"{arm}_p_hold_now"] = float(arms[arm][i, 0])
                row[f"{arm}_first_follow_offset"] = int(offsets[arm][i])
            rows.append(row)
    if references_only:
        print(
            "Archived metrics reproduced exactly for both versions and both full replays."
        )
        return
    assert len(rows) == 2667 and sum(r["whole_50_in_air"] for r in rows) == 52
    save_rows(HERE / "frame_comparison.csv", rows)
    (HERE / "three_way_scores.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (HERE / "RESULTS.md").write_text(report(result), encoding="utf-8")
    print("Scored", len(rows), "frames in two held-out recordings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-references", action="store_true")
    run(parser.parse_args().check_references)
