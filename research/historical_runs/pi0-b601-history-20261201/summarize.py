"""Recompute the tables from the raw outputs and the balanced per-pair latency log."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
N_BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 1201


def load_json(name):
    """Read a run artifact as UTF-8 JSON."""
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def save_csv(name, rows):
    """Write an Excel-readable CSV with column order taken from the first row."""
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def percentiles(values):
    """Return the median and upper-tail latency in milliseconds."""
    return dict(zip(("p50", "p95"), np.percentile(values, [50, 95]).tolist(), strict=True))


def inspect_mode_head(checkpoint):
    """Read only the weight and bias tensors from the existing checkpoint shards."""
    from safetensors import safe_open

    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    parameters = {}
    for kind in ("weight", "bias"):
        key = next(k for k in index if k.endswith("mode_head." + kind))
        with safe_open(str(checkpoint / index[key]), framework="numpy") as shard:
            parameters[kind] = shard.get_tensor(key)
    weight, bias = parameters["weight"], parameters["bias"]
    _, groups = np.unique(np.column_stack((weight, bias)), axis=0, return_inverse=True)
    cuts = np.r_[0, np.flatnonzero(np.diff(groups) != 0) + 1, len(groups)]
    evidence = {
        "shape": list(weight.shape),
        "distinct_weight_and_bias_rows": int(np.unique(groups).size),
        "segments_one_based_inclusive": [
            [int(start + 1), int(end), int(groups[start])]
            for start, end in zip(cuts[:-1], cuts[1:], strict=True)
        ],
        "max_abs_weight": float(np.abs(weight).max()),
    }
    (ROOT / "mode_head_rows.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")


def analyze_latency(frame_keys):
    """Check all 200 pairs and bootstrap complete balanced blocks."""
    with (ROOT / "pairs.csv").open(encoding="utf-8", newline="") as file:
        pairs = list(csv.DictReader(file))
    assert [int(p["pair"]) for p in pairs] == list(range(1, 201))
    expected = Counter((key, order) for key in frame_keys for order in ("AB", "BA"))
    for block in range(25):
        members = pairs[block * 8 : (block + 1) * 8]
        assert all(int(p["block"]) == block + 1 for p in members)
        assert Counter((p["frame"], p["order"]) for p in members) == expected
    requests = []
    for p in pairs:
        for position, variant in enumerate(p["order"], start=1):
            requests.append(
                {
                    "request": len(requests) + 1,
                    "pair": int(p["pair"]),
                    "block": int(p["block"]),
                    "frame": p["frame"],
                    "position_in_pair": position,
                    "variant": variant,
                    "server_ms": float(p[f"{variant}_ms"]),
                    "pi0_cuda_ms": float(p[f"{variant}_pi0_cuda_ms"]),
                }
            )
    save_csv("requests.csv", requests)
    a, b, ac, bc = [
        np.array([float(p[k]) for p in pairs]) for k in ("A_ms", "B_ms", "A_pi0_cuda_ms", "B_pi0_cuda_ms")
    ]
    assert all(np.isfinite(x).all() and x.min() > 0 for x in (a, b, ac, bc))
    diff = b - a
    np.testing.assert_allclose(diff, [float(p["B_minus_A_ms"]) for p in pairs], rtol=0, atol=1e-10)
    block_ids = np.random.default_rng(BOOTSTRAP_SEED).integers(0, 25, (N_BOOTSTRAP, 25))
    medians = np.median(diff.reshape(25, 8)[block_ids].reshape(N_BOOTSTRAP, 200), axis=1)
    a_tail = np.percentile(a.reshape(25, 8)[block_ids].reshape(N_BOOTSTRAP, 200), 95, axis=1)
    b_tail = np.percentile(b.reshape(25, 8)[block_ids].reshape(N_BOOTSTRAP, 200), 95, axis=1)
    order = np.array([p["order"] for p in pairs])
    latency = {
        "A": percentiles(a),
        "B": percentiles(b),
        "delta_paired": percentiles(diff),
        "delta_p95_marginals": float(np.percentile(b, 95) - np.percentile(a, 95)),
        "delta_p95_marginals_ci95": np.percentile(b_tail - a_tail, [2.5, 97.5]).tolist(),
        "delta_paired_median_ci95": np.percentile(medians, [2.5, 97.5]).tolist(),
        "median_delta_by_order": {s: float(np.median(diff[order == s])) for s in ("AB", "BA")},
        "pi0_cuda_ms": {"A": percentiles(ac), "B": percentiles(bc), "delta_paired": percentiles(bc - ac)},
        "outside_pi0_interval_ms": {
            "A": percentiles(a - ac),
            "B": percentiles(b - bc),
            "delta_paired": percentiles((b - bc) - (a - ac)),
        },
        "chronological_40_pair_groups": [
            {
                "first_pair": i + 1,
                "last_pair": i + 40,
                "A": percentiles(a[i : i + 40]),
                "B": percentiles(b[i : i + 40]),
            }
            for i in range(0, 200, 40)
        ],
        "bootstrap": {
            "unit": "balanced consecutive 8-pair block",
            "blocks": 25,
            "draws": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
        },
        "percentile_method": "linear",
        "pairs": len(pairs),
        "requests": len(requests),
    }
    (ROOT / "latency.json").write_text(json.dumps(latency, indent=2, allow_nan=False), encoding="utf-8")
    return latency


def analyze_wiring(frame_keys, axis_names):
    """Recompute the signed and maximum absolute differences from the saved tensors."""
    wiring = load_json("wiring.json")["frames"]
    archive = np.load(ROOT / "probe_outputs.npz")
    original = np.load(ROOT / "original_outputs.npz")
    rows, per_frame = [], {}
    precision = {}
    for key, info in wiring.items():
        for output in ("action", "prob", "logit"):
            off = archive[f"{key}__A__{output}"]
            assert np.isfinite(off).all()
            np.testing.assert_allclose(off, original[f"{key}__{output}"], rtol=1e-6, atol=1e-6)
        if key not in frame_keys:
            continue
        for condition, stored in info["comparisons"].items():
            baseline = "A" if condition == "disabled_exchange" else "original_history"

            action, prob, logit = [
                archive[f"{key}__{condition}__{k}"] - archive[f"{key}__{baseline}__{k}"]
                for k in ("action", "prob", "logit")
            ]
            abs_action = np.abs(action).max(axis=0)
            np.testing.assert_array_equal(abs_action, stored["max_abs_action_delta_deg"])
            np.testing.assert_array_equal(action[0], stored["first_action_delta_deg"])
            assert float(np.abs(prob).max()) == stored["max_abs_hold_probability_delta"]
            assert float(np.abs(logit).max()) == stored["max_abs_logit_delta"]
            for index, axis in enumerate(axis_names):
                rows.append(
                    {
                        "frame": key,
                        "teacher_hold": info["window"]["teacher_hold"],
                        "condition": condition,
                        "output": axis,
                        "unit": "degree",
                        "first_signed_delta": float(action[0, index]),
                        "max_abs_delta_50_steps": float(abs_action[index]),
                    }
                )
            for name, unit, values in (
                ("hold_probability", "probability", prob),
                ("hold_logit", "logit", logit),
            ):
                rows.append(
                    {
                        "frame": key,
                        "teacher_hold": info["window"]["teacher_hold"],
                        "condition": condition,
                        "output": name,
                        "unit": unit,
                        "first_signed_delta": float(values[0]),
                        "max_abs_delta_50_steps": float(np.abs(values).max()),
                    }
                )
        vs = info["comparisons"]
        row = {}
        for kind in ("repeat", "exchange", "reverse", "disabled_exchange"):
            v = vs[kind]
            arm, grip = v["max_abs_action_delta_deg"][:-1], v["max_abs_action_delta_deg"][-1]
            row[kind] = [max(arm), grip, v["max_abs_hold_probability_delta"]]
        row["exchange_repeat_noise"] = [
            float(np.abs(archive[f"{key}__exchange__{k}"] - archive[f"{key}__exchange_repeat__{k}"]).max())
            for k in ("action", "prob", "logit")
        ]
        precision[key] = {}
        base_logits = archive[f"{key}__original_history__logit"].astype(np.float64)
        base_prob = archive[f"{key}__original_history__prob"]
        base_double = 1.0 / (1.0 + np.exp(-base_logits))
        np.testing.assert_allclose(base_double, base_prob, rtol=0, atol=2 * np.finfo(np.float32).eps)
        for condition in ("exchange", "reverse"):
            logits = archive[f"{key}__{condition}__logit"].astype(np.float64)
            prob = archive[f"{key}__{condition}__prob"]
            double = 1.0 / (1.0 + np.exp(-logits))
            np.testing.assert_allclose(double, prob, rtol=0, atol=2 * np.finfo(np.float32).eps)
            precision[key][condition] = {
                "changed_logits_of_50": int(np.count_nonzero(logits != base_logits)),
                "changed_returned_probabilities_of_50": int(np.count_nonzero(prob != base_prob)),
                "max_abs_logit_delta": float(np.abs(logits - base_logits).max()),
                "max_abs_sigmoid64_delta_from_saved_logits": float(np.abs(double - base_double).max()),
                "max_abs_returned_probability_delta": float(np.abs(prob - base_prob).max()),
                "float32_spacing_at_first_probability": float(np.spacing(base_prob[0])),
            }
        per_frame[key] = row
    save_csv("responses.csv", rows)
    (ROOT / "mode_precision.json").write_text(json.dumps(precision, indent=2), encoding="utf-8")
    return wiring, per_frame


def make_report():
    """Render the two experiment tables and their scope in Chinese."""
    ex = load_json("execution.json")
    keys = ex["frames"]
    wiring, results = analyze_wiring(keys, ex["axes"])
    precision = load_json("mode_precision.json")
    head = load_json("mode_head_rows.json")
    segments = head["segments_one_based_inclusive"]
    bands = "、".join(f"第 {start}–{end} 步" for start, end, _ in segments)
    with np.load(ROOT / "probe_outputs.npz") as saved:
        for key in saved.files:
            if key.endswith("__prob"):
                prob = saved[key]
                for start, end, _ in segments:
                    assert (prob[start - 1 : end] == prob[start - 1]).all()
    timing = analyze_latency(keys)
    a, b, diff = [timing[k] for k in ("A", "B", "delta_paired")]
    lo, hi = timing["delta_paired_median_ci95"]
    tail_lo, tail_hi = timing["delta_p95_marginals_ci95"]
    groups = timing["chronological_40_pair_groups"]
    first_group, last_group = groups[0], groups[-1]
    direction = (
        "这次测量检出了正的典型增量。"
        if lo > 0
        else "这次测量的典型差值偏向负值。"
        if hi < 0
        else "区间包含零，这次测量未分辨出稳定的典型增量。"
    )
    same_action = max(max(r["repeat"][:2]) for r in results.values())
    same_prob = max(r["repeat"][2] for r in results.values())
    swap_repeat = np.max([r["exchange_repeat_noise"] for r in results.values()], axis=0)
    baseline_errors = [f["baseline_reproduction"] for f in wiring.values()]
    baseline_act = max(max(f["max_abs_action_delta_deg"]) for f in baseline_errors)
    baseline_prob = max(f["max_abs_hold_probability_delta"] for f in baseline_errors)

    def count_motion(condition):
        return sum(max(v[condition][:2]) > max(v["repeat"][:2]) for v in results.values())

    def count_mode(condition):
        return sum(v[condition][2] > v["repeat"][2] for v in results.values())

    lines = [
        "# π0 双指触觉历史离线验证",
        "",
        f"2026 年 12 月 1 日，东南大学 {ex['node']}，{ex['gpu']}，Slurm 作业 {ex['job_id']}。"
        f"固定权重，FP32，单请求，10 次去噪，每块 50 步、7 轴。两项对照使用同一个 GPU、同一个进程和相同输入噪声。",
        "",
        f"固定最近 20 对双指读数，互换更早的 580 对后，动作在 {count_motion('exchange')}/4 帧、"
        f"模式概率在 {count_mode('exchange')}/4 帧超过同输入重复误差。"
        f"典型服务端增量为 {diff['p50']:+.2f} ms，95% 区间 [{lo:+.2f}, {hi:+.2f}] ms。{direction}",
        "",
        "## 四帧响应",
        "",
        "每格取 50 步中的最大绝对变化，六臂轴列再取六轴中的最大值。概率差按 0 到 1 的原始尺度计。"
        "教师标签给出取样时的实际夹爪控制模式。",
        "",
        "| 物体、帧和模式 | 互换六臂轴 ° | 互换夹爪 ° | 互换保力概率 | 倒序六臂轴 ° | 倒序夹爪 ° | 倒序保力概率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in keys:
        ident = wiring[key]["window"]
        name = "红盖瓶" if key.startswith("bottle") else "小玩偶"
        phase = "保力" if ident["teacher_hold"] else "退出"
        vals = results[key]["exchange"] + results[key]["reverse"]
        lines.append(f"| {name} {ident['frame']} · {phase} | " + " | ".join(f"{x:.6g}" for x in vals) + " |")
    lines.extend(
        [
            "",
            f"同历史重复的动作和概率最大误差分别为 {same_action:.6g}° 和 {same_prob:.6g}。"
            f"相同互换再做一次，动作最大差 {swap_repeat[0]:.6g}°，概率最大差 {swap_repeat[1]:.6g}。"
            f"倒序较早的同一批读数，动作和概率超过重复误差的帧数分别为 {count_motion('reverse')}/4、{count_mode('reverse')}/4。"
            "每一帧同时固定双摄、指令、关节、当前两指力、接收帧时间位置、有效掩码和采样噪声。"
            "冻结的随机历史编码器在此处用于验证信息通路。释放时机的行为收益仍待训练与独立试次检验。",
            "",
            f"红盖瓶 522、656 帧在互换历史后的模式头原始分数最大变化分别为 "
            f"{precision['bottle_522']['exchange']['max_abs_logit_delta']:.3g} 和 "
            f"{precision['bottle_656']['exchange']['max_abs_logit_delta']:.3g}。"
            f"用保存的分数在双精度下重算 sigmoid，理论概率最大变化分别为 "
            f"{precision['bottle_522']['exchange']['max_abs_sigmoid64_delta_from_saved_logits']:.3g} 和 "
            f"{precision['bottle_656']['exchange']['max_abs_sigmoid64_delta_from_saved_logits']:.3g}。"
            "V100 实际返回的 FP32 概率在这两帧逐值相同。可在模式头的原始分数中观测到历史影响，"
            "原定的跨两种物体的概率响应验收只通过玩偶一侧。[逐帧模式精度复核](mode_precision.json)",
            "",
            f"直接从 000016 权重分片读取模式头。把 50 行输出权重分别和对应偏置合在一起逐行比较，"
            f"只得到 {head['distinct_weight_and_bias_rows']} 种不同参数，覆盖{bands}。同一观测下，"
            "每组内各步的保力概率必然相同。本次保存的所有概率块均符合这一点。"
            "这个开发检查点在组内无法表达逐步释放时间。[模式头逐行核对](mode_head_rows.json)",
            "",
            f"关闭历史时，8 个时刻、每帧完整动作和模式块相对独立运行的原版，最大差为 {baseline_act:.6g}° 和 {baseline_prob:.6g}。"
            "另用原来两步去噪的设置复核了 11 月四帧首步输出。两指归一化参数来自检查点，并与 8 条训练示范的统计一致。",
            "",
            "用当前力推理的启动短窗及已开始使用历史的短窗如下。",
            "",
            "| 时刻 | 有效读数对 | 首末样本跨度 ms | 使用历史 token |",
            "|---|---:|---:|---|",
        ]
    )
    for key, item in wiring.items():
        info = item["window"]
        if info["frame"] in (0, 25):
            lines.append(
                f"| {key} | {info['valid_samples']} | {info['span_ms']:.2f} | {'是' if item['uses_history_token'] else '否'} |"
            )
    lines.extend(
        [
            "",
            "## V100 服务端延迟",
            "",
            "两组各预热 8 次，测 25 个平衡小组。每组含四帧，每帧各一对先 A 与先 B 的请求。"
            "计时从 CPU 内存中的已解码双摄、当前观测及原生窗口开始，到反归一化动作与模式概率回到 CPU 结束。"
            "B 每次重新归一化、传输和编码历史。磁盘取窗、视频解码、网络和机器人执行在这个计时区间之外。",
            "",
            "| 条件 | 中位数 ms | P95 ms |",
            "|---|---:|---:|",
            f"| A 仅当前力 | {a['p50']:.2f} | {a['p95']:.2f} |",
            f"| B 当前力＋历史 | {b['p50']:.2f} | {b['p95']:.2f} |",
            f"| 逐对 B−A | {diff['p50']:+.2f} | {diff['p95']:+.2f} |",
            "",
            f"B 的 P95 减 A 的 P95 为 {timing['delta_p95_marginals']:+.2f} ms。"
            f"同样按配对小组重采样，这个尾部差值的 95% 区间是 [{tail_lo:+.2f}, {tail_hi:+.2f}] ms。"
            f"逐对增量中位数的 95% 区间按整组重采样 10,000 次。"
            f"按运行顺序分开，先 A 和先 B 的配对增量中位数分别为 {timing['median_delta_by_order']['AB']:+.2f} 和 "
            f"{timing['median_delta_by_order']['BA']:+.2f} ms。区间描述这次同卡测量的波动。",
            "",
            f"时间顺序影响了这次测速。前 40 对的 A/B 中位数分别为 {first_group['A']['p50']:.1f}/"
            f"{first_group['B']['p50']:.1f} ms，末 40 对升至 {last_group['A']['p50']:.1f}/"
            f"{last_group['B']['p50']:.1f} ms。用总耗时减去 π0 前向的 CUDA 计时后，"
            f"其余部分的配对中位增量为 {timing['outside_pi0_interval_ms']['delta_paired']['p50']:+.2f} ms，"
            "该部分含历史编码和其它请求准备、输出开销。两组慢请求的成因仍未定位到具体算子或运行环境。",
            "",
            "## 可复算的输入与输出",
            "",
            "历史读取以每个 episode 的决策锚点为界。保留有效性和实际时间，逐笔核对测量时间及到达时间。"
            "两层时序卷积分别为 2→8（核宽 9、步幅 2）、8→8（核宽 5、步幅 2），均用 SiLU。"
            "步幅从最新样本对齐，遇到缺测、序号断裂或超过 5 ms 的间隔就分段。"
            "按两个 0.75 秒区间池化得到 16 个力特征，加上每区间实际覆盖比例，投影到 1024 维。"
            "状态和历史共享观测注意力组。一次请求只计算一次历史 token，十个去噪步复用。"
            f"历史编码器共 {ex['frozen_encoder_parameters']:,} 个冻结参数，初始化种子 {ex['encoder_seed']}。",
            "",
            "四帧的每轴首步差、全块峰值及模式原始分数见 [逐输出响应](responses.csv)。"
            "所有首步和后续 49 步的原始读出见 [探针输出](probe_outputs.npz)，含标签、时间戳和单次取窗耗时的记录见 [窗口与响应](wiring.json)。",
            "",
            "400 个请求的时间见 [逐请求计时](requests.csv)，原始配对及先后顺序见 [配对记录](pairs.csv)。"
            "分位数、模型前向 CUDA 时间及区间见 [统计结果](latency.json)。"
            "权重文件摘要见 [检查点 SHA256](checkpoint.sha256)，GPU 与软件配置见 [运行记录](execution.json)。",
        ]
    )
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"latency": timing, "response": results}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode-checkpoint", type=Path, help="Refresh mode head evidence directly from the shards."
    )
    args = parser.parse_args()
    if args.mode_checkpoint:
        inspect_mode_head(args.mode_checkpoint)
    make_report()
