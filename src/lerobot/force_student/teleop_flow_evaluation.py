"""Audit and summarize held-out predictions from the offline flow experiment."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from lerobot.force_control.capture_annotations import annotate_capture

from .contact_ablation import EVENT_INDEX, EVENT_UID
from .train_teleop import STAGES, sha, write_json

CONTACT_WINDOW_NS = 200_000_000
SEEDS = (42, 43, 44)
ARMS = ("A", "D")
METHODS = ("regression", "flow")
STAGE_GATE = ("approach", "precontact", "hold", "opening")
PHASES = {"FOLLOW": 0, "FORCE_TRACK": 2, "FOLLOW_WAIT_CLEAR": 3}
ROW_KEYS = {
    "measured_deg": "q_measured_deg",
    "q_prev_sent_deg": "q_prev_sent_deg",
    "q_sent_deg": "q_sent_deg",
    "close_sign": "close_sign",
    "tick_id": "tick_id",
    "decision_anchor_ns": "decision_anchor_ns",
    "force_mean_N": "force_mean_N",
    "force_target_N": "force_target_effective_N",
    "run_uid": "run_uid",
}


def read_verified_predictions(path, expected_hash):
    """Bind data loaded for evaluation to the runner's recorded digest."""
    if sha(path) != expected_hash:
        raise ValueError(f"Artifact hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def load_source_rows(raw_sources):
    """Derive evaluation phases and the eligible population from original logs."""
    episodes = {}
    for uid, source in sorted(raw_sources.items()):
        rows = [json.loads(line) for line in Path(source).read_text(encoding="utf-8").splitlines()]
        times = np.array([r["decision_anchor_ns"] for r in rows], dtype=np.int64)
        alignment = np.array([r.get("delta_contact_deg", 0) != 0 for r in rows])
        groups = np.array([PHASES.get(r.get("phase"), -1) for r in rows])
        precontact = np.zeros(len(rows), dtype=bool)
        for t in times[alignment]:
            relative = times - t
            groups[np.abs(relative) <= CONTACT_WINDOW_NS] = 1
            precontact |= (relative < 0) & (relative >= -CONTACT_WINDOW_NS)
        indices = np.array(
            [
                i
                for i, row in enumerate(rows)
                if row.get("phase") in PHASES
                and row.get("gripper_action_source") not in ("student", "force_rl", "contact_alignment")
                and annotate_capture(row)["action_label_valid"]
            ],
            dtype=np.int64,
        )
        episodes[uid] = {
            "rows": rows,
            "indices": indices,
            "groups": groups[indices],
            "alignment": alignment[indices],
            "precontact": precontact[indices],
            "columns": {name: np.array([rows[i][key] for i in indices]) for name, key in ROW_KEYS.items()},
        }
    return episodes


def audit_prediction(data, record, episodes):
    """Reconstruct target, direction, error, and phases without the trainer's details helper."""
    count = len(data["row_index"])
    if any(value.shape != (count,) for value in data.values()):
        raise ValueError("Each prediction column must cover the same held-out rows")
    if count == 0 or not np.isfinite(data["prediction"]).all():
        raise ValueError("Missing or nonfinite prediction")
    held = set(record["held"])
    training = set(record["training_episodes"])
    if held != set(data["episode_uid"]) or training != set(episodes) - held:
        raise ValueError("Held-out predictions do not match the saved episode split")

    for uid in sorted(held):
        mask = data["episode_uid"] == uid
        source = episodes[uid]
        if not np.array_equal(data["row_index"][mask], source["indices"]):
            raise ValueError(f"Missing, repeated, or reordered held-out rows for {uid}")
        for name, expected in {
            **source["columns"],
            **{k: source[k] for k in ("groups", "alignment", "precontact")},
        }.items():
            if not np.array_equal(data[name][mask], expected):
                raise ValueError(f"Recorded {name} differs from original log for {uid}")

    sign, measured, prev, sent = (
        data[k] for k in ("close_sign", "measured_deg", "q_prev_sent_deg", "q_sent_deg")
    )
    offset = data["prediction"]
    label = sign * (sent - measured)
    lead = sign * (prev - measured)
    independent = {
        "label": label,
        "lead_deg": lead,
        "error_deg": np.abs(offset - label),
        "delta_deg": offset - lead,
        "label_delta_deg": label - lead,
        "candidate_deg": measured + sign * offset,
    }
    for name, values in independent.items():
        # A decoded absolute angle can differ by roundoff after subtracting its anchor.
        if not np.allclose(data[name], values, atol=1e-12, rtol=0):
            raise ValueError(f"{name} differs from independently reconstructed target math")
    return {**data, **independent}


def stage_masks(data):
    """Select the same stage populations for deterministic and random predictions."""
    return {
        "all": np.ones(len(data["prediction"]), dtype=bool),
        **{name: data["groups"] == i for i, name in enumerate(STAGES)},
        "precontact": data["precontact"],
        "alignment": data["alignment"],
    }


def event_mask(data):
    """Select the specified first-contact event by episode and raw row index."""
    return (data["episode_uid"] == EVENT_UID) & (data["row_index"] == EVENT_INDEX)


def score(data):
    """Use the prior wrong-close definition and retain each event identity."""
    stats = {}
    for name, mask in stage_masks(data).items():
        error = data["error_deg"][mask]
        wrong = mask & (data["delta_deg"] > 0) & (data["label_delta_deg"] < 0)
        stats[name] = {
            "n": len(error),
            "mae_deg": float(error.mean()) if error.size else None,
            "p95_deg": float(np.percentile(error, 95)) if error.size else None,
            "max_deg": float(error.max()) if error.size else None,
            "wrong_close": int(wrong.sum()),
            "wrong_ids": [
                [str(uid), int(i)]
                for uid, i in zip(data["episode_uid"][wrong], data["row_index"][wrong], strict=True)
            ],
        }
    target = event_mask(data)
    event = None
    if target.any():
        if target.sum() != 1 or not data["alignment"][target].all():
            raise ValueError("Prespecified event absent from the exact-contact stratum or repeated")
        event = {
            key: float(data[key][target][0])
            for key in (
                "delta_deg",
                "prediction",
                "label",
                "error_deg",
                "lead_deg",
                "label_delta_deg",
                "candidate_deg",
            )
        }
        event["withdrawal_deg"] = max(0.0, -event["delta_deg"])
        event["remaining_closing_lead_deg"] = max(0.0, event["prediction"])
    return {"stages": stats, "event": event}


def compare(flow, baseline):
    """Report paired differences, preserving every stage-specific denominator."""
    differences = {}
    for name, current in flow["stages"].items():
        previous = baseline["stages"][name]
        if current["n"] != previous["n"]:
            raise ValueError("Paired stage population changed")
        differences[name] = {
            field: current[field] - previous[field] if current["n"] else None
            for field in ("mae_deg", "p95_deg", "max_deg", "wrong_close")
        }
    flow_event, baseline_event = flow["event"], baseline["event"]
    event = None
    if flow_event is not None:
        event = {
            key: flow_event[key] - baseline_event[key]
            for key in ("delta_deg", "withdrawal_deg", "remaining_closing_lead_deg", "error_deg")
        }
    return differences, event


def paired_result(key, scores):
    """Compare the matching fold or seed with identical inputs and sampling."""
    arm, _, seed, *fold = key
    stage_difference, event_difference = compare(scores[key], scores[arm, "regression", seed, *fold])
    return {
        "arm": arm,
        "seed": seed,
        **({"split": fold[0]} if fold else {}),
        "flow_minus_regression": stage_difference,
        "event_flow_minus_regression": event_difference,
    }


def historical_gate(flow, baseline):
    """Apply the prespecified prior experiment thresholds against A regression."""
    current, previous = flow["stages"], baseline["stages"]
    event, prior_event = flow["event"], baseline["event"]
    event_pass = event["delta_deg"] <= 0 and event["error_deg"] <= prior_event["error_deg"] * 0.5
    preserved = {
        name: all(current[name][metric] <= previous[name][metric] * 1.05 for metric in ("mae_deg", "p95_deg"))
        for name in STAGE_GATE
    }
    new = sorted(
        set(map(tuple, current["alignment"]["wrong_ids"]))
        - set(map(tuple, previous["alignment"]["wrong_ids"]))
    )
    opening_pass = current["opening"]["wrong_close"] <= previous["opening"]["wrong_close"]
    return {
        "event_pass": event_pass,
        "preserved": preserved,
        "opening_wrong_not_increased": opening_pass,
        "new_alignment_wrong": new,
        "pass": event_pass and all(preserved.values()) and opening_pass and not new,
    }


def audit_random(root, record, data):
    """Verify all 128 archived starts and recompute direction and spread diagnostics."""
    info = record["random"]
    random = read_verified_predictions(root / info["path"], info["sha256"])
    draws = random["prediction"]
    if draws.shape != (len(data["prediction"]), 128) or not np.isfinite(draws).all():
        raise ValueError("Missing or invalid random-start predictions")
    if random["starts"].shape != (128,) or not np.isfinite(random["starts"]).all():
        raise ValueError("Missing or invalid fixed random starts")
    for key in ("episode_uid", "row_index", "lead_deg"):
        if not np.array_equal(random[key], data[key]):
            raise ValueError(f"Random-start {key} does not match deterministic replay")
    if not np.array_equal(random["label_deg"], data["label"]):
        raise ValueError("Random-start label does not match submitted reference")
    closing = draws > data["lead_deg"][:, None]
    eligible = data["label_delta_deg"] < 0
    spread = draws.std(axis=1)
    errors = np.abs(draws - data["label"][:, None])
    stats = {}
    for name, mask in stage_masks(data).items():
        applicable = mask & eligible
        wrong = closing[applicable]
        stats[name] = {
            "n": int(mask.sum()),
            "eligible_rows": int(applicable.sum()),
            "wrong_close_draws": int(wrong.sum()),
            "eligible_draws": int(wrong.size),
            "wrong_close_fraction": float(wrong.mean()) if wrong.size else None,
            "rows_with_wrong_close": int(np.count_nonzero(wrong.any(axis=1))),
            "mean_std_deg": float(spread[mask].mean()) if mask.any() else None,
            "max_std_deg": float(spread[mask].max()) if mask.any() else None,
            "mean_abs_error_deg": float(errors[mask].mean()) if mask.any() else None,
        }
    target = event_mask(data)
    event = None
    if target.any():
        quantiles = np.percentile(draws[target], [5, 50, 95]).tolist()
        event = {
            "closing_fraction": float(closing[target].mean()),
            "std_deg": float(spread[target][0]),
            "p05_offset_deg": quantiles[0],
            "p50_offset_deg": quantiles[1],
            "p95_offset_deg": quantiles[2],
        }
    return {"seed": info["seed"], "draw_count": 128, "stages": stats, "event": event}


def step_sensitivity(data, steps):
    """Compare an alternate integration resolution with the fixed main result."""
    offsets = data[f"prediction_steps{steps}"]
    if not np.isfinite(offsets).all():
        raise ValueError(f"Nonfinite {steps}-step predictions")
    difference = np.abs(offsets - data["prediction"])
    target = event_mask(data)
    return {
        "mean_abs_diff_deg": float(difference.mean()),
        "max_abs_diff_deg": float(difference.max()),
        "alignment_wrong_close": int(
            np.sum(data["alignment"] & (offsets > data["lead_deg"]) & (data["label_delta_deg"] < 0))
        ),
        "event_delta_deg": float((offsets - data["lead_deg"])[target][0]) if target.any() else None,
    }


def audit_timing(timing, held_rows):
    """Reject nonfinite or internally inconsistent latency summaries."""
    if timing["path"]["verified_heldout_windows"] != held_rows:
        raise ValueError("Timed replay did not verify all held-out windows")
    for rate in (timing["model"], timing["path"]):
        if rate["n"] != 10_000 or rate["warmup_n"] != 1_000:
            raise ValueError("Latency measurement count differs from the frozen protocol")
        quantiles = [rate[f"{q}_ms"] for q in ("p50", "p95", "p99", "max")]
        if not all(math.isfinite(q) and q >= 0 for q in quantiles) or sorted(quantiles) != quantiles:
            raise ValueError("Invalid timing quantiles")
        if not 0 <= rate["over_20ms_fraction"] <= 1:
            raise ValueError("Invalid late-prediction fraction")


def replay_rows(data, record, episodes):
    """Keep actual observed context around each exact alignment, including the problem event."""
    columns = (
        *ROW_KEYS,
        "episode_uid",
        "row_index",
        "groups",
        "precontact",
        "alignment",
        "lead_deg",
        "label",
        "prediction",
        "label_delta_deg",
        "delta_deg",
        "candidate_deg",
        "error_deg",
    )
    for index in np.flatnonzero(data["alignment"]):
        uid, event_index = str(data["episode_uid"][index]), int(data["row_index"][index])
        relative = data["decision_anchor_ns"] - data["decision_anchor_ns"][index]
        neighbors = np.flatnonzero((data["episode_uid"] == uid) & (np.abs(relative) <= CONTACT_WINDOW_NS))
        for j in neighbors:
            raw = episodes[uid]["rows"][int(data["row_index"][j])]
            yield {
                **{k: record[k] for k in ("arm", "method", "split", "seed")},
                "event_row_index": event_index,
                "specified_event": uid == EVENT_UID and event_index == EVENT_INDEX,
                "relative_ms": relative[j] / 1e6,
                "logged_phase": raw["phase"],
                "logged_action_source": raw.get("gripper_action_source"),
                **{name: data[name][j].item() for name in columns},
            }


def write_evaluation(root, report, raw_sources):
    """Audit all 36 artifacts, then write paired metrics and Chinese findings."""
    episodes = load_source_rows(raw_sources)
    expected_keys = {
        (a, m, s, f"episode_fold{i}") for a in ARMS for m in METHODS for s in SEEDS for i in range(3)
    }
    records = report["records"]
    keyed = {(r["arm"], r["method"], r["seed"], r["split"]): r for r in records}
    if len(records) != len(keyed) or set(keyed) != expected_keys:
        raise ValueError("Expected 36 unique arm/method/seed/fold results")

    chunks = defaultdict(list)
    folds = {}
    event_rows = []
    for key, record in sorted(keyed.items()):
        if set(record["held"]) != set(keyed["A", "regression", 42, record["split"]]["held"]):
            raise ValueError(f"Inconsistent held-out episode identity for {record['split']}")
        if sha(root / record["checkpoint"]) != record["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {record['checkpoint']}")
        data = read_verified_predictions(root / record["predictions"], record["prediction_sha256"])
        data = audit_prediction(data, record, episodes)
        chunks[key[:3]].append(data)
        audit_timing(record["timing"], len(data["prediction"]))
        stats = {**score(data), "timing": record["timing"]}
        if record["method"] == "flow":
            stats["random"] = audit_random(root, record, data)
            stats["step_sensitivity"] = {str(n): step_sensitivity(data, n) for n in (4, 16)}
        folds[key] = stats
        event_rows.extend(replay_rows(data, record, episodes))

    seeds = {}
    for key, parts in sorted(chunks.items()):
        full = {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
        ids = set(zip(full["episode_uid"], full["row_index"], strict=True))
        if len(ids) != 14_896 or len(ids) != len(full["prediction"]) or full["alignment"].sum() != 32:
            raise ValueError("Three held-out folds must cover all 14,896 labels and 32 alignment events once")
        seeds[key] = score(full)

    matched_fold = [paired_result(key, folds) for key in sorted(folds) if key[1] == "flow"]
    matched_seed = [
        {
            **paired_result((a, "flow", s), seeds),
            "historical_vs_a_regression": historical_gate(seeds[a, "flow", s], seeds["A", "regression", s]),
        }
        for a in ARMS
        for s in SEEDS
    ]
    summary = {
        "folds": [
            {"arm": a, "method": m, "seed": s, "split": f, **row}
            for (a, m, s, f), row in sorted(folds.items())
        ],
        "seeds": [{"arm": a, "method": m, "seed": s, **row} for (a, m, s), row in sorted(seeds.items())],
        "matched_per_fold": matched_fold,
        "matched_per_seed": matched_seed,
    }
    with (root / "event_replay.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(event_rows[0]))
        writer.writeheader()
        writer.writerows(event_rows)
    write_json(root / "summary.json", summary)
    report_sources = (
        Path(__file__),
        Path(__file__).with_name("teleop_flow_diagnostics.py"),
        Path(__file__).parents[1] / "force_control" / "capture_annotations.py",
    )
    write_json(
        root / "final_audit.json",
        {
            "models_verified": len(records),
            "random_artifacts_verified": 18,
            "independent_raw_reference_checks": len(records),
            "heldout_rows_per_arm_method_seed": 14_896,
            "alignment_events_per_arm_method_seed": 32,
            "event_replay_rows": len(event_rows),
            "verified_heldout_windows_per_result": {
                f"{a}/{m}/{s}/{fold}": row["timing"]["path"]["verified_heldout_windows"]
                for (a, m, s, fold), row in sorted(folds.items())
            },
            "evaluation_source_sha256": {str(p.resolve()): sha(p) for p in report_sources},
            "summary_sha256": sha(root / "summary.json"),
            "event_replay_sha256": sha(root / "event_replay.csv"),
        },
    )
    write_report(root, summary, report)
    return summary


def reproduction_commands(root, experiment):
    """Build PowerShell commands against the recorded input and output paths."""
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    prepared = next(Path(p).parent for p in protocol["fingerprints"] if Path(p).name == "manifest.json")
    record = next(r for r in experiment["records"] if r["method"] == "regression")
    baseline = Path(record["checkpoint"]).parent

    def quoted(path):
        return "'" + str(path.resolve()).replace("'", "''") + "'"

    entry = (
        "uv run --no-project --python outputs/force_student/.venv/Scripts/python.exe "
        "python -B -m lerobot.force_student.teleop_flow_experiment"
    )
    args = f"--prepared {quoted(prepared)} --baseline {quoted(baseline)} --output {quoted(root)}"
    return [
        "```powershell",
        "$env:PYTHONPATH=(Resolve-Path src).Path",
        *[f"{entry} {args} --stage {stage}" for stage in ("train", "evaluate")],
        "```",
    ]


def write_report(root, summary, experiment):
    """Explain gate outcomes without treating old trajectories as closed-loop trials."""
    seeds = summary["seeds"]
    folds = summary["folds"]
    lines = [
        "# 流匹配小脑离线对照",
        "",
        "完成 18 次流匹配训练和 18 个回归基线复核。两种输出方式均使用相同的双层 GRU128、5 帧历史和逐拍位置偏移目标。",
        "主结果使用 8 步 Euler 积分和固定零起点。另评估 4、16 步及 128 个固定随机起点。",
        "",
        "## 指定首次接触事件与各阶段表现",
        "",
        "|输入和采样|输出方式|种子|候选目标增量 °|候选剩余闭向超前 °|目标误差 °|对齐 MAE °|对齐错误闭合 / 32|保力 MAE °|松开 MAE °|松开错误闭合|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in seeds:
        stage, event = row["stages"], row["event"]
        method = "流匹配" if row["method"] == "flow" else "回归"
        lines.append(
            f"|{row['arm']}|{method}|{row['seed']}|{event['delta_deg']:+.3f}|"
            f"{event['remaining_closing_lead_deg']:.3f}|{event['error_deg']:.3f}|"
            f"{stage['alignment']['mae_deg']:.3f}|{stage['alignment']['wrong_close']}|"
            f"{stage['hold']['mae_deg']:.4f}|{stage['opening']['mae_deg']:.4f}|{stage['opening']['wrong_close']}|"
        )
    lines += [
        "",
        "A 使用五点力趋势和原阶段采样，D 使用两点力趋势并提高精确接触帧的采样比例。",
        "候选目标增量相对上次成功发送目标计算，正值为继续闭合。目标误差以原日志成功提交的目标为参考。",
        "",
        "## 配对比较与筛选",
        "",
        "|输入和采样|种子|对齐 MAE 差 °|保力 MAE 差 °|松开 MAE 差 °|相对 A 回归的筛选结果|",
        "|---|---:|---:|---:|---:|---|",
    ]
    stage_names = {"approach": "接近", "precontact": "接触前", "hold": "保力", "opening": "松开"}
    for pair in summary["matched_per_seed"]:
        diff, gate = pair["flow_minus_regression"], pair["historical_vs_a_regression"]
        reasons = []
        if not gate["event_pass"]:
            reasons.append("指定事件")
        reasons.extend(stage_names[stage] for stage, passed in gate["preserved"].items() if not passed)
        if gate["new_alignment_wrong"]:
            reasons.append("新增对齐错误闭合")
        if not gate["opening_wrong_not_increased"]:
            reasons.append("松开错误闭合增加")
        result = "通过" if gate["pass"] else "未通过（" + "、".join(reasons) + "）"
        lines.append(
            f"|{pair['arm']}|{pair['seed']}|{diff['alignment']['mae_deg']:+.3f}|"
            f"{diff['hold']['mae_deg']:+.4f}|{diff['opening']['mae_deg']:+.4f}|{result}|"
        )
    lines += [
        "",
        "差值为流匹配减去同方案回归。相对 A 回归的筛选沿用指定事件误差减半、阶段 MAE/P95 退化不超过 5% 和错误闭合约束。",
        "",
    ]
    for arm in ARMS:
        items = [r for r in summary["matched_per_seed"] if r["arm"] == arm]
        improved = sum(r["flow_minus_regression"]["alignment"]["mae_deg"] < 0 for r in items)
        passed = sum(r["historical_vs_a_regression"]["pass"] for r in items)
        arm_rows = [r for r in folds if r["arm"] == arm and r["method"] == "flow"]
        timely = sum(r["timing"]["path"]["p99_ms"] <= 5 for r in arm_rows)
        lines.append(
            f"- {arm} 流匹配的对齐误差在 {improved}/3 个种子上低于同方案回归，{passed}/3 个种子通过原修复筛选，{timely}/9 个模型达到完整离线路径 P99≤5 ms。"
        )
    lines += [
        "",
        "## 随机起点与延迟",
        "",
        "|输入和采样|种子|指定事件随机闭合比例|目标偏移标准差 °|4 步目标增量 °|16 步目标增量 °|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in folds:
        if row["method"] == "flow" and row["random"]["event"] is not None:
            event = row["random"]["event"]
            lines.append(
                f"|{row['arm']}|{row['seed']}|{event['closing_fraction']:.1%}|{event['std_deg']:.3f}|"
                f"{row['step_sensitivity']['4']['event_delta_deg']:+.3f}|{row['step_sensitivity']['16']['event_delta_deg']:+.3f}|"
            )
    lines += [
        "",
        "|输入和采样|输出方式|模型 P99 范围 ms|完整离线路径 P99 范围 ms|完整路径最大值 ms|最高超 20 ms 比例|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        for method in METHODS:
            timing = [r["timing"] for r in folds if r["arm"] == arm and r["method"] == method]
            model = [x["model"]["p99_ms"] for x in timing]
            path = [x["path"]["p99_ms"] for x in timing]
            maximum = max(x["path"]["max_ms"] for x in timing)
            late = max(x["path"]["over_20ms_fraction"] for x in timing)
            name = "流匹配" if method == "flow" else "回归"
            lines.append(
                f"|{arm}|{name}|{min(model):.3f}～{max(model):.3f}|{min(path):.3f}～{max(path):.3f}|{maximum:.3f}|{late:.3%}|"
            )
    eligible = [
        arm
        for arm in ARMS
        if all(
            r["historical_vs_a_regression"]["pass"] for r in summary["matched_per_seed"] if r["arm"] == arm
        )
        and all(
            r["timing"]["path"]["p99_ms"] <= 5 for r in folds if r["arm"] == arm and r["method"] == "flow"
        )
    ]
    lines += [
        "",
        "## 控制接口适配建议",
        "",
        ("建议优先评审 " + "、".join(eligible) + " 的控制接口适配，后续应用仍需独立闭环验证。")
        if eligible
        else "本轮没有方案同时通过原修复筛选和完整离线路径预算，建议暂缓控制接口适配。",
        "",
        "完整逐折、逐种子指标、错误闭合事件清单、随机起点分布和延迟分位数见 `summary.json`。`event_replay.csv` 保留全部 32 个事件前后 200 ms 的原日志观察与候选值。",
        "",
        "数据来自六段轨迹、两次采集。逐帧预测沿用旧控制器产生的后续观测，当前证据限于参考目标的预测误差及软件延迟。保力和松开指标衡量动作拟合。",
    ]
    test_file = root / "targeted.xml"
    if test_file.is_file():
        # The local test artifact is generated by pytest for this experiment.
        suites = list(ElementTree.parse(test_file).iter("testsuite"))  # noqa: S314
        counts = {
            name: sum(int(suite.get(name, 0)) for suite in suites)
            for name in ("tests", "errors", "failures", "skipped")
        }
        passed = counts["tests"] - counts["errors"] - counts["failures"] - counts["skipped"]
        skip_messages = sorted({e.get("message", "") for suite in suites for e in suite.iter("skipped")})
        lines.extend(
            [
                "",
                f"定向测试 {passed} 通过，{counts['skipped']} 跳过，{counts['failures']} 失败，{counts['errors']} 错误。",
            ]
        )
        if skip_messages:
            lines.append("跳过原因见 `targeted.xml`。" + " / ".join(skip_messages))
    lines.extend(["", "## 复跑命令", "", *reproduction_commands(root, experiment)])
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
