"""Score each epoch and compare the endpoints of the offline flow convergence study."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .teleop_flow_evaluation import compare, historical_gate, read_verified_predictions, score
from .train_teleop import write_json

SMALL_MOVE_DEG = 0.05
ENDPOINTS = {"shared": (60,), "constant": (120, 180), "reduced": (120, 180)}
SEEDS = (43, 44)
SPLITS = tuple(f"episode_fold{i}" for i in range(3))
BRANCH_LABELS = {"shared": "原预算", "constant": "延长训练", "reduced": "降学习率"}


def with_prediction(data: dict, pred: np.ndarray) -> dict:
    """Add one epoch's action offsets and compare with the actual submitted reference."""
    pred = np.asarray(pred, dtype=np.float64)
    if pred.shape != data["label"].shape or not np.isfinite(pred).all():
        raise ValueError("Prediction offsets must be finite and match the logged rows")
    return {
        **data,
        "prediction": pred,
        "error_deg": np.abs(pred - data["label"]),
        "delta_deg": pred - data["lead_deg"],
        "candidate_deg": data["measured_deg"] + data["close_sign"] * pred,
    }


def score_epoch(data: dict) -> dict:
    """Reuse the first-contact score and add the prescribed small-motion strata."""
    result = score(data)
    groups, label_delta, delta = (data[k] for k in ("groups", "label_delta_deg", "delta_deg"))
    masks = {
        "hold_small": (groups == 2) & (np.abs(label_delta) <= SMALL_MOVE_DEG),
        "opening_moving": (groups == 3) & (label_delta < 0),
        "opening_stopped": (groups == 3) & (label_delta == 0),
    }
    for name, mask in masks.items():
        error = data["error_deg"][mask]
        wrong = mask & (delta > 0) & (label_delta < 0)
        result["stages"][name] = {
            "n": int(error.size),
            "mae_deg": float(error.mean()) if error.size else None,
            "p95_deg": float(np.percentile(error, 95)) if error.size else None,
            "max_deg": float(error.max()) if error.size else None,
            "wrong_close": int(wrong.sum()),
            "wrong_ids": [
                [str(uid), int(index)]
                for uid, index in zip(data["episode_uid"][wrong], data["row_index"][wrong], strict=True)
            ],
        }
    return result


def _read_endpoint(root: Path, record: dict, role: str) -> dict:
    rows_key = f"{role}_rows"
    rows = read_verified_predictions(root / record[rows_key], record[f"{rows_key}_sha256"])
    predictions = read_verified_predictions(root / record["predictions"], record["predictions_sha256"])
    data = with_prediction(rows, predictions[role])
    if score_epoch(data) != record[role]:
        raise ValueError("Endpoint score does not reproduce the stored per-epoch score")
    return data


def _pooled_held(parts: list[dict]) -> dict:
    pooled = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    keys = set(zip(pooled["episode_uid"], pooled["row_index"], strict=True))
    if len(keys) != 14_896 or len(keys) != len(pooled["prediction"]) or pooled["alignment"].sum() != 32:
        raise ValueError(
            "Held-out folds must jointly cover the 14,896 replay rows and 32 exact contacts once"
        )
    return score_epoch(pooled)


def _historical_baselines(archive_root: Path) -> dict:
    archive = json.loads((archive_root / "report.json").read_text(encoding="utf-8"))
    if not archive["complete"]:
        raise ValueError("Incomplete historical regression archive")
    keys = ("arm", "seed", "split")
    baselines = {}
    for entry in archive["records"]:
        if entry["method"] != "regression" or entry["seed"] not in SEEDS:
            continue
        key = tuple(entry[k] for k in keys)
        if key in baselines:
            raise ValueError(f"Duplicate historical regression entry {key}")
        baselines[key] = read_verified_predictions(
            archive_root / entry["predictions"], entry["prediction_sha256"]
        )
    if set(baselines) != {(a, seed, split) for a in ("A", "D") for seed in SEEDS for split in SPLITS}:
        raise ValueError("Historical archive must contain both A and D regression baselines for every pair")
    return baselines


def _endpoint_summary(root: Path, by_epoch: dict, baselines: dict) -> tuple[list[dict], list[dict]]:
    fold_rows, seed_rows = [], []
    for seed in SEEDS:
        original_a = _pooled_held([baselines["A", seed, split] for split in SPLITS])
        original_d = _pooled_held([baselines["D", seed, split] for split in SPLITS])
        base = None
        for branch, epochs in ENDPOINTS.items():
            for epoch in epochs:
                parts = []
                for split in SPLITS:
                    entry = by_epoch[seed, split, branch, epoch]
                    held = _read_endpoint(root, entry, "held")
                    original = baselines["D", seed, split]
                    for name in ("episode_uid", "row_index", "groups", "precontact", "alignment", "label"):
                        if not np.array_equal(held[name], original[name]):
                            raise ValueError(
                                f"Historical paired population changed for {seed}/{split}/{name}"
                            )
                    parts.append(held)
                    changes, event_changes = compare(entry["held"], score_epoch(original))
                    fold_rows.append(
                        {
                            **{
                                k: entry[k]
                                for k in ("seed", "split", "branch", "epoch", "lr", "train", "held")
                            },
                            "held_minus_d_regression": changes,
                            "event_minus_d_regression": event_changes,
                        }
                    )
                held = _pooled_held(parts)
                if branch == "shared":
                    base = held
                versus_60, event_versus_60 = compare(held, base)
                versus_d, event_versus_d = compare(held, original_d)
                seed_rows.append(
                    {
                        "seed": seed,
                        "branch": branch,
                        "epoch": epoch,
                        "held": held,
                        "held_minus_shared60": versus_60,
                        "event_minus_shared60": event_versus_60,
                        "held_minus_d_regression": versus_d,
                        "event_minus_d_regression": event_versus_d,
                        "historical_gate": historical_gate(held, original_a),
                        "historical_event_mae_limit_deg": original_a["event"]["error_deg"] * 0.5,
                        "regression_d": original_d,
                    }
                )
    return fold_rows, seed_rows


def _last_window_statistics(by_epoch: dict) -> list[dict]:
    rows = []
    for seed in SEEDS:
        for split in SPLITS:
            for branch in ("constant", "reduced"):
                records = [by_epoch[seed, split, branch, epoch] for epoch in range(141, 181)]
                series = {"fixed_loss": [record["fixed_loss"] for record in records]}
                for role in ("train", "held"):
                    for stage in ("hold", "hold_small", "opening", "opening_moving", "opening_stopped"):
                        series[f"{role}_{stage}_mae_deg"] = [
                            record[role]["stages"][stage]["mae_deg"] for record in records
                        ]
                metrics = {}
                for name, values in series.items():
                    before, after = float(np.mean(values[:20])), float(np.mean(values[20:]))
                    relative = (after / before - 1) * 100 if before else None
                    metrics[name] = {
                        "mean_epochs_141_160": before,
                        "mean_epochs_161_180": after,
                        "std_epochs_161_180": float(np.std(values[20:])),
                        "change_pct": relative,
                        "improvement_gt_5pct": relative is not None and relative < -5,
                    }
                rows.append({"seed": seed, "split": split, "branch": branch, "metrics": metrics})
    return rows


def _write_curves(root: Path, records: list[dict]) -> None:
    rows = []
    for record in records:
        row = {k: record[k] for k in ("seed", "split", "branch", "epoch", "lr", "train_loss", "fixed_loss")}
        for role in ("train", "held"):
            scored = record[role]
            for stage, stats in scored["stages"].items():
                for key in ("n", "mae_deg", "p95_deg", "max_deg", "wrong_close"):
                    row[f"{role}_{stage}_{key}"] = stats[key]
            for key in ("delta_deg", "withdrawal_deg", "remaining_closing_lead_deg", "error_deg"):
                row[f"{role}_specified_event_{key}"] = scored["event"][key] if scored["event"] else None
        rows.append(row)
    with (root / "epoch_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(root: Path, summary: dict) -> None:
    seed_rows = summary["endpoints_by_seed"]
    lines = [
        "# D 组流匹配训练收敛对照",
        "",
        "种子 43、44 各完成三折。每折前 60 轮共用，随后分别以 0.001 和 0.0003 续训到第 180 轮。",
        "18 个方法与数据划分的对照结果共保存 1,800 份独立轮次权重。主要比较第 180 轮，保留第 60 和 120 轮用于观察变化。",
        "",
        "动作误差按每拍候选位置与日志成功提交的位置之差计算，单位为度。表中每个种子合并三折留出预测。指定首次接触只在其留出折计分。",
        "",
        "|种子|方法|轮次|保力 MAE|保力小动作 MAE|松开 MAE|松开还在动 / 已停住 MAE|松开时错误闭合|指定接触目标增量|指定接触误差|全部接触事件错误闭合|通过原筛选|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for entry in seed_rows:
        event = entry["held"]["event"]
        stages = entry["held"]["stages"]
        gate = "是" if entry["historical_gate"]["pass"] else "否"
        lines.append(
            f"|{entry['seed']}|{BRANCH_LABELS[entry['branch']]}|{entry['epoch']}|"
            f"{stages['hold']['mae_deg']:.4f}|{stages['hold_small']['mae_deg']:.4f}|"
            f"{stages['opening']['mae_deg']:.4f}|{stages['opening_moving']['mae_deg']:.4f} / "
            f"{stages['opening_stopped']['mae_deg']:.4f}|{stages['opening']['wrong_close']}|"
            f"{event['delta_deg']:+.3f}|{event['error_deg']:.3f}|{stages['alignment']['wrong_close']} / 32|{gate}|"
        )
    lines += [
        "",
        "正的目标增量表示继续闭合。保力小动作按旧目标每拍变化不超过 0.05° 计。松开时分别评估旧目标仍向开和完全停止的帧。",
        "",
        "## 第 180 轮与配对基线的差值",
        "",
        "负值表示 MAE 降低。D 回归使用相同的输入、采样、种子和留出折。首次接触沿用 A 回归误差至少减半等原筛选标准。",
        "",
        "|种子|续训方式|保力 MAE 比第 60 轮 / D 回归|松开 MAE 比第 60 轮 / D 回归|首次接触方向|首次接触误差上限|",
        "|---|---|---:|---:|---|---:|",
    ]
    for entry in seed_rows:
        if entry["epoch"] != 180:
            continue
        delta = entry["held"]["event"]["delta_deg"]
        direction = "撤回" if delta < 0 else ("闭合" if delta > 0 else "不动")
        base, regression = entry["held_minus_shared60"], entry["held_minus_d_regression"]
        lines.append(
            f"|{entry['seed']}|{BRANCH_LABELS[entry['branch']]}|"
            f"{base['hold']['mae_deg']:+.4f} / {regression['hold']['mae_deg']:+.4f}|"
            f"{base['opening']['mae_deg']:+.4f} / {regression['opening']['mae_deg']:+.4f}|"
            f"{direction}|{entry['historical_event_mae_limit_deg']:.3f}|"
        )
    lines += ["", "## 最后 40 轮的变化", ""]
    fields = ("fixed_loss", "held_hold_mae_deg", "held_opening_mae_deg")
    for branch in ("constant", "reduced"):
        windows = [row for row in summary["last_window_statistics"] if row["branch"] == branch]
        counts = [sum(row["metrics"][metric]["improvement_gt_5pct"] for row in windows) for metric in fields]
        lines.append(
            f"- {BRANCH_LABELS[branch]}组在 6 个配对中，固定诊断损失有 {counts[0]} 个、留出保力 MAE 有 "
            f"{counts[1]} 个、留出松开 MAE 有 {counts[2]} 个，在最后 20 轮比此前 20 轮降低超过 5%。"
        )
    lines += [
        "",
        "5% 是描述末段趋势的参考。逐轮波动、末段均值和变化比例见 `summary.json`，每轮指标见 `epoch_metrics.csv`。",
        "此前已用于分析的事件和数据仍属于探索性离线回放。保力和松开误差反映位置目标拟合，数据来自两次采集。",
    ]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_convergence_report(root: Path, records: Iterable[dict], archive_root: Path) -> dict:
    """Write the complete paired endpoint, late-window and per-epoch comparison."""
    records = list(records)
    by_epoch = {(r["seed"], r["split"], r["branch"], r["epoch"]): r for r in records}
    expected = {
        (seed, split, branch, epoch)
        for seed in SEEDS
        for split in SPLITS
        for branch in ENDPOINTS
        for epoch in (range(1, 61) if branch == "shared" else range(61, 181))
    }
    if len(records) != len(by_epoch) or by_epoch.keys() != expected:
        raise ValueError("Convergence report needs all 1,800 distinct training epochs")
    folds, seeds = _endpoint_summary(root, by_epoch, _historical_baselines(archive_root))
    summary = {
        "unique_saved_epochs": len(records),
        "endpoints_by_fold": folds,
        "endpoints_by_seed": seeds,
        "last_window_statistics": _last_window_statistics(by_epoch),
        "final_both_seeds_pass": {
            branch: all(
                row["historical_gate"]["pass"]
                for row in seeds
                if row["branch"] == branch and row["epoch"] == 180
            )
            for branch in ("constant", "reduced")
        },
    }
    _write_curves(root, records)
    write_json(root / "summary.json", summary)
    _write_markdown(root, summary)
    return summary
