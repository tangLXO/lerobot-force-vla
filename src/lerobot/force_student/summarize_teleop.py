"""Summarize frozen teleop experiments without confusing offline errors with control success."""

import argparse
import json
from pathlib import Path

import numpy as np

from .train_teleop import STAGES, write_json


def summarize(root):
    """Pool disjoint held-out episodes per seed, then describe seed variability."""
    report = json.loads((root / "report.json").read_text())
    if report.get("complete") is not True or len(report["results"]) != 72:
        raise ValueError("expected all 72 completed fits")
    groups = {}
    for family, prefix in (
        ("episode_cv", "episode_fold"),
        ("run_holdout", "run_holdout"),
        ("all_train_fit", "all_train"),
    ):
        groups[family] = {}
        for contract in sorted({r["contract"] for r in report["results"]}):
            seeds = []
            for seed in report["seeds"]:
                records = [
                    r
                    for r in report["results"]
                    if r["contract"] == contract and r["seed"] == seed and r["split"].startswith(prefix)
                ]
                metrics = {}
                for stage in ("all", *STAGES, "alignment_exact"):
                    selected = [r["metrics"][stage] for r in records if stage in r["metrics"]]
                    n = sum(m["n"] for m in selected)
                    metrics[stage] = {
                        "n": n,
                        "mae_deg": sum(m["mae_deg"] * m["n"] for m in selected) / n,
                        "closing_fraction": sum(m["closing_fraction"] * m["n"] for m in selected) / n,
                    }
                metrics["balanced_stage_mae_deg"] = float(np.mean([metrics[s]["mae_deg"] for s in STAGES]))
                seeds.append({"seed": seed, "metrics": metrics})
            summary = {"seeds": seeds}
            for stage in ("all", *STAGES, "alignment_exact"):
                values = [s["metrics"][stage]["mae_deg"] for s in seeds]
                summary[stage] = {
                    "mean_mae_deg": float(np.mean(values)),
                    "min_mae_deg": float(min(values)),
                    "max_mae_deg": float(max(values)),
                }
            values = [s["metrics"]["balanced_stage_mae_deg"] for s in seeds]
            summary["balanced_stage"] = {
                "mean_mae_deg": float(np.mean(values)),
                "min_mae_deg": min(values),
                "max_mae_deg": max(values),
            }
            groups[family][contract] = summary
    write_json(root / "summary.json", groups)
    lines = [
        "# 遥操作小脑四组合训练报告",
        "",
        "72 次拟合完成，12 份全数据候选权重。均为离线模型，尚未接入 Owner 或真机。",
        "",
        "## 同运行内留段验证",
        "",
        "三折各留出一段 3 N 和一段 5 N，按种子汇总全部留出预测。以下为三个种子的平均目标位置绝对误差，单位度。",
        "",
        "|组合|全部|接近|接触邻域|保力|松开|32 帧对齐|阶段均衡|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for contract, item in groups["episode_cv"].items():
        values = [item[s]["mean_mae_deg"] for s in ("all", *STAGES, "alignment_exact", "balanced_stage")]
        lines.append("|" + contract + "|" + "|".join(f"{v:.4f}" for v in values) + "|")
    lines += [
        "",
        "## 种子波动与跨运行诊断",
        "",
        "|组合|阶段均衡误差：三种子范围|跨运行平均误差|全数据拟合误差|",
        "|---|---:|---:|---:|",
    ]
    for contract, item in groups["episode_cv"].items():
        spread = item["balanced_stage"]
        lines.append(
            f"|{contract}|{spread['min_mae_deg']:.4f}～{spread['max_mae_deg']:.4f}|"
            f"{groups['run_holdout'][contract]['all']['mean_mae_deg']:.4f}|"
            f"{groups['all_train_fit'][contract]['all']['mean_mae_deg']:.4f}|"
        )
    lines += [
        "",
        "## 对齐帧是否仍在闭合",
        "",
        "以下是 32 个对齐事件 × 3 个种子的留出预测，共 96 次模型输出，不是 96 次独立物理实验。旧标签均为开向撤回目标。",
        "",
        "|组合|闭向输出次数|总预测数|",
        "|---|---:|---:|",
    ]
    for contract, item in groups["episode_cv"].items():
        count = sum(
            round(s["metrics"]["alignment_exact"]["closing_fraction"] * s["metrics"]["alignment_exact"]["n"])
            for s in item["seeds"]
        )
        n = sum(s["metrics"]["alignment_exact"]["n"] for s in item["seeds"])
        lines.append(f"|{contract}|{count}|{n}|")
    lines += [
        "",
        "## 证据与限制",
        "",
        "- GRU128、20 帧历史，SmoothL1，AdamW lr=0.001、weight_decay=0.0001，60 轮，batch128。每批四阶段各抽 32 个样本；同种子同划分的四组使用相同抽样顺序。",
        "- 归一化只用训练 episode，输入统计对训练窗口覆盖的观察按行去重；目标统计只用训练标签。保留全部合格对齐记录，不按后续效果筛掉过冲样本。",
        "- 三折 episode 验证仍共享采集运行，可能偏乐观；按运行留出同时改变了目标力（3 N/5 N），不能单独归因于泛化。仅两次采集运行，不把帧或随机种子当作独立实机重复。",
        "- 所有预测使用日志中的真实过去状态，即 teacher-forced 离线评估；误差低不证明自主闭环稳定，也不证明旧 Teacher 动作最优。",
        "- 两种输出均换算为最终目标位置误差，不横向比较训练 loss。全部 72 份 checkpoint 均重新加载并在 CPU 对前 32 条测试输入核对预测完全一致；这不是 GPU/CPU 全预测一致性检查。",
        "- 训练与接口定向/兼容测试 168 passed（tests.xml），未运行全仓或硬件测试。训练入口及汇总工具通过定向 pre-commit。",
        "- 原始控制日志和准备缓存哈希、mtime 前后核验通过；没有修改原始数据或旧权重，没有启动机器人或相机。",
        "- report.json 保存逐模型结果、源身份、训练曲线、归一化与划分；每模型 predictions.npz 保存 episode UID、原行号与原单位预测。summary.json 保存每种子汇总。",
        "- all_train_*.pt 共 12 份是后续离线集成候选，明确标记 offline_only_not_owner_integrated，不可直接交给旧加载器。",
        "",
    ]
    if (root / "final_audit.json").exists():
        audit = json.loads((root / "final_audit.json").read_text())
        largest = max(r["max_target_difference_deg"] for r in audit["cpu_full_fit_replay"])
        lines += [
            "## 最终产物核验（2026-11-16）",
            "",
            "72 份权重哈希与全部已存预测的指标独立复算通过，原件及缓存保持不变。",
            f"12 份全数据权重在 CPU 对全部 14,896 条输入复算，与保存的 GPU 预测最大目标差为 {largest:.6f}°，不是零容差跨设备一致。",
            "precision_diagnosis.json 对最大差异的一份权重复查：cuDNN 默认允许 TF32；关闭后 CPU/GPU 最大目标差从约 0.0747° 降至约 0.0001905°。只复查该模型，不能外推所有权重均达到这个差异。",
            "这轮训练和主报告指标使用原 GPU 默认精度；未重新训练或覆盖旧结果。上线前需固定推理精度并重新核验完整推理路径。",
            "",
        ]
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return groups


def main():
    """Write human-readable and machine-readable summaries for a complete experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)


if __name__ == "__main__":
    main()
