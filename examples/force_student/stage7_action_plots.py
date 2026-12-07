"""Render stage-seven action and training curves from saved predictions and optimizer logs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {
    "B0": "#8c6147",
    "B1": "#4676a3",
    "B2": "#137969",
    "C0": "#56697b",
    "C1": "#166b9a",
    "C2": "#a75b2e",
    "Teacher": "#263942",
}
NAMES = {
    "B0": "B0  无触觉",
    "B1": "B1  当前力",
    "B2": "B2  力与位置历史",
    "C0": "C0  正确目标",
    "C1": "C1  预测牛顿数",
    "C2": "C2  任务向量",
}


def export(fig, folder, name):
    for extension in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{extension}", dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def training(small, condition):
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.2), constrained_layout=True)
    for ax, folder, kinds, title in zip(
        axes,
        (small, condition),
        (("B0", "B1", "B2"), ("C0", "C1", "C2")),
        ("局部触觉输入", "大小脑任务条件"),
        strict=True,
    ):
        curves = pd.read_csv(folder / "training_curves.csv")
        for kind in kinds:
            s = (
                curves[curves.model.str.fullmatch(kind + r"_s(42|43|44)")]
                .groupby("step")
                .loss.agg(["median", "min", "max"])
            )
            ax.fill_between(s.index, s["min"], s["max"], color=COLORS[kind], alpha=0.12)
            ax.plot(s.index, s["median"], label=NAMES[kind], color=COLORS[kind], lw=1.7)
        ax.set(title=title, xlabel="优化器更新次数", yscale="log")
        ax.grid(axis="y", color="#dce1e3", lw=0.65)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("训练批次 Smooth L1 损失（对数刻度）")
    export(fig, small, "training_curves")


def feedback(small):
    df = pd.read_parquet(small / "predictions.parquet")
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.1), constrained_layout=True)
    titles = {"bottle": "瓶子　268 个反馈动作", "small_plush_toy": "玩偶　230 个反馈动作"}
    for ax, (obj, g) in zip(axes, df[df.split.eq("dev")].groupby("object_id", sort=True), strict=True):
        g = g.sort_values("source_ns" if "source_ns" in g else "decision_anchor_ns")
        x = (g.decision_anchor_ns - g.decision_anchor_ns.iat[0]) / 1e9
        ax.plot(x, g.delta_close_deg, color=COLORS["Teacher"], lw=1.45, label="Teacher 成功提交")
        for family, line in (("B0", "--"), ("B2", "-")):
            value = g[[f"{family}_s{s}" for s in (42, 43, 44)]].median(axis=1)
            ax.plot(x, value, color=COLORS[family], lw=1.1, ls=line, label=NAMES[family])
        ax.axhline(0, color="#bbc5c8", lw=0.7, zorder=0)
        ax.set(title=titles[obj], ylabel="闭向修正（°/拍）", xlim=(0, x.max()))
        ax.grid(axis="y", color="#e0e4e5", lw=0.6)
    axes[0].legend(ncol=3, frameon=False, loc="upper right", fontsize=8)
    axes[-1].set_xlabel("距首个反馈动作的录像时间（秒）")
    export(fig, small, "feedback_actions")


def task_conditions(folder):
    df = pd.read_csv(folder / "counterfactual_actions.csv").sort_values("probe_target_N")
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.05), constrained_layout=True)
    for obj, label, marker in (("bottle", "瓶子", "o"), ("plush", "玩偶", "s")):
        g = df[df.predicted_object.eq(obj)]
        axes[0].plot(g.probe_target_N, g.c1_force_N, marker=marker, label=label)
        ax = axes[1 if obj == "bottle" else 2]
        for variant in ("C0", "C1", "C2"):
            a = g[[f"{variant}_s{s}_delta_deg" for s in (42, 43, 44)]].median(axis=1)
            ax.plot(g.probe_target_N, a, marker="o", ms=3.5, color=COLORS[variant], label=NAMES[variant])
        ax.set(title=label + "的下一拍修正", ylabel="闭向增量（°/拍）")
    axes[0].plot([3, 6], [3, 6], ls="--", color="#7a8587", lw=0.8, label="指令值")
    axes[0].set(title="换数后的显式读出", ylabel="C1 预测（N）")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].legend(frameon=False, fontsize=7)
    for ax in axes:
        ax.set(xlabel="同一句话的指令力（N）", xticks=np.arange(3, 7))
        ax.grid(axis="y", color="#e0e4e5", lw=0.6)
    export(fig, folder, "force_swaps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[2] / "outputs/b601_algorithm_stage7"
    )
    root = parser.parse_args().out
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    )
    training(root / "small_brain", root / "condition_actions")
    feedback(root / "small_brain")
    task_conditions(root / "condition_actions")
