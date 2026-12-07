"""Render stage-eight paired offline action scores and the training loss traces."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    """Show the weighting convention and the observed seed variation on both development recordings."""
    folder = Path(__file__).resolve().parent
    data = pd.read_csv(folder / "run_scores.csv").query("split == 'dev'")
    plt.rcParams.update(
        {
            "font.family": ["Microsoft YaHei", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    )
    order = ["S0", "S1", "S2", "S3", "SLOW", "S4", "S5", "GRU_20261117", "GRU_multicontact"]
    labels = [
        "无触觉",
        "当前力",
        "20 ms 快",
        "200 ms 力",
        "全模态慢",
        "双尺度",
        "100 ms B2",
        "旧瓶 GRU",
        "多接触 GRU",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 6.4), sharex=True, layout="constrained")
    for col, (obj, title) in enumerate([("bottle", "红盖瓶"), ("small_plush_toy", "玩偶")]):
        d = data[data.object.eq(obj)]
        for row, metrics in enumerate(
            [("mae_deg", "equal_phase_mae_deg"), ("direction_accuracy", "equal_phase_direction")]
        ):
            ax = axes[row, col]
            for off, (metric, style, name, color) in enumerate(
                zip(metrics, ["o", "D"], ["全拍", "加载、保力等权"], ["#2573a1", "#b25d27"], strict=True)
            ):
                xs = np.arange(len(order)) + (off - 0.5) * 0.20
                for i, candidate in enumerate(order):
                    ys = d.loc[d.model.eq(candidate), metric].to_numpy() * (100 if row else 1)
                    ax.vlines(xs[i], ys.min(), ys.max(), color=color, lw=1.4)
                    ax.scatter(
                        xs[i], ys.mean(), marker=style, color=color, s=23, label=name if i == 0 else None
                    )
            ax.axvspan(4.65, 6.35, color="#e8f1e9", alpha=0.6, zorder=-5)
            ax.set_xticks(np.arange(len(labels)), labels, rotation=27, ha="right")
            ax.grid(axis="y", lw=0.45, alpha=0.24)
            if row == 0:
                ax.set_title(title)
                ax.set_ylabel("下一拍动作 MAE (°/拍)")
                ax.set_yscale("log")
                ax.set_ylim(0.009, 0.70)
                ax.set_yticks([0.01, 0.03, 0.10, 0.30, 0.60], ["0.01", "0.03", "0.10", "0.30", "0.60"])
                ax.legend(frameon=False, fontsize=8)
            else:
                ax.set_ylabel("收紧、保持、放松的正确率 (%)")
                ax.set_ylim(35, 100)
    fig.supxlabel("点为各自训练种子的均值，线段为种子范围。两条录像都曾用于开发。", fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"feedback_comparison.{ext}", dpi=160)
    plt.close(fig)
    curves = pd.read_csv(folder / "learning_curves.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    for cand, color in [("S0", "#71818a"), ("S4", "#b76828"), ("S5", "#326c8b")]:
        d = curves[curves.model.eq(cand)].groupby("step").loss.agg(["mean", "min", "max"])
        ax.plot(d.index, d["mean"], label=cand, c=color, lw=1.6)
        ax.fill_between(d.index, d["min"], d["max"], color=color, alpha=0.14)
    ax.set(
        xlabel="真实优化器更新", ylabel="标准化动作 Smooth L1", title="新训基线、双尺度和冻结参考的训练记录"
    )
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(folder / "training_curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
