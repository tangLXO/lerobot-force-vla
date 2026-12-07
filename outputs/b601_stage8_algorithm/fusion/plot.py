"""Plot the predeclared slow-brain comparison and source-time release scores."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.titlelocation": "left",
        "pdf.fonttype": 42,
    }
)


def main():
    """Use only archived scores and per-frame predictions; all ribbons show three-seed ranges."""
    p = pd.read_parquet(HERE / "predictions.parquet").query("split=='dev'")
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 4.9), constrained_layout=True)
    for ax, (obj, d) in zip(axes, p.groupby("object_id", sort=True), strict=True):
        d = d.sort_values("source_ns")
        time = (d.source_ns.to_numpy() - d.source_ns.iat[0]) / 1e9
        for mask, colour, label in (
            (d.airborne, "#f2e4be", "双摄确认悬空"),
            (d.supported, "#c9e5da", "双摄确认已支撑"),
        ):
            ts = time[mask.to_numpy()]
            ax.axvspan(ts[0], ts[-1] + 0.02, color=colour, label=label)
        for family, colour, label in (
            ("H0", "#6f6a60", "无触觉"),
            ("H2", "#2073a3", "100 ms 摘要"),
            ("H3", "#177553", "另加小脑 200 ms 表征"),
        ):
            scores = d[[f"{family}_{s}_support_release" for s in (42, 43, 44)]].to_numpy()
            ax.plot(time, np.median(scores, axis=1), color=colour, lw=1.2, label=label)
        ax.axhline(0.5, color="#666666", ls="--", lw=0.9)
        ax.set(
            xlim=(time[0], time[-1]),
            ylim=(-0.03, 1.05),
            ylabel="释放分数",
            title="瓶子" if obj == "bottle" else "玩偶",
        )
    axes[0].legend(ncol=3, fontsize=7.5, loc="upper left", frameon=False)
    axes[-1].set_xlabel("录像时间（秒）")
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"support_scores.{ext}", dpi=155, bbox_inches="tight")
    plt.close(fig)
    curves = pd.read_csv(HERE / "curves.csv")
    fig, ax = plt.subplots(figsize=(5.9, 3.0), constrained_layout=True)
    for name, col in (("H0", "#6f6a60"), ("H1", "#b66c39"), ("H2", "#2073a3"), ("H3", "#177553")):
        a = curves[curves.variant.eq(name)].groupby("step").loss.agg(["min", "median", "max"])
        ax.fill_between(a.index, a["min"], a["max"], color=col, alpha=0.10)
        ax.plot(a.index, a["median"], label=name, color=col)
    ax.set(xlabel="优化器更新", ylabel="配平批次的交叉熵", title="同信息预算下的四个触觉条件")
    ax.legend(frameon=False, ncol=4)
    fig.savefig(HERE / "training_curves.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
