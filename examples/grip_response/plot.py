"""Plot real trial trajectories and within-block contrasts from analyze.py tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = {"sponge": "海绵", "bottle": "瓶子", "early": "建力早段", "late": "建力后段", "hold": "保持"}
COLORS = {"C": "#53677f", "S": "#006f65", "P": "#cd5619"}
LABEL = {"C": "空白 C", "S": "阶跃 S", "P": "单拍 P"}
MEAS = {"command_deg": "实发目标变化 (°)", "angle_deg": "实角变化 (°)", "force_N": "双指均力变化 (N)"}


def draw(root):
    plt.rcParams.update(
        {
            "font.family": ["Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bdc7d1",
            "font.size": 10,
        }
    )
    ids = pd.read_csv(root / "trials.csv")
    data = pd.read_csv(root / "individual.csv").merge(ids, on="id")
    data = data[~data.pilot]
    for obj, one in data.groupby("object"):
        for paired in (False, True):
            fig, axs = plt.subplots(3, 3, figsize=(14, 9))
            for col, stage in enumerate(("early", "late", "hold")):
                sub = one[one.stage == stage]
                axs[0, col].set_title(NAMES[stage], fontsize=14, pad=14)
                for row, (metric, name) in enumerate(MEAS.items()):
                    ax = axs[row, col]
                    ax.grid(axis="y", alpha=0.22)
                    ax.axhline(0, lw=0.65, color="#8595a6")
                    ax.axvline(0, lw=0.9, ls="--", color="#526072")
                    if not col:
                        ax.set_ylabel(name)
                    if row == 2:
                        ax.set_xlabel("相对第 0 拍写完 (ms)")
                    curves = {
                        a: g.pivot(index="ms", columns="block", values=metric) for a, g in sub.groupby("arm")
                    }
                    for a in ("SC", "PC", "SP") if paired else "CSP":
                        if not all(c in curves for c in a):
                            continue
                        df = curves[a[0]]
                        if paired:
                            df = df - curves[a[1]]
                        df = df.loc[-100:600]
                        color = COLORS[a[0]] if a != "SP" else "#72569b"
                        for _, v in df.items():
                            ax.step(df.index, v, where="post", lw=0.6, alpha=0.32, color=color)
                        ax.step(
                            df.index,
                            df.median(axis=1),
                            where="post",
                            lw=1.65,
                            linestyle={"S": "-", "C": ":", "P": "--", "SC": "-", "PC": "--", "SP": ":"}[a],
                            color=color,
                            label="−".join(a) if paired else LABEL[a],
                        )
                    ax.set_xlim(-100, 600)
                    ax.set_xticks(np.arange(-100, 601, 100))
            title = "区组内配对差" if paired else "独立重抓响应"
            fig.text(0.055, 0.956, f"{NAMES[obj]}  /  {title}", fontsize=19, weight="bold", color="#182f45")
            fig.text(
                0.055,
                0.919,
                "细线为各区组，粗线为中位数。闭合为正。虚线为实际提交写完时刻。",
                color="#455367",
            )
            handles, labels = axs[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, ncol=3, loc="upper right", bbox_to_anchor=(0.97, 0.97), frameon=False)
            fig.subplots_adjust(left=0.08, right=0.98, top=0.85, bottom=0.08, hspace=0.36, wspace=0.22)
            fig.savefig(root / f"{obj}-{'paired' if paired else 'trials'}.png", dpi=145)
            plt.close(fig)
    decision_plot(root)


def decision_plot(root):
    data = pd.read_csv(root / "decisions.csv")
    data = data[(data.pair == "SC") & (data.signal == "force_N") & (data.n == 6)]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for i, obj in enumerate(("sponge", "bottle")):
        for j, stage in enumerate(("early", "late", "hold")):
            ax = axes[i, j]
            d = data[(data.object == obj) & (data.stage == stage)]
            x = d.k.to_numpy()
            v, noise = d["median"].to_numpy(), d.noise.to_numpy()
            good = (v > noise) & (d.loo_above.to_numpy() == 6)
            ax.axhline(0, color="#94a3b8", lw=0.7)
            ax.fill_between(x, -noise, noise, color="#d9e2ed", alpha=0.78, label="空白差 P90")
            ax.plot(x, v, ".-", color="#086859", lw=1.6, ms=5, label="S−C 中位数")
            ax.scatter(x[good], v[good], color="#cd5619", s=26, zorder=4, label="6 次留一均越带")
            ax.set_title(f"{NAMES[obj]} · {NAMES[stage]}", loc="left", fontsize=13)
            ax.set_xticks([1, 4, 7, 10, 15, 20, 25, 29])
            ax.set_xlim(0.3, 29.7)
            ax.grid(axis="y", alpha=0.2)
            if not j:
                ax.set_ylabel("均力增量配对差 (N)")
            if i:
                ax.set_xlabel("实际决策拍 k")
    fig.text(0.06, 0.937, "第几拍能读到加力效果？", weight="bold", fontsize=20, color="#182f45")
    fig.text(
        0.06,
        0.885,
        "每点 6 个独立配对区组。各图纵轴量程不同。灰带表示同工况空白抓之间的变动范围。",
        color="#455367",
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper right", bbox_to_anchor=(0.975, 0.977), frameon=False)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.79, bottom=0.10, wspace=0.23, hspace=0.41)
    fig.savefig(root / "decision.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    draw(parser.parse_args().root)
