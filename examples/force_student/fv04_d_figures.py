"""Read-only figures of the D20 interruption, D training and V/D exposure imbalance."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_field_figures import grip, setup
from fv04_figures import (
    BAND,
    BLUE,
    COLOR,
    CORAL,
    GOLD,
    GRID,
    INK,
    MODELS,
    PURPLE,
    SLATE,
    TEAL,
    finish,
    foot,
    read,
    sheet,
    theme,
)


def interruption(root, out):
    folder = root / "dossier-v2"
    a = read(folder / "d20_score.json")
    r = pd.read_csv(folder / "post_stop.csv")
    table = grip(root / "teacher25b/dev-B/D20")
    fig = sheet(
        "24     装水扁瓶  ·  D20   /   3 N",
        "280 ms 时评分中断，此后仍有 136 次反馈提交",
        "红线为低力样本的到达时刻。双指均力按采样时刻绘制，浅绿带为 3 ± 0.25 N。评分沿用原规则，后续实测只用于诊断。",
        8.55,
    )
    ax = fig.add_axes([0.088, 0.52, 0.856, 0.234])
    setup(ax, "完整实测流     /     正式带内 0%    ·    计分覆盖 9.25%    ·    未通过", (0, 3), (0, 3.85))
    ax.axhspan(2.75, 3.25, color=BAND)
    ax.axvspan(0, a["low_arrival_ms"] / 1000, color=GRID, alpha=0.53)
    ax.axhline(3, color=TEAL, lw=0.9, ls="--")
    ax.axvline(a["low_arrival_ms"] / 1000, color=CORAL, lw=1.3, ls="--")
    ax.plot(table.t, table["mean"], color=INK, lw=1.75)
    ax.set_ylabel("双指均力（N）")
    ax.set_xlabel("首触后时间（s）", loc="right", labelpad=3)
    ax.set_yticks([0, 1, 2, 3])
    ax.annotate(
        f"首次进带   {a['raw_only_first_in_band_ms']:.1f} ms",
        (0.408, 2.76),
        (0.74, 1.25),
        color=TEAL,
        arrowprops={"color": TEAL, "arrowstyle": "->"},
    )
    ax.text(
        1.95,
        1.72,
        f"末秒实测均力    {a['raw_only_final_second_sample_mean_N']:.4f} N",
        color=SLATE,
        fontsize=11,
    )
    ax.text(
        1.95, 0.87, f"沿用原始全程做诊断    {a['raw_only_uncut_fraction']:.2%} 带内", color=INK, weight="bold"
    )
    ax.text(0.136, 3.33, "计分", ha="center", color=SLATE, fontsize=10.5)
    zoom = fig.add_axes([0.088, 0.155, 0.409, 0.228])
    setup(zoom, "低力前后     /     原生样本 #237", (243, 316), (-0.15, 2.92))
    b = table[table.t.between(0.240, 0.321)]
    for k, c, label in [("left", GOLD, "左指"), ("right", BLUE, "右指")]:
        zoom.plot(b.t * 1000, b[k], c=c, lw=1.35, marker="o", markersize=3.6, label=label)
    zoom.axvline(a["low_arrival_ms"], color=CORAL, lw=1.3, ls="--")
    zoom.plot(a["low_time_ms"], a["mean_N"], marker="o", color=CORAL, ms=5)
    zoom.set_xlabel("首触后时间（ms）", loc="right", labelpad=3)
    zoom.set_ylabel("单指力（N）")
    zoom.legend(loc="upper right", ncol=2)
    zoom.annotate(
        f"均力   {a['mean_N']:.4f} N",
        (a["low_time_ms"], a["mean_N"]),
        (287, 1.59),
        color=CORAL,
        arrowprops={"arrowstyle": "->", "color": CORAL},
    )
    fig.text(0.554, 0.405, "停后两次独立读回     /     没有自动回位", color=INK, fontsize=12.5, weight="bold")
    for y, label, x in [
        (0.337, "停机后", f"{r.mean_N.iloc[0]:.3f} N"),
        (0.283, f"{r.elapsed_s.iloc[1]:.1f} 秒后复核", f"{r.mean_N.iloc[1]:.3f} N"),
        (0.229, "两次实角相同", f"{r.angle_end_deg.iloc[1]:.3f}°"),
        (0.175, "每次核验", f"{int(r.pairs.iloc[0])} 对力样本，首尾七轴均失能"),
    ]:
        fig.text(0.554, y, label, color=SLATE, fontsize=11)
        fig.text(0.944, y, x, color=INK, ha="right", weight="bold", fontsize=11.5)
    fig.text(
        0.554, 0.111, "现场更正为仍在夹持。D21 只读，D22 未启动。", color=CORAL, fontsize=11.2, weight="bold"
    )
    foot(
        fig,
        "原始全程诊断按窗内已到达的 1,199 对有效样本计算。约 286.37 ms 提交 +6.113° 增量，实际停止原因为三秒窗结束。",
    )
    finish(fig, out, "d20_cut")


def curves(root, out):
    folder = root / "real-fits"
    df = pd.read_csv(folder / "learning.csv")
    z = pd.read_csv(folder / "results_5.csv")
    fig = sheet(
        "25     D 批实录训练  ·  14 次训练，5 次开发",
        "在新摆位预测示范动作，短时摘要已接近两个 GRU",
        "横轴为训练轮数，纵轴为闭向角增量 MAE（度 / 决策，对数轴）。上排自然抽样，下排阶段均衡。每种颜色对应五个配对种子。",
        8.85,
    )
    for i, mode in enumerate(("actual", "balanced")):
        name = ("自然抽样", "阶段均衡")[i]
        d = df[df.group.str.startswith(mode + "/")]
        for j, key in enumerate(("train_mae_deg", "dev_grasp_mae_deg")):
            axis = fig.add_axes([0.091 + j * 0.45, 0.505 - 0.312 * i, 0.392, 0.229])
            axis.set_yscale("log")
            title = name + "    /    " + ("训练批次" if j == 0 else "开发按抓等权")
            setup(axis, title, (0, 240), (0.00255, 0.097))
            axis.set_xticks([0, 50, 100, 150, 200, 235])
            ticks = [0.003, 0.005, 0.01, 0.02, 0.04, 0.08]
            axis.set_yticks(ticks, labels=[str(t) for t in ticks])
            axis.minorticks_off()
            axis.axvline(100, ls="--", color=SLATE, alpha=0.8, lw=1)
            if i == 1:
                axis.set_xlabel("训练轮数", loc="right", labelpad=3)
            for method in MODELS:
                part = d[d.method == method]
                color = COLOR[method]
                for _, s in part.groupby("train_seed"):
                    axis.plot(s.epoch, s[key], color=color, lw=0.8, alpha=0.23)
                median = part.groupby("epoch")[key].agg(["median", "size"])
                median = median[median["size"] == 5]
                axis.plot(median.index, median["median"], c=color, lw=1.7)
                if j == 1:
                    best = z[(z.experiment == mode) & (z.method == method)].iloc[0]
                    axis.scatter(
                        best.best_epoch_mean,
                        best.best_dev_grasp_mae_deg_mean,
                        color=color,
                        edgecolors="white",
                        s=34,
                        lw=0.7,
                        zorder=4,
                    )
    for i, m in enumerate(MODELS):
        fig.text(0.11 + i * 0.17, 0.792, "━━   " + m, c=COLOR[m], fontsize=11.2, weight="bold")
    fig.text(
        0.051,
        0.092,
        "粗线给出五个种子均有记录时的中位数。细线止于各自停止轮，圆点为各自最佳点的均值，虚线为第 100 轮。",
        fontsize=10.7,
        color=SLATE,
    )
    foot(
        fig,
        "共 50 次从头训练，选模与比较共用开发摆位。开发有效记录为 A 四次和 B 的一次 2 N。没有 B 的 3 N 合格开发记录。",
    )
    finish(fig, out, "d_learning")


def exposure(root, out):
    path = root / "dossier-v2"
    b = pd.read_csv(path / "b_order.csv")
    t = pd.read_csv(path / "sensitivity.csv")
    name = ["V 对照摆位", "D 训练摆位", "D 开发摆位"]
    fig = sheet(
        "26     取样顺序与条件比较",
        "B 瓶每次重摆后，首次 3 N 的大幅掉力都见于经典控制",
        "装水扁瓶分三次摆位，V 批两种学习策略各有三次 3 N 记录，全部发生在首次加载之后。不同摆位的数据仅作描述，不能配对归因。",
        8.3,
    )
    drops = fig.add_axes([0.091, 0.52, 0.854, 0.231])
    setup(drops, "B 瓶   /   各 3 N 试次在 20 ms 内的最大双指均力降幅", (0.35, 12.7), (-0.06, 3.12))
    drops.axhline(1, ls="--", color=SLATE, lw=1)
    drops.set_xticks(range(1, 13))
    drops.set_yticks([0, 1, 2, 3])
    drops.set_ylabel("掉力（N）")
    drops.set_xlabel("同一摆位内的第几次 3 N", loc="right", labelpad=3)
    for j, (episode, c, marker) in enumerate(
        [("V-B", BLUE, "o"), ("train-B", TEAL, "^"), ("dev-B", PURPLE, "s")]
    ):
        series = b[(b.episode == episode) & (b.target_N == 3)]
        x = series.target_exposure + (j - 1) * 0.19
        y = series.impulse_drop20_N
        drops.scatter(x, y, color=c, s=65, marker=marker, edgecolors="white", zorder=4, label=name[j])
        drops.annotate(
            f"{series.station.iloc[0]}   {y.iloc[0]:.3f} N",
            (x.iloc[0], y.iloc[0]),
            (2.1 + 0.41 * j, 2.87 - 0.61 * j),
            color=c,
            weight="bold",
            fontsize=10.4,
            arrowprops={"arrowstyle": "-", "color": c},
        )
    drops.legend(ncol=3, loc="upper right")
    m = fig.add_axes([0.09, 0.152, 0.524, 0.203])
    setup(m, "两瓶 × 两档力值，四格等权   /   带内比例（%）", (78, 94), (-0.32, 2.63))
    ids = ["I-P 2/25", "MLP-Summary", "MLP-History"]
    layers = ["all_started", "scored_complete_only", "complete_except_first_B_3N"]
    m.set_xticks([80, 83, 86, 89, 92])
    m.set_yticks([2, 1, 0], labels=["D 示范", "V 摘要", "V 历史"])
    m.grid(False, axis="y")
    m.grid(True, axis="x")
    marks = [("o", PURPLE, "全部有测量"), ("^", GOLD, "完整窗"), ("s", TEAL, "再去首次 B 3 N")]
    for i, g in enumerate(ids):
        v = t[t.group == g].set_index("subset").loc[layers].band * 100
        m.plot(v, 2 - i + np.array([0.17, 0, -0.17]), color=GRID, zorder=1)
        for j, (marker, color, label) in enumerate(marks):
            m.scatter(
                v.iloc[j],
                2 - i + 0.17 - 0.17 * j,
                marker=marker,
                s=56,
                color=color,
                edgecolors="white",
                zorder=3,
                label=label if i == 0 else None,
            )
    m.legend(loc="lower left", handlelength=1, fontsize=9.2, borderaxespad=0.4)
    fig.text(0.66, 0.36, "D 示范对筛选条件很敏感", fontsize=12.7, color=INK, weight="bold")
    r = t[t.group == ids[0]].set_index("subset").loc[layers]
    for j, (_, a) in enumerate(r.iterrows()):
        fig.text(0.66, 0.296 - 0.061 * j, marks[j][2], color=marks[j][1], weight="bold", fontsize=10.8)
        fig.text(
            0.944,
            0.296 - 0.061 * j,
            f"{int(a.observed)} 窗   {a.band:.2%}",
            ha="right",
            color=INK,
            weight="bold",
            fontsize=11.5,
        )
    foot(
        fig,
        "下图为事后敏感性分析，原计分与失败分母不变。全部有测量包含 D20 的 0%，D14 未启动无带内比例。不能据此认定学习策略优于示范或两者等效。",
    )
    finish(fig, out, "d_exposure")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    theme()
    for f in (interruption, curves, exposure):
        f(a.root, a.out)


if __name__ == "__main__":
    main()
