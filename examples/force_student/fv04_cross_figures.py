"""Measured action diagnostics only. Each visit refers to an archived D-batch gripper trace."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_field_figures import setup
from fv04_figures import (
    BLUE,
    COLOR,
    GOLD,
    INK,
    PURPLE,
    SLATE,
    TEAL,
    finish,
    foot,
    sheet,
    theme,
)

M = "MLP-"
DELTA = M + "Delta"
HISTORY = M + "History"
SUMMARY = M + "Summary"
CURRENT = M + "Current"
TINT = {**COLOR, DELTA: "#9B4384"}
NAMES = {"crossed": "缺该组合", "other_bottle": "未用该瓶拟合", "familiar": "同瓶同力已用"}


def crossed(root, out):
    d = pd.read_csv(root / "cross-D-review/seeds.csv")
    d = d[(d.window_set == "first") & (d.checkpoint == "budget") & (d.phase == "ALL")]
    f = sheet(
        "27     六次实录示范   /   两档力各三次",
        "未用该瓶拟合时，上一拍力差仍有助于预测动作",
        "五个种子均比较第 700 次更新。A2、A3、B2 先在各格内按记录平均，再按格等权。两档目标均用于训练，B3 没有合格开发记录。",
        8.3,
    )
    ax = f.add_axes([0.176, 0.506, 0.77, 0.246])
    setup(ax, "开发动作误差（度 / 决策，横轴为对数）", (0.0039, 0.069), (-0.55, 5.65))
    ax.set_xscale("log")
    ticks = [0.004, 0.005, 0.006, 0.008, 0.01, 0.02, 0.04, 0.06]
    ax.set_xticks(ticks, labels=[str(x) for x in ticks])
    ax.minorticks_off()
    ax.grid(False, axis="y")
    ax.grid(axis="x")
    order = [DELTA, SUMMARY, "GRU-Early", "GRU-Late", HISTORY, CURRENT]
    ax.set_yticks(range(6), labels=order)
    for j, (cond, color, marker) in enumerate(
        [("familiar", SLATE, "s"), ("crossed", TEAL, "^"), ("other_bottle", GOLD, "o")]
    ):
        for i, method in enumerate(order):
            x = d[(d.exposure == cond) & (d.method == method)].mae_deg
            y = i + 0.235 * (1 - j)
            ax.plot([min(x), max(x)], [y, y], color=color, lw=1.4)
            ax.scatter(
                x.mean(),
                y,
                s=32,
                marker=marker,
                color=color,
                edgecolors="white",
                lw=0.45,
                zorder=4,
                label=NAMES[cond] if i == 0 else None,
            )
    ax.legend(loc="lower right")
    f.text(
        0.047,
        0.437,
        "短线为五种子的范围，点为均值。缺该组合指仅用此瓶教另一档力。首三次设置，按完整抓次拆分。",
        color=SLATE,
        fontsize=10.6,
    )
    a = pd.read_csv(root / "cross-spot/first_decisions.csv")
    a = a[(a.block == "AB") & (a.seed == 45) & (a.station == "D23")].set_index("method")
    b = f.add_axes([0.176, 0.144, 0.478, 0.177])
    setup(b, "缺 A3 组合  ·  D23 首次反馈动作（°）", (-1.75, 1.25), (-0.55, 3.55))
    methods = [DELTA, SUMMARY, HISTORY, CURRENT]
    b.set_yticks(range(4), labels=methods)
    b.set_xticks([-1.5, -1, -0.5, 0, 0.5, 1])
    b.axvline(0, color=SLATE, lw=1)
    measure = a.first_actual_deg.iloc[0]
    b.axvline(measure, ls="--", color=SLATE, lw=1.15)
    for j, m in enumerate(methods):
        v = a.loc[m].first_prediction_deg
        b.plot([0, v], [j, j], lw=16, color=TINT[m], solid_capstyle="butt")
        b.text(
            v + 0.07 if v < 0 else v - 0.065,
            j,
            f"{v:+.3f}",
            va="center",
            ha="left" if v < 0 else "right",
            c="white",
            weight="bold",
            fontsize=10,
        )
    f.text(0.694, 0.327, "D23 由固定 I-P 实际执行", c=INK, weight="bold", fontsize=12.4)
    f.text(0.694, 0.267, "目标 3 N，当前均力 1.347 N", c=SLATE, fontsize=11)
    f.text(0.694, 0.215, "较上拍上升 1.056 N", c=SLATE, fontsize=11)
    f.text(0.694, 0.152, f"虚线为实发 {measure:+.3f}°，向外修正", c=INK, weight="bold", fontsize=11.2)
    foot(
        f,
        "下图为事后选出的反向预测例。种子 45，AB 划分，闭合为正。所有条形均为同输入预测。误差不能用于计算替换反馈器后的实测力。",
    )
    finish(f, out, "d_crossed")


def updates(root, out):
    d = pd.read_csv(root / "same-steps-review/summary.csv")
    q = d[(d.weighting == "five_visits") & (d.metric == "mae_deg")]
    v = pd.read_csv(root / "same-steps-review/pairs.csv")
    v = v[(v.metric == "mae_deg") & (v.weighting == "five_visits")]
    f = sheet(
        "28     同样的五次开发记录  ·  不同的训练进度",
        "更新次数对齐后，单拍力差相对摘要的优势缩小",
        "上排为按五抓等权的动作 MAE，只比较同瓶同力的熟悉组合。三种方法同初始化、同顺序、相同学习率。纵轴越低越好。",
        8.35,
    )
    for i, (tag, name) in enumerate([("first", "每档最早三次，共六次"), ("full", "全部十四次示范")]):
        ax = f.add_axes([0.091 + 0.461 * i, 0.516, 0.39, 0.222])
        setup(ax, name, (-0.12, 1.12), (0.0037, 0.00865))
        subset = q[q.schedule == tag].set_index("anchor")
        ax.set_xticks([0, 1], labels=["700 步", "1,700 步"])
        ax.set_yticks([0.004, 0.005, 0.006, 0.007, 0.008])
        if not i:
            ax.set_ylabel("动作 MAE（度 / 拍）")
        for method in [HISTORY, SUMMARY, DELTA]:
            values = subset.loc[["step700", "step1700"], method].to_numpy()
            ax.plot([0, 1], values, marker="o", lw=2, ms=7, mec="white", c=TINT[method])
            ax.annotate(
                method.replace("MLP-", ""),
                (0.04, 0.96 * values[0] + 0.04 * values[1]),
                xytext=(4, 4),
                textcoords="offset points",
                color=TINT[method],
                weight="bold",
                fontsize=10.2,
            )
        vals = [subset.loc[a, "delta_less_summary"] for a in ("step700", "step1700")]
        f.text(
            0.092 + 0.461 * i,
            0.436,
            f"Delta 相对 Summary 少     {abs(vals[0]):.6f}°  →  {abs(vals[1]):.6f}°",
            color=INK,
            weight="bold",
            fontsize=11,
        )
    ax = f.add_axes([0.174, 0.147, 0.466, 0.184])
    setup(ax, "六次示范   /   Delta 减 Summary（度 / 拍）", (-0.00255, 0.00042), (-0.5, 2.55))
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks([0, 1, 2], labels=["1,700 步", "约 20.8 万样本", "700 步"])
    xt = [-0.002, -0.0015, -0.001, -0.0005, 0]
    ax.set_xticks(xt, labels=["-0.0020", "-0.0015", "-0.0010", "-0.0005", "0"])
    for j, key in enumerate(["step1700", "samples208k", "step700"]):
        values = (
            v[(v.schedule == "first") & (v.anchor == key)].sort_values("seed").delta_less_summary.to_numpy()
        )
        ax.scatter(values, j + np.linspace(-0.08, 0.08, 5), s=45, c=PURPLE, edgecolors="white")
        ax.plot([values.mean()] * 2, [j - 0.23, j + 0.23], color=INK, lw=2)
    f.text(0.691, 0.321, "每行五点对应种子 42–46", color=SLATE, fontsize=11)
    f.text(0.691, 0.258, "竖短线为配对差均值", color=SLATE, fontsize=11)
    f.text(0.691, 0.188, "负值表示 Delta 的误差更小", color=INK, fontsize=11, weight="bold")
    foot(
        f,
        "六次示范从 700 步分支续训，全量组重放原训练。线段仅连接两个记录点。重复使用同一批示范，不增算实物次数。",
    )
    finish(f, out, "d_steps")


def contrast(root, out):
    folder = root / "d-extra-review"
    a = pd.read_csv(folder / "per_seed.csv")
    b = pd.read_csv(folder / "corrections.csv")
    a = a[(a.predictor == "best") & (a.phase == "ALL")]
    b = b[(b.predictor == "best") & (b.sampling == "actual")]
    metrics = [SUMMARY, DELTA, HISTORY, "MLP-NoDiff", "MLP-HistoryNoDiff"]
    labels = ["摘要", "单拍力差", "有序历史", "摘要去力差", "历史去力差"]
    f = sheet(
        "29     全量 D 批   /   相同训练日程与选模规则",
        "去掉上一拍力差，较长历史只能补偿一部分误差",
        "上排为合格开发抓等权的最佳点。下排为两个失败窗口中实发修正最大的决策，均未用于拟合或选模。圆点为每个种子，深色短线为均值。",
        8.6,
    )
    for j, (s, title, record) in enumerate([("actual", "自然采样", "D03"), ("balanced", "阶段均衡", "D20")]):
        top = f.add_axes([0.162 + 0.45 * j, 0.525, 0.336, 0.218])
        bot = f.add_axes([0.162 + 0.45 * j, 0.158, 0.336, 0.218])
        ref = float(b[b.station == record].reference.iat[0])
        setup(top, title + "   /   动作 MAE（度 / 拍）", (0.0035, 0.0104), (-0.42, 4.52))
        setup(bot, record + f"   /   自然采样，实发 +{ref:.3f}°", (4.3, 6.72), (-0.42, 4.52))
        bot.axvline(ref, color=SLATE, ls="--", lw=1.3)
        for ax in (top, bot):
            ax.set_yticks(np.arange(5), labels=labels)
            ax.tick_params(labelsize=10.5)
        top.set_xticks([0.004, 0.006, 0.008, 0.010])
        bot.set_xlabel("预测修正量（°）", loc="right", labelpad=3)
        for i, (method, c) in enumerate(zip(metrics, [TEAL, TINT[DELTA], BLUE, GOLD, PURPLE], strict=True)):
            raw = a[(a.sampling == s) & (a.method == method)].sort_values("train_seed")
            act = b[(b.station == record) & (b.method == method)].sort_values("train_seed")
            for ax, series in ((top, raw.mae), (bot, act.predicted)):
                ax.scatter(series, i + np.linspace(-0.13, 0.13, 5), s=45, edgecolors="white", c=c, lw=0.7)
                ax.plot([series.mean()] * 2, [i - 0.27, i + 0.27], lw=1.8, color=INK)
    foot(
        f,
        "虚线为固定 2/25 I-P 实发增量。仅当前输入的误差超出上图横轴，两个大修正时平均只预测约 +1.19°。替换反馈器后的运行结果未知。",
    )
    finish(f, out, "d_difference")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    theme()
    for func in (crossed, updates, contrast):
        func(a.root, a.out)


if __name__ == "__main__":
    main()
