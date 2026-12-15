"""Plot the physical drop events, submitted references and measured training support from the registered files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_field_figures import field_path, grip, setup
from fv04_figures import (
    BAND,
    BLUE,
    COLOR,
    CORAL,
    GOLD,
    GRID,
    INK,
    PURPLE,
    SLATE,
    TEAL,
    finish,
    foot,
    sheet,
    theme,
)


def position(root, out):
    v = pd.read_csv(root / "reconcile-v2/pair2/fixed_position_attempts.csv")
    v = v[v.slot.eq("B")].sort_values("ordinal")
    d = pd.read_csv(root / "training-ledger/training.csv")
    d = d[d.instance.eq("B")]
    fig = sheet(
        "21     两次换入 B 瓶后的实测",
        "首次加载到 3 N 时突降，下一抓的首触角也变了",
        "V 批与 D 批是同一装水扁瓶的两次摆位。上排对齐各自掉力区间的低点，下排按每次摆位内的实际先后顺序排列。",
        8.15,
    )
    for i, (table, id_, name, c) in enumerate(
        [(v, "V13", "自适应 I-P", BLUE), (d, "D03", "固定示范 2/25", TEAL)]
    ):
        r = table[table.station.eq(id_)].iloc[0]
        path = field_path(root, r) if i == 0 else root / "teacher25b/train-B/D03"
        top = fig.add_axes([0.092 + 0.464 * i, 0.513, 0.39, 0.236])
        setup(top, f"{id_}   {name}　·　均力下降 {r.impulse_drop20_N:.2f} N", (-50, 330), (0, 3.75))
        top.set_xticks([0, 75, 150, 225, 300])
        top.axhspan(2.75, 3.25, color=BAND)
        f = grip(path)
        time = f.t * 1000 - r.dip_end_ms
        top.plot(time, f.left, color=GOLD, lw=1.2, label="左指")
        top.plot(time, f.right, color=BLUE, lw=1.2, label="右指")
        top.axvspan(r.dip_begin_ms - r.dip_end_ms, 0, color=CORAL, alpha=0.12)
        top.plot([0], [r.dip_to_N], marker="o", ms=5, color=CORAL)
        top.annotate(
            f"{r.dip_to_N:.2f} N",
            xy=(0, r.dip_to_N),
            xytext=(93, 0.37),
            color=CORAL,
            arrowprops={"arrowstyle": "->", "color": CORAL},
        )
        top.legend(loc="lower right", ncol=2)
        top.set_xlabel("距掉力低点的时间（ms）", loc="right")
        if i == 0:
            top.set_ylabel("单指力（N）")
        bot = fig.add_axes([0.092 + 0.464 * i, 0.154, 0.39, 0.213])
        order = np.arange(len(table)) + 1
        pivot = int(np.flatnonzero(table.station == id_)[0])
        touch = table.touch_interpolated_deg.to_numpy()
        shift = touch[pivot + 1] - touch[pivot]
        setup(
            bot,
            f"首触角   {id_} → {table.station.iloc[pivot + 1]}     +{shift:.2f}°",
            (0.3, len(order) + 0.7),
            (-246.6, -238.4),
        )
        bot.plot(order, touch, color=c, lw=1.35, alpha=0.83)
        for n, marker in ((2, "o"), (3, "^")):
            use = table.target_N.eq(n)
            bot.scatter(
                order[use],
                touch[use],
                marker=marker,
                color=c,
                edgecolors="white",
                s=58,
                zorder=3,
                label=f"{n} N",
            )
        bot.axvspan(pivot + 0.8, pivot + 2.2, color=CORAL, alpha=0.09)
        bot.set_xlabel("本摆位第几次加载", loc="right")
        ticks = order if i else np.array([1, 5, 8, 12, 16, 20, 24])
        bot.set_xticks(ticks)
        if i == 0:
            bot.set_ylabel("首触插值实角（°）")
        bot.legend(loc="lower right", ncol=2)
    foot(
        fig,
        "夹角是接触几何的代理。V14 后人工复位，早于复位的 V14 也已出现偏移。两次均未报告明显异常，不能由此判断瓶壁或滑移机制。",
    )
    finish(fig, out, "b_first_load")


def channels(root, out):
    f = pd.read_csv(root / "teacher-mlp-results/motions.csv")
    folder = root / "blind-query"
    items = ["MLP-Current", "MLP-NoDiff", "MLP-HistoryNoDiff", "MLP-Delta", "MLP-Summary", "MLP-History"]
    labels = ["仅当前", "摘要去力差", "历史去力差", "当前加力差", "摘要", "有序历史"]
    cols = [SLATE, "#9D7852", PURPLE, TEAL, GOLD, BLUE]
    fig = sheet(
        "22     五种子实录输入消融",
        "两次大幅掉力后，只补上一拍力差也能预测较大的修正",
        "同一批 14 次合格示范，6 种输入、配对初始化与顺序、各训练 100 轮。圆点是逐种子预测，短线是均值，竖虚线是本列的对照动作。",
        8.45,
    )
    for j, station in enumerate(["D03", "V13"]):
        ax = fig.add_axes([0.135 + j * 0.443, 0.465, 0.367, 0.278])
        a = f[f.station.eq(station)]
        ref = a.reference_deg.iloc[0]
        title = "D03　真实提交" if j == 0 else "V13　同输入的 2/25 公式值"
        setup(ax, f"{title}   {ref:.2f}°", (0.6, 7.15), (-0.6, 5.7))
        ax.set_yticks(range(6), labels=labels if not j else [""] * 6)
        ax.invert_yaxis()
        ax.axvline(ref, ls="--", color=CORAL, lw=1.4)
        for i, item in enumerate(items):
            z = a.loc[a.model == item, "pulse_query_deg"].to_numpy()
            ax.plot([min(z), max(z)], [i, i], color=cols[i], lw=1.4, alpha=0.65)
            ax.scatter(
                z,
                np.linspace(i - 0.125, i + 0.125, 5),
                color=cols[i],
                s=26,
                zorder=4,
                edgecolors="white",
                lw=0.3,
            )
            ax.plot([z.mean(), z.mean()], [i - 0.28, i + 0.28], color=cols[i], lw=2.2, zorder=4)
            ax.text(
                min(z) - 0.22 if i else max(z) + 0.28,
                i,
                f"{z.mean():.2f}°",
                color=cols[i],
                va="center",
                ha="right" if i else "left",
                fontsize=10.5,
                weight="bold",
            )
        ax.set_xlabel("预测的闭向角增量（°/拍）", loc="right")
    for j, station in enumerate(["D03", "V13"]):
        d = pd.read_csv(folder / (station + ".csv"))
        k = d.demo.idxmax()
        ax = fig.add_axes([0.135 + j * 0.443, 0.144, 0.367, 0.17])
        title = "D03 实际动作　固定 2/25" if not j else "V13 实际动作　自适应 0.5/12"
        setup(ax, title, (-124, 124), (-2.25, 7.25))
        ax.set_yticks([-2, 0, 2, 4, 6])
        ax.axhline(0, color=GRID)
        time_delta = d.time_ms - d.loc[k, "time_ms"]
        ax.axvline(0, color=CORAL, lw=1, ls="--")
        ax.plot(time_delta, d.delta_deg, "o-", color=INK, lw=1.45, ms=4)
        ax.set_xlabel("距对照决策的时间（ms）", loc="right")
        ax.annotate(
            f"{d.loc[k, 'delta_deg']:.2f}°",
            (0, d.loc[k, "delta_deg"]),
            (37, 5.3),
            color=INK,
            weight="bold",
            arrowprops={"arrowstyle": "->", "color": INK},
        )
        if not j:
            ax.set_ylabel("成功提交（°/拍）")
    foot(
        fig,
        "D03 未通过力窗，整抓排除训练。V13 未由 2/25 控制，公式仅作同状态查询。两列都是已观察事件，不代表替换网络后的实际受力。",
    )
    finish(fig, out, "real_ablation")


def training(root, out):
    blind = json.loads((root / "teacher-blind/blind.json").read_bytes())
    fig = sheet(
        "23     新实录　·　不读取开发摆位的固定预算",
        "合格示范主要覆盖建力和保持，未覆盖这两次大幅掉力",
        "A、B 训练摆位各 7 次，合计 2,080 拍。首个种子 42 的训练曲线仅反映拟合程度。下排比较相邻决策使用的双指均力差。",
        8.05,
    )
    ax = fig.add_axes([0.098, 0.499, 0.493, 0.264])
    ax.set_title(
        "相同实物动作标签上的拟合　·　100 轮，1,700 次更新", loc="left", pad=12, weight="bold", fontsize=12.4
    )
    ax.set_yscale("log")
    for r in blind["models"]:
        d = pd.DataFrame(r["curve"])
        ax.plot(d.epoch, d.train_mae_deg, label=r["method"], color=COLOR[r["method"]], lw=1.6)
    ticks = [0.004, 0.008, 0.016, 0.032, 0.064, 0.128]
    ax.set_yticks(ticks, labels=[str(x) for x in ticks])
    ax.minorticks_off()
    ax.set_xlim(3, 102)
    ax.grid(axis="y")
    ax.set_xlabel("训练轮次", loc="right")
    ax.set_ylabel("训练动作 MAE（°/拍）")
    for i, r in enumerate(blind["models"]):
        last = r["curve"][-1]
        y = 0.732 - 0.049 * i
        fig.text(0.65, y, r["method"], color=COLOR[r["method"]], weight="bold", fontsize=11.4)
        fig.text(0.925, y, f"{last['train_mae_deg']:.5f}°", color=INK, ha="right", fontsize=11.4)
    fig.text(0.65, 0.47, "建力 474 拍　|　保持 1,606 拍　|　恢复 0 拍", fontsize=10.6, color=SLATE)
    ax2 = fig.add_axes([0.098, 0.149, 0.82, 0.18])
    rows = pd.read_csv(root / "blind-query/support.csv").set_index("feature").loc["change_N"]
    setup(ax2, "双指均力变化的训练范围和两次失败的决策输入", (-3.0, 1.6), (-0.1, 2.45))
    ax2.set_yticks([])
    ax2.grid(False)
    ax2.axvline(0, ls="--", lw=1, color=SLATE)
    ax2.axvspan(rows.lo, rows.hi, color=BAND)
    ax2.text(
        (rows.lo + rows.hi) / 2,
        1.07,
        f"合格示范\n{rows.lo:+.3f} 至 {rows.hi:+.3f} N",
        ha="center",
        color=TEAL,
        weight="bold",
        va="center",
    )
    for y, k, c in ((1.7, "D03", BLUE), (0.54, "V13", GOLD)):
        ax2.scatter([rows[k]], [y], color=c, s=65)
        ax2.text(rows[k] + 0.13, y, f"{k}    {rows[k]:+.3f} N", va="center", weight="bold", color=c)
    ax2.set_xlabel("当前均力减前一决策均力（N）", loc="right")
    foot(
        fig,
        "现场未主动施加扰动。连续 400 ms 达标前的暂态下穿计入建力，达标后出带才计入恢复。训练误差不能代替掉力后的闭环实测。",
    )
    finish(fig, out, "teacher_coverage")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    theme()
    for fn in (position, channels, training):
        fn(args.root, args.out)
