"""Draw the FV04 numeric figures from registered tables and measured samples. No inference or devices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "research/tasks/FV-04-TRAIN-EVAL"
INK = "#132C41"
SLATE = "#425D71"
GRID = "#DEE6EA"
PAPER = "#FFFFFF"
BAND = "#DBEEE9"
ACCENT = "#007B70"
CORAL = "#C34638"
BLUE = "#2657A6"
GOLD = "#BC6B12"
PURPLE = "#7650A6"
TEAL = "#00796C"
MODELS = ["MLP-Current", "MLP-Summary", "MLP-History", "GRU-Late", "GRU-Early"]
CLASSIC = ["fixed", "adaptive"]
ORDER = CLASSIC + MODELS
COLOR = dict(zip(ORDER, ["#405772", "#2084A6", CORAL, TEAL, BLUE, PURPLE, GOLD], strict=True))
DISPLAY = {"fixed": "固定 I-P", "adaptive": "自适应 I-P"}
MAE = "mae_planned_penalized_N"


def read(p):
    return json.loads(p.read_bytes())


def theme():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 11,
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "axes.labelcolor": SLATE,
            "text.color": INK,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.edgecolor": GRID,
            "grid.color": GRID,
            "axes.axisbelow": True,
            "grid.linewidth": 0.7,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 5,
            "legend.frameon": False,
            "legend.fontsize": 10.5,
            "savefig.dpi": 160,
        }
    )


def sheet(n, title, subtitle, h=8.2):
    fig = plt.figure(figsize=(13.6, h))
    fig.text(
        0.048, 1 - 0.35 / h, f"FORCE-VLA    /    04      +      {n}", color=TEAL, fontsize=11, weight="bold"
    )
    fig.text(0.953, 1 - 0.35 / h, "2026.12.15     ·     单目标力反馈", ha="right", fontsize=10, color=SLATE)
    fig.text(0.047, 1 - 0.86 / h, title, fontsize=21.5, weight="bold")
    fig.text(0.048, 1 - 1.22 / h, subtitle, color=SLATE, fontsize=11.4)
    return fig


def foot(fig, copy):
    y = 0.53 / fig.get_figheight()
    fig.add_artist(Line2D([0.048, 0.953], [y, y], transform=fig.transFigure, color=GRID, lw=1))
    fig.text(0.048, 0.225 / fig.get_figheight(), copy, fontsize=10.2, color=SLATE)


def finish(fig, out, key):
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out / (key + ".png"), facecolor=PAPER, metadata={"Software": "Force-VLA FV04"})
    plt.close(fig)


def learning(tables, out):
    data = pd.read_csv(tables / "learning.csv")
    fig = sheet(
        "01     训练",
        "模仿误差还在下降时，闭环表现已经分化",
        "左列为训练动作误差，右列为独立开发指标。仿真每条细线对应一个训练种子，实录只使用原 8/2 拆分。",
        8.8,
    )
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.095, right=0.946, top=0.73, bottom=0.145, wspace=0.22, hspace=0.53)
    for row, group in enumerate(("main/sim", "main/pilot")):
        d = data[(data.group == group) & (data.train_seed <= 44)]
        for col, metric in enumerate(("train_mae_deg", "dev_mae_N" if row == 0 else "dev_grasp_mae_deg")):
            ax = axes[row, col]
            label = "仿真示范" if row == 0 else "旧十抓实录"
            caption = (
                "训练动作 MAE（°/拍）"
                if col == 0
                else ("开发闭环 MAE（N）" if row == 0 else "开发录像等权动作 MAE（°/拍）")
            )
            ax.set_title(label + "   /   " + caption, loc="left", fontsize=12, weight="bold", pad=9)
            if col == 0:
                ax.set_yscale("log")
                ticks = [0.005, 0.01, 0.02, 0.04] if row == 0 else [0.01, 0.02, 0.04, 0.08, 0.16]
                ax.set_yticks(ticks, labels=[str(x) for x in ticks])
                ax.minorticks_off()
            ax.grid(axis="y")
            for method in MODELS:
                part = d[d.method == method]
                if row == 0:
                    for _, cut in part.groupby("train_seed"):
                        ax.plot(cut.epoch, cut[metric], color=COLOR[method], alpha=0.32, lw=0.9)
                    small = part.groupby("epoch")[metric].agg(["size", "mean"])
                    small = small[small["size"] == 3]
                    ax.plot(small.index, small["mean"], color=COLOR[method], lw=1.9)
                else:
                    ax.plot(part.epoch, part[metric], color=COLOR[method], lw=1.95)
                    if col == 1:
                        best = part.loc[part[metric].idxmin()]
                        ax.scatter(
                            best.epoch, best[metric], s=47, zorder=3, color=COLOR[method], edgecolor="white"
                        )
            ax.axvline(100, color=SLATE, ls="--", alpha=0.5, lw=0.9)
            ax.set_xlim(0, 180)
            ax.set_xticks([0, 25, 50, 75, 100, 125, 150, 175])
            if row == 1:
                ax.set_xlabel("完整训练轮数", labelpad=6)
    fig.legend(
        [Line2D([0], [0], color=COLOR[m], lw=2.7) for m in MODELS],
        MODELS,
        loc="upper center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.837),
        columnspacing=2.6,
    )
    foot(
        fig,
        "仿真粗线为三种子均值，画到三者均有验证的最后一轮。训练误差轴用对数刻度。竖线标出第 100 轮，实录圆点标出开发最优。",
    )
    finish(fig, out, "learning")


def trace_path(root, method, group="main/sim"):
    if method in CLASSIC:
        return root / (method + ".npz")
    return root / group / "legacy/best" / f"{method}_s42.npz"


def matched(root, out):
    case = 196
    fig = sheet(
        "02     同场景轨迹",
        "相同接触、目标和扰动下，七个控制器都能恢复",
        "公开开发场景 196   ·   test_firm2   ·   目标 5 N   ·   扰动方向 +1   ·   环境种子 1207   ·   训练种子 42",
        9.9,
    )
    axes = fig.subplots(7, 1, sharex=True)
    fig.subplots_adjust(left=0.225, right=0.797, top=0.79, bottom=0.115, hspace=0.13)
    fig.text(0.048, 0.821, "控制器", color=SLATE, weight="bold")
    fig.text(0.214, 0.821, "双指均力（N）", color=SLATE, weight="bold")
    fig.text(0.52, 0.821, "2.0–2.8 s 位移扰动", color=GOLD, ha="center")
    fig.text(0.848, 0.821, "MAE / N", color=SLATE, weight="bold", ha="center")
    fig.text(0.925, 0.821, "恢复 / s", color=SLATE, weight="bold", ha="center")
    for ax, m in zip(axes, ORDER, strict=True):
        path = trace_path(root, m)
        rows = pd.read_csv(root / "classical.csv" if m in CLASSIC else path.with_suffix(".csv"))
        row = rows[(rows["case"] == case) & (rows.method == m)].iloc[0]
        with np.load(path) as a:
            f = a["measured"][: int(row.valid_ticks), case]
        if row.target_N != 5 or row.pulse != 1 or row.seed != 1207 or not row.recovered:
            raise ValueError("Incorrect example")
        ax.set_ylim(-0.3, 9.2)
        ax.set_yticks([0, 5])
        ax.set_xlim(0, 5)
        ax.axvspan(2.0, 2.8, color="#FDF0D7", zorder=0)
        ax.axhspan(4.65, 5.35, color=BAND, zorder=0)
        ax.axhline(5.0, ls="--", color=SLATE, lw=0.9)
        ax.plot(np.arange(1, len(f) + 1) / 50, f, lw=1.7, color=COLOR[m])
        ax.grid(axis="x", lw=0.55)
        y = np.mean([ax.get_position().y0, ax.get_position().y1])
        fig.text(0.048, y, DISPLAY.get(m, m), color=COLOR[m], weight="bold", va="center", fontsize=12)
        fig.text(0.848, y, f"{row[MAE]:.4f}", ha="center", va="center", fontsize=11.3)
        fig.text(0.925, y, f"{row.return_confirm_after_end_s:.2f}", ha="center", va="center", fontsize=11.3)
    axes[-1].set_xlabel("时间（s）")
    foot(
        fig,
        "曲线为每个决策末可见的带噪双指均力，虚线为目标，绿色带为 ±0.35 N。恢复从撤扰到连续达标确认。此例不代表总体排名。",
    )
    finish(fig, out, "matched")


def correction(root, out):
    case = 99
    m = "MLP-Current"
    fig = sheet(
        "03     失败复验",
        "训练加入慢伺服响应后，同一条轨迹避开了单指保护",
        "公开开发场景 99   ·   test_soft1   ·   目标 6 N   ·   MLP-Current   ·   种子 42   ·   一半示范减慢伺服，标签总数不变",
        8.65,
    )
    axes = fig.subplots(2, 2, sharex="row", gridspec_kw={"height_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.082, right=0.951, top=0.772, bottom=0.147, wspace=0.155, hspace=0.39)
    for j, (group, c, title) in enumerate(
        (("main/sim", CORAL, "原训练"), ("shared/recovery", ACCENT, "补充慢伺服示范"))
    ):
        path = trace_path(root, m, group)
        row = pd.read_csv(path.with_suffix(".csv")).iloc[case]
        with np.load(path) as a:
            raw = a["raw"][case]
            n = int(row.accepted_steps)
            lead = (a["previous"] - a["angle_pre"])[:n, case]
            action = a["delta"][:n, case]
        hit = np.flatnonzero(raw.max(1) > 12)
        raw = raw[: hit[0] + 1] if len(hit) else raw
        a = axes[0, j]
        b = axes[1, j]
        for axis in (a, b):
            axis.grid(axis="y")
            axis.set_xlim(0, 1.5)
            axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
        t = np.arange(1, len(raw) + 1) / 400
        a.set_title(
            title + "    /    5 s 计划 MAE  " + f"{row[MAE]:.4f} N",
            loc="left",
            fontsize=12,
            weight="bold",
            pad=11,
        )
        a.set_ylim(-0.2, 13.6)
        a.set_yticks([0, 3, 6, 9, 12])
        a.axhline(12, color=CORAL, lw=1.15, ls="--")
        a.axhline(6, color=SLATE, lw=0.9, ls="--")
        a.plot(t, raw.mean(1), color=INK, lw=1.35, label="双指均力")
        a.plot(t, raw.max(1), color=c, lw=1.35, label="每点较高单指力")
        a.text(
            0.99,
            0.96,
            "单指上限 12 N",
            transform=a.transAxes,
            va="top",
            ha="right",
            color=CORAL,
            fontsize=9.8,
        )
        if len(hit):
            a.scatter(t[-1], raw[-1].max(), s=55, color=CORAL, zorder=5, edgecolor="white")
            a.text(0.765, 9.5, "0.6775 s 停止\n单指 12.0705 N", color=CORAL, weight="bold", va="top")
            for ax in (a, b):
                ax.axvspan(t[-1], 1.5, color="#F2F3F4", zorder=-1)
            b.text(1.065, 3.2, "停后无计分样本", color=SLATE, ha="center")
        else:
            a.legend(loc="lower right", fontsize=9)
        tick = np.arange(n) * 0.02
        b.set_ylim(-7.0, 25)
        b.set_yticks([-5, 0, 8.34, 15, 22], labels=["−5", "0", "8.34", "15", "22"])
        b.axhline(8.34205, color=GOLD, ls="--", lw=1.0)
        b.axhline(0, color=SLATE, lw=0.65)
        b.plot(tick, lead, color=c, lw=2.0)
        b.step(tick, action, color=INK, lw=1.0, where="post")
        b.set_title("参考领先实角与每拍实际增量", loc="left", fontsize=11.5, weight="bold")
        b.set_xlabel("时间（s）")
    axes[0, 0].set_ylabel("原生力（N）")
    axes[1, 0].set_ylabel("角度（°）")
    foot(
        fig,
        "展示前 1.5 秒。下排彩线为动作前参考领先量，深线为实发增量，虚线为原训练领先量最大值。左图缺失的 217 个决策末各罚 12 N。",
    )
    finish(fig, out, "correction")


def uncertainty(tables, out):
    frame = pd.read_csv(tables / "paired_differences.csv")
    part = frame[(frame.group == "main/sim") & (frame.suite == "sealed")]
    names = [("MLP-History", "MLP-Summary"), ("GRU-Late", "GRU-Early"), ("MLP-Summary", "adaptive")]
    labels = ["History − Summary", "Late − Early", "Summary − 自适应 I-P"]
    fig = sheet(
        "04     封存条件",
        "有序历史与目标分离的差值随训练种子变号",
        "16 个新接触 × 60 个条件。横轴为前者减后者的 5 秒计划窗 MAE，负值表示前者误差较小。1 mN = 0.001 N。",
        7.2,
    )
    a, b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(left=0.212, right=0.945, top=0.687, bottom=0.23, wspace=0.14)
    for i, (m, n) in enumerate(names):
        d = part[(part["first"] == m) & (part["second"] == n)].set_index("bank")
        y = 2 - i
        for bank, c, off, sym in [("42-44", TEAL, 0.118, "o"), ("42-46", BLUE, -0.118, "D")]:
            x = d.loc[bank]
            center = x[MAE] * 1000.0
            a.plot([x.ci_low_N * 1000, x.ci_high_N * 1000], [y + off, y + off], lw=2.2, color=c)
            a.scatter(center, y + off, color=c, s=54, marker=sym, zorder=4, edgecolor="white", linewidth=0.6)
        a.text(
            -0.048,
            y,
            labels[i],
            ha="right",
            va="center",
            transform=a.get_yaxis_transform(),
            fontsize=11.2,
            weight="bold",
        )
        for j in range(5):
            c = TEAL if j < 3 else GOLD
            value = d.loc["42-46", f"s{j + 42}"] * 1000.0
            b.scatter(value, y + 0.28 - 0.14 * j, s=37, color=c, zorder=4)
            b.text(value + 0.16, y + 0.28 - 0.14 * j, str(j + 42), va="center", fontsize=8.5, color=c)
    for ax in (a, b):
        ax.set_ylim(-0.47, 2.47)
        ax.axvline(0, lw=1.1, color=INK)
        ax.set_xlim(-2.1, 5.25)
        ax.set_xticks([-2, -1, 0, 1, 2, 3, 4, 5])
        ax.set_yticks([])
        ax.grid(axis="x")
        ax.set_xlabel("成对误差差值（mN）", labelpad=10)
        for v in (0.5, 1.5):
            ax.axhline(v, lw=0.7, c=GRID)
    a.set_title("按接触条件重抽的 95% 区间", loc="left", fontsize=12, weight="bold", pad=14)
    b.set_title("各训练种子在全部 960 条上的差值", loc="left", fontsize=12, weight="bold", pad=14)
    a.legend(
        [Line2D([], [], color=TEAL, marker="o"), Line2D([], [], color=BLUE, marker="D")],
        ["主比较 42–44", "合并 42–46"],
        loc="upper left",
        bbox_to_anchor=(-0.015, -0.24),
        ncol=2,
    )
    b.legend(
        [Line2D([], [], color=TEAL, marker="o", ls=""), Line2D([], [], color=GOLD, marker="o", ls="")],
        ["主种子", "追加种子"],
        loc="upper left",
        bbox_to_anchor=(-0.015, -0.24),
        ncol=2,
    )
    foot(
        fig,
        "区间仅描述给定种子下的跨接触波动，不含重新训练或实物差异。预设实用差值为 5 mN，区间跨零不能证明等效。",
    )
    finish(fig, out, "uncertainty")


def native_table(trace):
    values = [json.loads(x) for x in (trace / "raw_force.jsonl").read_bytes().splitlines()]
    return pd.DataFrame(
        [
            (
                a["sequence"],
                a["timestamp_ns"],
                a["arrival_timestamp_ns"],
                a["values"]["left.normal_force"],
                a["values"]["right.normal_force"],
            )
            for a in values
            if a["is_valid"]
        ],
        columns=["seq", "source", "arrival", "left", "right"],
    )


def physical(root, out):
    directory = root / "field/20261215-bottle-body-01/physical-01/trace"
    r = read(TASK / "field/field_receipt.json")
    data = native_table(directory)
    seq = r["first_contact"]
    hit = r["first_low_reconstructed"]
    origin = int(data[data.seq == seq].source.iloc[0])
    data["ms"] = (data.source - origin) * 1e-6
    data["force"] = data[["left", "right"]].mean(axis=1)
    low = data[data.seq == hit].iloc[0]
    info = r["timeline_ms_from_contact_source"]
    fig = sheet(
        "05     真机首抓",
        "首触后 12.4 毫秒到达的低值触发保护，学生还没有接管",
        "B601-DM 与 X518   ·   瓶身独立承托   ·   静臂   ·   5 N   ·   冻结实录 MLP-Summary   ·   35 次位置接近与 1 次参考重置",
        8.0,
    )
    a = fig.add_axes([0.106, 0.40, 0.84, 0.362])
    region = data[data.ms.between(-13.0, 20.0)]
    for col, c, label in [("left", BLUE, "左指"), ("right", GOLD, "右指"), ("force", INK, "双指均值")]:
        a.plot(region.ms, region[col], lw=2.3 if col == "force" else 1.25, marker="o", ms=4, c=c, label=label)
    a.axhline(0.10, c=CORAL, ls="--", lw=1.0)
    a.axvline(0, c=SLATE, lw=0.9, ls=":")
    a.axvspan(info["fault"], 20.0, color="#EDF1F4")
    a.set_xlim(-13, 20)
    a.set_ylim(0.070, 0.119)
    a.set_yticks([0.07, 0.08, 0.09, 0.10, 0.11])
    a.set_xticks([-10, -5, 0, 5, 10, 15, 20])
    a.grid(axis="y")
    a.set_ylabel("原生法向力（N）")
    a.text(-12.6, 0.1016, "接触判据 0.10 N", fontsize=10.5, color=CORAL)
    a.text(0.25, 0.1152, "331   首触", color=SLATE)
    a.text(17.65, 0.0735, "故障行后", ha="center", fontsize=9.4, color=SLATE)
    a.legend(loc="upper left", ncol=3, borderpad=0.15, columnspacing=1.0, handlelength=1.6)
    a.scatter(low.ms, low.force, color=CORAL, s=85, zorder=6, edgecolor="white")
    a.annotate(
        "336   均力 0.099047 N",
        xy=(low.ms, low.force),
        xytext=(7.2, 0.081),
        color=CORAL,
        fontsize=11,
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": CORAL, "lw": 1.0},
    )
    a.text(19.45, 0.115, "337   回到 0.101989 N", fontsize=10.0, color=SLATE, ha="right")
    a.set_xlabel("相对首次过阈样本来源的时间（ms）")
    steps = [
        (0.0, "首次过阈", "均力 0.10640 N"),
        (info["reset_write_complete"], "重置写完", "仍领先实角 0.6657°"),
        (info["low_available"], "第 336 对到达", "首次低于判据"),
        (info["fault"], "记录故障", "学生合格提交 0"),
        (info["disabled_feedback"], "读回失能", "独立复核七轴失能"),
    ]
    for k, (t, action, detail) in enumerate(steps):
        x = 0.048 + k * 0.185
        c = CORAL if k in (2, 3) else TEAL
        fig.text(x, 0.239, f"{t:.2f} ms", color=c, fontsize=12, weight="bold")
        fig.text(x, 0.192, action, fontsize=11.5, weight="bold")
        fig.text(x, 0.15, detail, color=SLATE, fontsize=10.1)
    foot(
        fig,
        "触发序号由原记录与运行代码重建。现场未见滑移或明显脱离，承托未变，无人干预。毫秒级接触连续性未知，跟踪误差不可计算。",
    )
    finish(fig, out, "field")


def takeover(root, out):
    folder = root / "owner_v3/MLP-Summary"
    nominal = folder / "normal"
    obj = read(nominal / "result.json")
    score = obj["score"]
    raw = pd.read_csv(nominal / "raw.csv")
    failed = read(folder / "unknown/result.json")["score"]
    zero = score["primary"]["start_ns"]
    end = score["primary"]["end_ns"]

    def dt(stamp):
        return (stamp - zero) * 1e-9

    fig = sheet(
        "06     无电机接管",
        "相同权重能进入 Owner，未知写入不能记为提交",
        "实录 MLP-Summary   ·   模拟设备时钟   ·   外供目标 5 N   ·   2 秒主窗   ·   下方两条记录来自独立测试",
        8.0,
    )
    ax = fig.add_axes([0.09, 0.434, 0.85, 0.304])
    use = raw[raw.arrival_ns <= end]
    ax.plot(dt(use.source_ns), use[["left_N", "right_N"]].mean(1), lw=2, c=TEAL, label="假设备双指均力")
    tol = score["window"]["band_n"]
    ax.axhspan(5 - tol, 5 + tol, color=BAND)
    ax.axhline(5, ls="--", lw=1, c=SLATE)
    ax.set_ylim(0, 5.97)
    ax.set_xlim(-0.05, 2)
    ax.grid(axis="y")
    ax.set_xlabel("主窗时间（s）")
    ax.set_ylabel("均力（N）")
    first = dt(score["first_submit_ns"])
    ax.axvspan(0, first, color="#F9E2BA", alpha=0.9)
    ax.annotate(
        f"首次提交  {first * 1000:.2f} ms",
        xy=(first, 0.24),
        xytext=(0.18, 0.4),
        color=GOLD,
        fontsize=10.5,
        arrowprops={"arrowstyle": "->", "color": GOLD},
    )
    built = score["build_ms"] / 1000
    ax.axvline(built, ls=":", lw=1.4, color=TEAL)
    ax.text(
        built + 0.04,
        2.95,
        f"连续达标确认  {built:.3f} s\n全窗带内  {score['primary']['in_band']:.1%}",
        color=TEAL,
        fontsize=12,
    )
    ax.text(1.98, 5.48, "目标 5 N", ha="right", color=INK, fontsize=10.0)
    fig.text(0.09, 0.795, "正常链路   /   首次重置后由学生独立反馈", weight="bold", fontsize=12)
    columns = [
        ("条件", "正常提交", "发送结果未知"),
        ("控制权授予", "有", "有"),
        ("首次合格提交", f"{first * 1e3:.2f} ms", "无"),
        ("后继实角", f"{dt(score['first_angle_ns']) * 1000:.2f} ms", "不归因"),
        ("后继双指力", f"{dt(score['diagnostic']['first_force_ns']) * 1000:.2f} ms", "不归因"),
        ("提交次数", str(score["accepted"]), str(failed["accepted"])),
        ("诊断 MAE", f"{score['diagnostic']['observed_mae_N']:.4f} N", "不可计算"),
    ]
    for x, col in zip((0.09, 0.26, 0.39, 0.54, 0.67, 0.81, 0.938), columns, strict=True):
        for y, v, c in zip((0.274, 0.218, 0.162), col, (SLATE, TEAL, CORAL), strict=True):
            fig.text(
                x,
                y,
                v,
                ha="left" if x == 0.09 else "right",
                color=c,
                fontsize=10.7,
                weight="bold" if x == 0.09 else "normal",
            )
    foot(
        fig,
        "主窗计入对齐与等候，诊断从首次合格提交开始，共用原截止。后继读回指独立于动作回执的假设备观测。未执行实物抓放。",
    )
    finish(fig, out, "takeover")


def angle(root, tables, out):
    """Show an actual unaltered array pair and all-condition exposure, without simulating a reuse of the tape."""
    fig = sheet(
        "07     绝对角消融",
        "相同接触响应下，绝对角能让旧瓶模型向反方向动作",
        "11 月 3 日瓶子实录训练的 MLP-Summary   ·   只屏蔽当前绝对实角，仍保留参考差、相对运动、双指力与时钟   ·   事后开发仿真",
        8.6,
    )
    ax = fig.add_axes([0.082, 0.46, 0.405, 0.282])
    bx = fig.add_axes([0.55, 0.46, 0.397, 0.282])
    lines = []
    for i, (sub, source, caption, a) in enumerate(
        [
            ("factor_archive", "archive", "含绝对角", ax),
            ("factor_relative", "relative_archive", "屏蔽绝对角后配对重训", bx),
        ]
    ):
        path = root / sub / (source + "_MLP-Summary_42.npz")
        df = pd.read_csv(path.with_suffix(".csv"))
        with np.load(path) as tape:
            for case, c, ls in ((2130, BLUE, "-"), (2138, GOLD, "--")):
                row = df.iloc[case]
                raw = tape["raw"][case]
                if row.stops or row.goal_N != 5 or row.initial_N != 0.22 or row.pulse != 0:
                    raise ValueError("Unexpected opening example")
                a.plot(np.arange(1, len(raw) + 1) / 400, raw.mean(1), c=c, lw=1.6, ls=ls)
                if not i:
                    lines.append(Line2D([0], [0], color=c, lw=2.3, ls=ls, label=f"初始角 {row.opening:.2f}°"))
            p = tape["proposed"][0, [2130, 2138]]
        a.set_title(caption, loc="left", pad=10, weight="bold", fontsize=12)
        a.set_xlim(0, 3)
        a.set_ylim(-0.2, 6.2)
        a.set_yticks([0, 1, 2, 3, 4, 5, 6])
        a.set_xlabel("时间（s）")
        a.grid(axis="y")
        a.axhspan(4.75, 5.25, color=BAND, zorder=0)
        a.axhline(5, c=SLATE, ls=":", lw=1.1)
        a.text(
            0.96,
            0.29,
            f"首拍提议    {p[0]:+.3f}°  /  {p[1]:+.3f}°",
            ha="right",
            transform=a.transAxes,
            fontsize=10.5,
            bbox={"boxstyle": "round,pad=.32", "fc": "white", "ec": GRID},
        )
    ax.set_ylabel("双指均力（N）")
    fig.legend(handles=lines, loc="upper left", bbox_to_anchor=(0.069, 0.846), ncol=2)
    fig.text(0.95, 0.813, "场景 2130、2138   ·   训练种子 42   ·   同一噪声 741", ha="right", color=SLATE)
    table = pd.read_csv(tables / "factor_conditions.csv")
    data = table[(table.factor == "opening") & (table.method == "MLP-Summary")]
    fig.text(0.08, 0.325, "同一组 3,456 个条件 × 三个训练种子", fontsize=11, weight="bold")
    columns = [0.08, 0.28, 0.44, 0.61, 0.77, 0.93]
    for x, col in zip(
        columns, ["模型", "初始角", "按时建力", "保护停止", "末段稳定", "计划 MAE"], strict=True
    ):
        fig.text(x, 0.275, col, color=SLATE, ha="left" if x == 0.08 else "right")
    groups = data[data.source.isin(["archive", "relative_archive"])].copy()
    groups["angle"] = groups.value.astype(float)
    for row, y in zip(
        groups.sort_values(["source", "angle"]).itertuples(), (0.229, 0.187, 0.145, 0.103), strict=True
    ):
        fields = [
            "含绝对角" if row.source == "archive" else "屏蔽绝对角",
            f"{row.angle:.2f}°",
            f"{row.built:,} / {row.n:,}",
            f"{row.stops:,}",
            f"{row.end_stable:,} / {row.n:,}",
            f"{row.planned_mae_N:.4f} N",
        ]
        for x, val in zip(columns, fields, strict=True):
            fig.text(
                x, y, val, ha="left" if x == 0.08 else "right", color=INK if row.source == "archive" else TEAL
            )
    foot(
        fig,
        "重训后两条均力曲线重合。起始角和接触表面同时平移 3,660 个量化单位。这里没有模拟滑落，结果不能外推至真实持物。",
    )
    finish(fig, out, "angle")


def startup(tables, out):
    s = pd.read_csv(tables / "startup.csv")
    fig = sheet(
        "08     从接近到计分",
        "完成计分窗与满足指定力是两项独立结果",
        "实时时钟，无电机。每格固定 19 个 Summary 检查点，目标 5 N。全部保留原行程、限速、单指保护与 3 秒截止。",
        8.0,
    )
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=0.195, right=0.95, top=0.70, bottom=0.21, wspace=0.14)
    for ax, version, name in zip(
        axes, ["bench", "watch", "final"], ["原始调度", "末拍监视", "末拍监视与停后修复"], strict=True
    ):
        group = s[s.version == version]
        data = group.groupby(["surface", "slope"], as_index=False).agg(
            n=("ordinal", "size"), win=("checked_window", "sum"), ok=("checked_pass", "sum")
        )
        if len(data) != 6 or not data.n.eq(19).all():
            raise ValueError("Lost startup denominator")
        for i, row in enumerate(data.itertuples()):
            y = 5 - i
            ax.barh(y, row.ok, height=0.55, color=TEAL)
            ax.barh(y, row.win - row.ok, left=row.ok, height=0.55, color="#BCD1E5")
            ax.barh(y, row.n - row.win, left=row.win, height=0.55, color="#F0C7B8")
            ax.text(19.45, y, f"{row.ok}/19", va="center", color=TEAL, weight="bold", fontsize=10)
            if version == "bench":
                ax.text(
                    -0.05,
                    y,
                    f"{row.surface:.2f}°    /    {row.slope:.1f}",
                    va="center",
                    ha="right",
                    transform=ax.get_yaxis_transform(),
                    fontsize=10.5,
                )
        ax.set_yticks([])
        ax.set_ylim(-0.55, 5.55)
        ax.set_xlim(0, 24.8)
        ax.set_xticks([0, 5, 10, 15, 19])
        ax.axhline(2.5, color=GRID, lw=1.0)
        ax.grid(axis="x")
        ax.set_title(name, fontsize=12.3, weight="bold", loc="left", pad=12)
        ax.text(
            0.0,
            -0.22,
            f"完整 {data.win.sum()} / 114     达标 {data.ok.sum()} / 114",
            transform=ax.transAxes,
            fontsize=11.0,
            weight="bold",
        )
    fig.text(0.05, 0.728, "接触面   /   N 每度", color=SLATE, fontsize=10.5)
    fig.legend(
        [Line2D([0], [0], color=c, lw=8, solid_capstyle="butt") for c in [TEAL, "#BCD1E5", "#F0C7B8"]],
        ["完整且力达标", "完整但力未达标", "窗口未通过"],
        ncol=3,
        bbox_to_anchor=(0.5, 0.828),
        loc="upper center",
    )
    foot(
        fig,
        "右端为满足全部条件的次数。−234.35°、0.5 N/° 格的理论上限只有 4.175 N。三批复用相同检查点和次序，主机调度抖动未配平。",
    )
    finish(fig, out, "startup")


def actual_recheck(root, out):
    p = root / "field/20261215-bottle-body-02/physical-01"
    receipt = read(p / "execution.json")
    score = receipt["score"]
    start = score["primary"]["start_ns"]
    raw = native_table(p / "trace")
    raw = raw[raw.arrival < score["primary"]["end_ns"]].copy()
    raw["t"] = (raw.source - start) * 1e-9
    raw["force"] = raw[["left", "right"]].mean(axis=1)
    rows = pd.DataFrame(json.loads(x) for x in (p / "trace/control.jsonl").read_bytes().splitlines())
    accepted = rows[(rows.gripper_action_source == "student") & (rows.send_status == "submitted")].copy()
    accepted["t"] = (accepted.decision_anchor_ns - start) * 1e-9
    accepted["delta"] = accepted.q_sent_deg - accepted.q_prev_sent_deg
    if len(accepted) != 148 or receipt["force_pass"] or not receipt["physical"]:
        raise ValueError("Changed second receipt")
    fig = sheet(
        "09     真机复验",
        "学生已接管，均力在 2.611 秒才进入目标带",
        "B601-DM 与 X518   ·   真实单轴   ·   静臂独立承托瓶   ·   实录 MLP-Summary   ·   主窗零点为首触样本到达时刻",
        9.0,
    )
    a = fig.add_axes([0.082, 0.533, 0.598, 0.266])
    z = fig.add_axes([0.745, 0.533, 0.212, 0.266])
    b = fig.add_axes([0.082, 0.17, 0.598, 0.226])
    a.axvspan(0.0, 0.60, color="#FEF2DC", alpha=0.95)
    a.axvspan(2.6111242, 3.0, color="#EBF6F4")
    a.axhspan(4.75, 5.25, color=BAND)
    a.axhline(5, c=TEAL, ls="--", lw=1.0)
    a.plot(raw.t, raw.force, c=INK, lw=1.7)
    a.set_xlim(0, 3.0)
    a.set_ylim(0, 5.9)
    a.set_yticks([0, 1, 2, 3, 4, 5])
    a.set_ylabel("实测双指均力（N）")
    a.set_xlabel("相对首触到达的时间（s）")
    a.grid(axis="y")
    a.text(0.03, 4.02, "前 0.6 s\n峰值 1.47 N", color=GOLD, fontsize=10.5)
    a.text(2.97, 5.46, "目标 5 N   /   ±0.25 N", ha="right", color=TEAL, weight="bold", fontsize=10.5)
    a.axvline(1.373634, c=CORAL, ls=":", lw=1)
    a.annotate(
        "两指同步降载",
        xy=(1.375, 0.35),
        xytext=(1.77, 0.5),
        color=CORAL,
        weight="bold",
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.1},
    )
    sel = raw[(raw.t >= 1.35) & (raw.t < 1.390)]
    for col, c, lab in [("left", BLUE, "左指"), ("right", GOLD, "右指")]:
        z.plot(sel.t * 1e3 - 1350, sel[col], color=c, lw=1.5, marker="o", ms=3.5, label=lab)
    z.axvspan(8.46, 23.63, color="#FBECE6", zorder=-1)
    z.set_ylim(0, 5.15)
    z.set_xlim(0, 40)
    z.set_yticks([0, 1, 2, 3, 4])
    z.set_xlabel("自 1.350 s 起（ms）")
    z.set_title("载荷突降细节（N）", loc="left", weight="bold", fontsize=11, pad=8)
    z.legend(loc="upper right", ncol=2, fontsize=9.5, labelspacing=0.3, columnspacing=1.0, handlelength=1.0)
    z.grid(axis="y")
    b.axvspan(0, 0.6, color="#FEF2DC")
    b.plot(accepted.t, accepted.q_measured_deg, color=BLUE, lw=1.6, label="独立实角读回")
    b.step(accepted.t, accepted.q_sent_deg, where="post", color=TEAL, lw=1.7, label="学生实发参考")
    b.axvline(1.373634, c=CORAL, lw=1, ls=":")
    b.set_xlim(0, 3.0)
    b.set_ylim(-245.5, -231.7)
    b.set_yticks([-245, -242, -239, -236, -233])
    b.set_xlabel("相对首触到达的时间（s）")
    b.set_ylabel("夹爪角度（°）")
    b.grid(axis="y")
    b.legend(loc="upper left", fontsize=10.2)
    b.annotate(
        "前 56 拍均达到当拍闭合上界",
        xy=(1.0, -239.8),
        xytext=(1.35, -243.8),
        color=SLATE,
        fontsize=10.3,
        arrowprops={"arrowstyle": "->", "color": SLATE},
    )
    for i, (k, v) in enumerate(
        [
            ("合格提交", "148 次"),
            ("受限动作", "111 次"),
            ("带内时间", "0.387 s"),
            ("带内占比", "12.91%"),
            ("完整计分窗", "未通过"),
        ]
    ):
        y = 0.39 - i * 0.052
        fig.text(0.745, y, k, color=SLATE, fontsize=11)
        fig.text(0.954, y, v, color=INK if i < 3 else CORAL, weight="bold", ha="right", fontsize=11.5)
    foot(
        fig,
        "末拍起算时剩 0.678 ms，写前超时。连续 0.40 秒与至少 80% 带内均未达到。操作者未见异常、无人干预，停后按现场规程卸载。",
    )
    finish(fig, out, "real_recheck")


def full_field(root, out):
    """Use independently reported timestamps for scoring and visualize only actually observed signals."""
    fig = sheet(
        "10     完整现场计分窗",
        "双指均力首次进入目标带用了 855 毫秒，三秒内带内占比 64.73%",
        "真实静臂承托瓶   ·   04 号接入   ·   冻结实录 MLP-Summary   ·   采用现场 Teacher 的夹爪配置   ·   全部 149 次反馈均由学生提交",
        8.7,
    )
    folder = root / "field/20261215-bottle-body-04/physical-01"
    entry = read(folder / "execution.json")
    w = entry["score"]["primary"]
    s = read(TASK / "field/field04.json")["score"]
    start = w["start_ns"]
    dat = native_table(folder / "trace")
    dat = dat[(dat.arrival <= w["end_ns"]) & (dat.source > start)].copy()
    dat["t"] = (dat.source - start) * 1e-9
    dat["f"] = (dat.left + dat.right) / 2
    rows = pd.DataFrame(
        [json.loads(line) for line in (folder / "trace/control.jsonl").read_bytes().splitlines()]
    )
    sent = rows[(rows.gripper_action_source == "student") & (rows.send_status == "submitted")].copy()
    sent["t"] = (sent.decision_anchor_ns - start) * 1e-9
    if (
        len(dat) != 1199
        or len(sent) != 149
        or entry["force_pass"]
        or not entry["window_pass"]
        or not entry["physical"]
    ):
        raise ValueError("Field evidence changed")
    a = fig.add_axes([0.08, 0.51, 0.568, 0.272])
    a.axvspan(0, 0.60, color="#FDF1D9", alpha=0.85)
    a.axhspan(4.75, 5.25, color=BAND)
    a.axhline(5, c=ACCENT, ls="--", lw=1.05)
    a.plot(dat.t, dat.f, c=INK, lw=1.8)
    a.grid(axis="y")
    a.set_ylim(0, 5.96)
    a.set_yticks(range(6))
    a.set_xlim(0, 3)
    a.set_ylabel("实测双指均力（N）")
    a.text(0.035, 5.37, "5 N", weight="bold", color=TEAL, fontsize=10)
    a.set_xlabel("首触到达后（s）")
    for target, x, y, label in [
        (0.8549456, 0.82, 1.3, "首次进带  0.855 s"),
        (1.2575667, 1.54, 2.88, "连续达标  1.258 s"),
    ]:
        a.annotate(
            label,
            xy=(target, dat.loc[(dat.t - target).abs().idxmin(), "f"]),
            xytext=(x, y),
            color=INK,
            weight="bold",
            fontsize=10.5,
            arrowprops={"arrowstyle": "->", "color": SLATE},
        )
    a.text(0.37, 0.34, "0.60 s", color=GOLD, weight="bold", fontsize=9.9)
    a.set_title("主窗从首触到达起算，包含交接和建力", loc="left", fontsize=11.4, weight="bold")
    b = fig.add_axes([0.717, 0.51, 0.236, 0.272])
    b.axhspan(4.75, 5.25, color=BAND)
    b.axhline(5, c=ACCENT, ls="--", lw=1.05)
    b.plot(dat.t, dat.f, c=INK, lw=1.45)
    b.fill_between(dat.t, 5.25, dat.f, where=dat.f >= 5.25, color=CORAL)
    b.grid(axis="y")
    b.set_xlim(1.22, 3)
    b.set_ylim(4.87, 5.41)
    b.set_xticks([1.5, 2, 2.5, 3])
    b.set_yticks([4.9, 5, 5.1, 5.2, 5.25, 5.35])
    b.set_title("两次越上界，累计 201 ms", loc="left", weight="bold", fontsize=11.5)
    b.set_xlabel("局部放大（s）")
    b.text(2.975, 5.35, "峰值 5.310 N", color=CORAL, ha="right", fontsize=10, weight="bold")
    c = fig.add_axes([0.08, 0.172, 0.568, 0.182])
    c.plot(sent.t, sent.q_measured_deg, c=BLUE, lw=1.5, label="实角读回")
    c.step(sent.t, sent.q_sent_deg, where="post", c=TEAL, lw=1.5, label="实发参考")
    c.set_ylim(-239.8, -228)
    c.set_xlim(0, 3)
    c.set_ylabel("夹爪角度（°）")
    c.set_xlabel("首触到达后（s）")
    c.set_yticks([-238, -236, -234, -232, -230])
    c.legend(loc="lower right", ncol=2, fontsize=9.9)
    c.grid(axis="y")
    c.set_title("实际提交与角度读回", loc="left", weight="bold", fontsize=11.5)
    for i, (k, v, col) in enumerate(
        [
            ("低于下界", f"{s['low_ms'] / 1000:.3f} s", GOLD),
            ("目标带内", f"{s['inside_ms'] / 1000:.3f} s", TEAL),
            ("高于上界", f"{s['high_ms'] / 1000:.3f} s", CORAL),
            ("无有效区间", f"{s['missing_ms'] / 1000:.3f} s", SLATE),
            ("带内要求", "≥ 2.400 s", INK),
        ]
    ):
        y = 0.36 - 0.047 * i
        fig.text(0.717, y, k, color=SLATE, fontsize=11)
        fig.text(0.951, y, v, ha="right", weight="bold", fontsize=11.6, color=col)
    foot(
        fig,
        "首个学生提交在 38.34 ms，覆盖 99.83%。左、右峰值 5.333 和 5.289 N。操作者未见明显异常或干预，停后已按规程卸载。未测悬空持物。",
    )
    finish(fig, out, "full_field")


def field_profiles(root, tables, out):
    """Keep each measured clock origin. Never extend beyond the last pair or align on the peak."""
    data = pd.read_csv(tables / "field_scored.csv")
    names = {"pilot": ("实录示范", BLUE), "open_fixed": ("2/50 示范", CORAL), "open_b": ("2/25 示范", TEAL)}
    fig = sheet(
        "11     静臂承托实测",
        "同一目标力下，建力速度与触达后的回摆都影响得分",
        "三秒从首次有效接触到达起算。每条曲线对应单次重新摆位，均为冻结的 MLP-Summary，未施加外部扰动。",
        8.9,
    )
    axes = [fig.add_axes([x, 0.478, w, 0.292]) for x, w in [(0.079, 0.39), (0.539, 0.414)]]
    text = []
    handles = []
    for row in data.itertuples():
        name, col = names[row.active]
        folder = root / "field" / row.attempt / "physical-01"
        score = read(folder / "execution.json")["score"]["primary"]
        raw = native_table(folder / "trace")
        raw = raw[(raw.source > score["start_ns"]) & (raw.arrival <= score["end_ns"])].copy()
        force = 0.5 * (raw.left + raw.right)
        t = (raw.source - score["start_ns"]) * 1e-9
        if len(raw) != row.observed_pairs or abs(force.max() - row.peak_mean_N) > 1e-6:
            raise ValueError("Changed measured curve")
        for ax in axes:
            (ln,) = ax.plot(t, force, c=col, lw=1.7, label=f"{row.attempt[-2:]}  {name}")
        handles.append(ln)
        text.append(
            [
                f"{row.attempt[-2:]}    {name}",
                f"{row.first_entry_ms:.0f} ms",
                f"{row.settled_ms:.0f} ms",
                f"{row.peak_mean_N:.3f} N",
                f"{row.bracketed_mae_N:.3f} N",
                f"{100 * row.band:.2f}%",
                f"{row.inside_ms - 2400:+.1f} ms",
                col,
            ]
        )
    for i, ax in enumerate(axes):
        ax.axhspan(4.75, 5.25, zorder=-2, color=BAND)
        ax.axhline(5, ls="--", c=INK, alpha=0.6, lw=0.95, zorder=0)
        ax.grid(axis="y")
        ax.set_xlim((0, 1.0) if i == 0 else (0.15, 3))
        ax.set_ylim(
            (0, max(6.35, data.peak_mean_N.max() + 0.25))
            if i == 0
            else (4.25, max(6.12, data.peak_mean_N.max() + 0.18))
        )
        ax.set_xlabel("首触到达后（s）")
        ax.set_ylabel("双指法向力均值（N）")
        ax.set_title(["最初一秒", "目标带附近的实测细节"][i], loc="left", fontsize=12, weight="bold")
    fig.legend(handles=handles, ncol=len(handles), loc="center right", bbox_to_anchor=(0.954, 0.82))
    ticks = [0.05, 0.308, 0.448, 0.566, 0.697, 0.82, 0.95]
    for j, line in enumerate(
        [
            [
                "试次与训练来源",
                "首次入带",
                "连续达标",
                "均力峰值",
                "观测 MAE",
                "带内时间",
                "距 2,400 ms",
                SLATE,
            ],
            *text,
        ]
    ):
        y = 0.345 - j * 0.064
        fig.add_artist(
            Line2D([0.048, 0.953], [y - 0.018, y - 0.018], color=GRID, lw=0.9, transform=fig.transFigure)
        )
        for k, (left, label) in enumerate(zip(ticks, line[:-1], strict=True)):
            fig.text(
                left,
                y,
                label,
                ha="left" if k == 0 else "right",
                fontsize=10.8 if not j else 12,
                color=SLATE if not j else (line[-1] if k in (0, 5) else INK),
                weight="bold" if (j and k in (0, 5)) else "normal",
            )
    foot(
        fig,
        "绿带为 4.75–5.25 N。表中只列完整现场窗，未接管、超时与中断均在现场账本。各版本仅一抓，无法据此确定优劣。",
    )
    finish(fig, out, "station_comparison")


def transfer_comparison(tables, out):
    data = pd.read_csv(tables / "transfer_influence.csv")
    sample = data[(data.seed == 42) & (data.panel == "followup") & (data.scope == "station_5N")].sort_values(
        "contact"
    )
    if len(sample) != 12 or sample.n.sum() != 96:
        raise ValueError("Missing paired profiles")
    fig = sheet(
        "12     较慢响应仿真",
        "减小示范增益压低了过冲，新增通过集中在一种接触条件",
        "每行固定一种接触假设，汇总两种接近距离与四个噪声种子。差值取 2/25 减 2/50，均用第 42 号 Summary、5 N、无外加扰动。",
        8.9,
    )
    axes = fig.subplots(1, 4, sharey=True)
    fig.subplots_adjust(left=0.112, right=0.949, bottom=0.193, top=0.764, wspace=0.21)
    for i, (ax, (key, label, desire, unit)) in enumerate(
        zip(
            axes,
            [
                ("peak_over_N", "平均过冲", -1, "N"),
                ("travel_deg", "参考总行程", -1, "°"),
                ("band", "带内时间", 1, "百分点"),
                ("net_pass", "通过数", 1, "次"),
            ],
            strict=True,
        )
    ):
        values = sample[key].to_numpy() * (100 if key == "band" else 1)
        y = np.arange(len(values))
        colors = [
            TEAL if value * desire > 1e-9 else CORAL if value * desire < -1e-9 else SLATE for value in values
        ]
        ax.axvline(0, color=INK, lw=1.05, zorder=0)
        ax.barh(y, values, color=colors, height=0.46, zorder=2)
        ax.set_title(label, loc="left", fontsize=12.2, weight="bold")
        ax.set_xlabel(unit)
        ax.set_yticks(y, [s.replace("held_", "条件 ") for s in sample.contact])
        ax.grid(axis="y", lw=0.5)
        ax.grid(axis="x", lw=0.4)
        low = min(0, values.min())
        high = max(0, values.max())
        scale = max(high - low, 0.01)
        ax.set_xlim(low - (0.36 if low < 0 else 0.10) * scale, high + (0.36 if high > 0 else 0.05) * scale)
        for j, (v, c) in enumerate(zip(values, colors, strict=True)):
            sign = -1 if v < 0 else 1
            label = f"{v:+.2f}" if i == 0 else f"{v:+.1f}" if i < 3 else (f"{v:+.0f}" if v else "0")
            ax.text(
                v + sign * 0.035 * scale,
                j,
                label,
                va="center",
                ha="left" if sign > 0 else "right",
                color=c,
                fontsize=9.4,
                weight="bold",
            )
    axes[0].invert_yaxis()
    fig.text(0.112, 0.107, "绿色为 2/25 改善", color=TEAL, weight="bold", fontsize=10.6)
    fig.text(0.305, 0.107, "红色为 2/25 变差", color=CORAL, weight="bold", fontsize=10.6)
    fig.text(
        0.945,
        0.107,
        "7 个新增通过均来自条件 02。其他种子的方向并不一致。",
        ha="right",
        color=INK,
        fontsize=10.6,
    )
    foot(
        fig,
        "12 组动力学参数均为模拟假设。每组 8 条记录属于同组配对，种子与轨迹不能充当独立的实物样本。强扰动另行统计。",
    )
    finish(fig, out, "transfer_comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    parser.add_argument("--tables", type=Path, default=TASK / "tables")
    parser.add_argument("--out", type=Path, default=TASK / "figures")
    args = parser.parse_args()
    theme()
    root, tables, out = args.root, args.tables, args.out
    learning(tables, out)
    matched(root, out)
    correction(root, out)
    uncertainty(tables, out)
    physical(root, out)
    takeover(root, out)
    angle(root, tables, out)
    startup(tables, out)
    actual_recheck(root, out)
    full_field(root, out)
    field_profiles(root, tables, out)
    transfer_comparison(tables, out)


if __name__ == "__main__":
    main()
