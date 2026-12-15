"""Draw FV04 supplement figures directly from published tables, no device or checkpoint dependencies."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from fv04_figures import (
    BAND,
    BLUE,
    CORAL,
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
from matplotlib.lines import Line2D

COL = {
    "T": INK,
    "F": "#7A8799",
    "A": GOLD,
    "SimS": PURPLE,
    "SimH": BLUE,
    "DS": TEAL,
    "DH": "#CB7B1F",
    "DD": CORAL,
}
NAMES = {
    "T": "示范 2/25",
    "F": "固定 0.5/18",
    "A": "自适应 0.5/12",
    "SimS": "仿真 Summary",
    "SimH": "仿真 History",
    "DS": "D Summary",
    "DH": "D History",
    "DD": "D Delta",
}


def page(label, title, subtitle, h=8.4):
    fig = sheet(label, title, subtitle, h)
    fig.texts[1].set_text("2026.12.16     ·     闭环仿真")
    return fig


def legend(fig, arms, y):
    handles = [
        Line2D([], [], color=COL[k], lw=2.3, ls="--" if k == "T" else "-", label=NAMES[k]) for k in arms
    ]
    fig.legend(handles=handles, ncols=len(arms), loc="center", bbox_to_anchor=(0.5, y), fontsize=10.5)


def phases(folder, out, metric):
    a = pd.read_csv(folder / "traces/curves.csv")
    rate = metric == "in_band"
    fig = page(
        "01   /   分阶段时间曲线" if rate else "02   /   分阶段时间曲线",
        "哪些时刻落在目标力带内？" if rate else "掉力与回升如何影响瞬时误差？",
        "按 400 Hz 逐时刻统计。中断后不再计入带内。每行的深色虚线均为同源 Teacher。"
        if rate
        else "每一时刻只在仍有有效观测的试次上取绝对误差均值。中断后退出分母，需同时查看带内占比和中断数。",
        8.6,
    )
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=0.088, right=0.956, bottom=0.158, top=0.705, hspace=0.55, wspace=0.22)
    for row, arms in enumerate((["F", "A", "SimS", "SimH", "T"], ["DS", "DH", "DD", "T"])):
        legend(fig, arms, 0.794 if row == 0 else 0.425)
        for col, stage in enumerate(("normal", "build", "post")):
            ax = axes[row, col]
            data = a[a.stage == stage]
            for k in arms:
                z = data[data.arm == k]
                ax.plot(
                    z.ms,
                    z[metric] * (100 if rate else 1),
                    color=COL[k],
                    lw=1.55 if k != "T" else 1.25,
                    ls="--" if k == "T" else "-",
                    alpha=0.95,
                )
            ax.grid(axis="y")
            ax.set_xlim([(0, 1150), (-140, 1220), (-140, 1090)][col])
            ax.set_ylim(0, 103 if rate else [2.3, 1.9, 1.5][col])
            if row == 0:
                ax.set_title(
                    [
                        "正常加载     ·    首触对齐",
                        "建力中突降     ·    越阈对齐",
                        "稳后扰动     ·    施扰对齐",
                    ][col],
                    fontsize=11,
                    loc="left",
                    pad=9,
                    weight="bold",
                )
            else:
                ax.set_xlabel("距首触可用时刻（ms）" if col == 0 else "距各自扰动开始（ms）", fontsize=10)
            if col:
                ax.axvline(0, c=SLATE, lw=0.85, alpha=0.55)
            if col == 2:
                ax.axvline(450, c=SLATE, lw=0.85, ls=":")
            if col == 0:
                ax.set_ylabel("带内比例（%）" if rate else "观测 MAE（N）", fontsize=10)
            ax.tick_params(labelsize=9)
    foot(
        fig,
        "主批种子 42。各列分别为 2,880、8,640、11,520 个条件。对齐后仅取原窗范围内的时点。末列混合四类事件，450 ms 竖虚线为双向位移撤销。",
    )
    finish(fig, out, "phases" if rate else "mae")


def failures(folder, out):
    df = pd.read_csv(folder / "traces/examples.csv")
    raw = pd.read_csv(folder / "traces/samples.csv.gz")
    fig = page(
        "03   /   同条件轨迹",
        "末段回到目标力，整窗仍可能失败",
        "曲线为仿真双指均值。阴影为目标 ±0.25 N。右下图的深色竖线标出 D-Summary 首次低值中断，淡色虚线为其后未计分的读数。",
        8.8,
    )
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.079, right=0.948, top=0.73, bottom=0.152, hspace=0.55, wspace=0.17)
    legend(fig, ["T", "DS", "SimH", "DD"], 0.808)
    for ax, (key, title) in zip(
        axes.flat,
        [
            (1474, "快响应下，仿真 History 先拉回目标"),
            (18602, "慢响应下，五种学生都没过窗"),
            (2150, "D-Summary 恢复成功，仍差 2.5 ms"),
            (4, "斜率改变后，低值先于新动作生效"),
        ],
        strict=True,
    ):
        for k in ("SimH", "DD", "DS", "T"):
            z = raw[(raw.id == key) & (raw.arm == k)]
            r = df[(df.id == key) & (df.arm == k)].iloc[0]
            if k == "DS":
                ax.axhspan(r.goal_N - 0.25, r.goal_N + 0.25, color=BAND, zorder=-1)
            valid = z.valid.to_numpy()
            f = ((z.left + z.right) / 2).to_numpy()
            tm = z.ms.to_numpy() / 1000
            ax.plot(tm[valid], f[valid], lw=1.6, ls="--" if k == "T" else "-", color=COL[k])
            if not valid.all() and k == "DS":
                ax.axvline(tm[valid][-1], color=SLATE, lw=1.1)
                ax.plot(tm[~valid], f[~valid], lw=1.1, ls=":", color=TEAL, alpha=0.65)
        ax.set_title(f"{key}    {title}", loc="left", fontsize=11, weight="bold", pad=10)
        ax.set(xlim=(0, 3), ylim=(-0.06, 4.0 if key == 2150 else 3.45), ylabel="双指均力（N）")
        ax.grid(axis="y")
        ax.tick_params(labelsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("距首触可用时刻（s）", fontsize=10)
    foot(
        fig,
        "每格一个主批条件。曲线使用固定种子 42，经典组无训练种子。实例为事后选取，只解释失败过程。所有方法的原生曲线见本地查看器。",
    )
    finish(fig, out, "failures")


def losses(folder, out):
    df = pd.read_csv(folder / "tables/primary.csv")
    fig = page(
        "04   /   三秒时间分解",
        "最先丢掉的时间来自建力，低值截断又放大了损失",
        "每一行按全部计划试次计算。条长为三秒中没有得到带内计分的时间，右侧为毫秒。比较同源 Teacher 与 D-Summary 42。",
        7.4,
    )
    ax = fig.add_axes([0.196, 0.18, 0.702, 0.56])
    defs = [
        ("建力低力", ["build_low_ms"], BLUE),
        ("建力超调", ["build_high_ms"], PURPLE),
        ("重新建力", ["reload_low_ms", "reload_high_ms"], TEAL),
        ("稳后恢复", ["recover_low_ms", "recover_high_ms"], GOLD),
        ("其他出带", ["hold_out_ms"], CORAL),
        ("未覆盖", ["missing_ms"], "#AABBC5"),
    ]
    labels = []
    for i, stage in enumerate(("normal", "build", "post")):
        for j, arm in enumerate(("T", "DS")):
            row = df[(df.arm == arm) & (df.stage == stage)].iloc[0]
            pos = 3 * i + j
            labels.append(
                (pos, ("正常", "建力突降", "稳后扰动")[i] + "   /   " + ("示范" if not j else "D 摘要"))
            )
            start = 0
            for name, cols, color in defs:
                width = row[cols].sum()
                ax.barh(pos, width, height=0.76, left=start, color=color, label=name if pos == 0 else None)
                if width > 65:
                    ax.text(
                        start + width / 2,
                        pos,
                        f"{width:.0f}",
                        ha="center",
                        va="center",
                        weight="bold",
                        color="white" if name != "未覆盖" else INK,
                    )
                start += width
            ax.text(start + 15, pos, f"{start:.0f}", ha="left", va="center", weight="bold", color=INK)
    ax.invert_yaxis()
    ax.set(
        yticks=[x[0] for x in labels],
        yticklabels=[x[1] for x in labels],
        xlim=(0, 1020),
        xlabel="每个计划窗损失的带内时间（ms）",
    )
    ax.grid(axis="x")
    ax.legend(loc="center", bbox_to_anchor=(0.43, 1.11), ncols=6, handlelength=1.3, columnspacing=1.8)
    foot(
        fig,
        "未覆盖含每窗 2.5 ms 无法积分的首尾间隔及低值中断后的时段。建力突降的事件后时间归入重新建力。各段互斥，数值四舍五入。",
    )
    finish(fig, out, "budget")


def speed_plot(folder, out):
    df = pd.read_csv(folder / "audit/servo_pairs.csv")
    df = df[(df.stratum == "all") & (df.reference == "T")]
    fig = page(
        "05   /   另取 24 组软接触",
        "同一组接触换伺服响应，History 的相对成绩改变",
        "横轴为学生减同源 Teacher 的三秒通过率，单位为百分点。点为五训练种子均值，线为按 24 组接触配对重采样的 95% 区间。",
        7.2,
    )
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=0.16, right=0.95, bottom=0.20, top=0.675, wspace=0.12)
    arms = ["SimS", "SimH", "DS", "DH", "DD"]
    for ax, key, title in zip(
        axes,
        ["build_shift", "build_change", "post_change"],
        ["建力 · 表面偏移", "建力 · 换斜率", "稳后 · 换斜率"],
        strict=True,
    ):
        ax.axvline(0, color=INK, lw=0.9)
        for i, m in enumerate(arms):
            for dy, sp, c in ((-0.14, "fast", TEAL), (0.14, "slow", CORAL)):
                r = df[(df.arm == m) & (df.event == key) & (df.speed == sp)].iloc[0]
                ax.hlines(i + dy, r.p025 * 100, r.p975 * 100, lw=2, color=c)
                ax.scatter(r.d_pass * 100, i + dy, s=44, color=c, zorder=3)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=9)
        ax.grid(axis="x")
        ax.set_xlim(-50, 55)
        ax.set_xticks([-40, -20, 0, 20, 40])
        ax.set_yticks(range(len(arms)), [NAMES[m] for m in arms])
        ax.set_ylim(4.55, -0.55)
        ax.set_xlabel("通过率差（百分点）")
    fig.legend(
        handles=[
            Line2D([], [], color=k, lw=2, marker="o", label=n)
            for k, n in ((TEAL, "快响应 45–95 ms"), (CORAL, "慢响应 125–230 ms"))
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.76),
        ncols=2,
    )
    foot(
        fig,
        "这一批在主表之后独立生成。每组内只改变位置伺服时间常数，接触、初始间隙、噪声与延迟相同。两种读回年龄等权。",
    )
    finish(fig, out, "speed")


def actions(folder, out):
    df = pd.read_csv(folder / "branches/targeted.csv")
    df = df[df.scope == "all"]
    options = [
        ("first", 0.4, "重置首拍　+0.4°"),
        ("approach", 0.4, "接近目标　+0.4°"),
        ("fall", 0.4, "首次掉力　+0.4°"),
        ("held_high", -0.4, "稳后超上界　−0.4°"),
        ("held_rebound", -0.4, "稳后回升　−0.4°"),
        ("quiet", 0.05, "平静保持　+0.05°"),
    ]
    fig = page(
        "06   /   单拍反事实",
        "改善取决于何时改动作",
        "D-Summary 五种子。每次仅改一拍，随后恢复原策略。左图按触发子集计算整窗净通过率变化，右图保留正反两种翻转。",
        7.3,
    )
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.214, right=0.937, top=0.681, bottom=0.17, wspace=0.24)
    for i, (rule, step, _) in enumerate(options):
        for dy, key, color in ((-0.14, "explore", BLUE), (0.14, "repeat", TEAL)):
            r = df[(df.split == key) & (df.rule == rule) & (df.step == step)].iloc[0]
            left.hlines(i + dy, 100 * r.p025, 100 * r.p975, lw=2, color=color)
            left.scatter(100 * r.d_rate, i + dy, s=42, color=color, zorder=3)
            if key == "repeat":
                right.barh(i, r.gain, height=0.52, color=TEAL)
                right.barh(i, -r.harm, height=0.52, color=CORAL)
                right.text(r.gain + 9, i, str(r.gain), va="center", ha="left", fontsize=10)
                right.text(-r.harm - 9, i, str(r.harm), va="center", ha="right", fontsize=10)
    for ax in (left, right):
        ax.set_ylim(5.6, -0.6)
        ax.grid(axis="x")
        ax.axvline(0, color=INK, lw=1)
    left.set_yticks(range(6), [r[2] for r in options], fontsize=10)
    left.set_xlim(-2.6, 7.0)
    left.set_xlabel("通过率差（百分点）")
    right.set_yticks([])
    right.set_xlim(-230, 330)
    right.set_xticks([-200, -100, 0, 100, 200, 300], ["200", "100", "0", "100", "200", "300"])
    right.set_xlabel("复核组   ·   通过变失败   /   失败变通过（次）")
    left.legend(
        handles=[Line2D([], [], marker="o", color=c, label=n) for c, n in [(BLUE, "探索"), (TEAL, "复核")]],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncols=2,
    )
    right.legend(
        handles=[Line2D([], [], lw=6, color=c, label=n) for c, n in [(CORAL, "恶化"), (TEAL, "改善")]],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncols=2,
    )
    foot(
        fig,
        "每半 24 组独立接触，线段为按接触重采样的 95% 区间。触发分母随状态而变。附加量为闭向参考增量的相对变化，只用于仿真诊断。",
    )
    finish(fig, out, "actions")


def main(folder, out):
    theme()
    phases(folder, out, "in_band")
    phases(folder, out, "observed_mae_N")
    failures(folder, out)
    losses(folder, out)
    speed_plot(folder, out)
    actions(folder, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
