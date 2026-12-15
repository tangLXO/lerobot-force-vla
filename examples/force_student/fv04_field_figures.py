"""Visual diagnostics from the two development experiments and their original traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_figures import (
    BAND,
    BLUE,
    COLOR,
    CORAL,
    DISPLAY,
    GOLD,
    INK,
    ROOT,
    SLATE,
    TEAL,
    finish,
    foot,
    native_table,
    read,
    sheet,
    theme,
)

ROLE = ["fixed", "adaptive", "MLP-History", "MLP-Summary"]


def grip(folder):
    """Plot the raw samples relative to contact availability."""
    base = folder / "physical-01"
    v = read(base / "execution.json")
    table = native_table(base / "trace")
    z = v["score"]["primary"]["start_ns"]
    table["t"] = (table.source - z) / 1e9
    table["mean"] = (table.left + table.right) / 2
    return table.loc[table.t.between(-0.01, 3)].copy()


def setup(axis, caption, xlim, ylim):
    """Keep the axes consistent within each comparison."""
    axis.set(xlim=xlim, ylim=ylim)
    axis.grid(axis="y")
    axis.set_title(caption, loc="left", fontsize=12.8, weight="bold", pad=13)


def bottles(root, out):
    """Show the independent 3 N calibration and resolve the largest B drop."""
    fig = sheet(
        "13     现场独立标定",
        "同为 3 N，装水扁瓶在加载时出现双指同步掉力",
        "每个瓶身一次独立承托。横轴以首次有效接触到达时刻为零，均力由两个指垫的原生法向力平均得到。",
        8.0,
    )
    top, detail = fig.add_axes([0.09, 0.51, 0.856, 0.26]), fig.add_axes([0.09, 0.145, 0.5, 0.231])
    setup(top, "原固定 I-P   ·   2.5 / 12", (-0.01, 3.0), (0, 3.4))
    top.axhspan(2.75, 3.25, color=BAND)
    top.axhline(3, color=SLATE, ls="--", lw=1)
    top.set_ylabel("双指均力（N）")
    for slot, color, label in (("A", TEAL, "A   原瓶"), ("B", BLUE, "B   装水扁瓶")):
        path = root / "bottles" / f"cal-{slot}-03"
        data = grip(path)
        top.plot(data.t, data["mean"], color=color, label=label, lw=1.75)
    top.set_xlabel("时间（s）", loc="right", labelpad=-1)
    top.legend(loc="lower right", ncol=2)
    b = data[data.seq.between(420, 450)].copy()
    top.axvspan(0.866, 0.911, color=CORAL, alpha=0.14)
    top.annotate(
        "约 20 ms 内下降 1.59 N",
        (0.898, 0.84),
        (1.13, 0.42),
        color=CORAL,
        arrowprops={"arrowstyle": "->", "color": CORAL},
        fontsize=10.5,
    )
    setup(detail, "B  瓶掉力前后   ·   原生样本", (852, 923), (0.4, 2.82))
    detail.axvspan(877.5123, 897.252, color=CORAL, alpha=0.075)
    for col, label, color in [("left", "左指", GOLD), ("right", "右指", BLUE)]:
        detail.plot(b.t * 1000, b[col], color=color, lw=1.5, marker="o", ms=3.8, label=label)
    detail.set_ylabel("法向力（N）")
    detail.set_xlabel("时间（ms）", loc="right", labelpad=-2)
    detail.legend(loc="lower left", ncol=2)
    for y, k, val, units in [
        (0.331, "突降前后均力", "2.427 → 0.839", "N"),
        (0.255, "相邻两拍实角", "−236.48 → −236.33", "°"),
    ]:
        fig.text(0.639, y, k, color=SLATE, fontsize=10.5)
        fig.text(0.944, y, val + "  " + units, color=INK, weight="bold", ha="right", fontsize=12.0)
    fig.text(
        0.639,
        0.183,
        "这段时间仍在闭合。现有数据无法区分瓶壁变形、\n接触滑动和外部扰动。",
        fontsize=10.6,
        linespacing=1.55,
        color=SLATE,
        va="top",
    )
    foot(
        fig,
        "两抓的触点与开度存在差别。用户事后均确认卸载，B 未观察到明显异常。标定不计入重抓，也不作为独立留出。",
    )
    finish(fig, out, "bottles")


def manual(root, tables, out):
    """Keep the retired user-release series out of the new series."""
    d = pd.read_csv(tables / "manual_attempts.csv").sort_values("number")
    fig = sheet(
        "14     手动卸载版   ·   单独封存",
        "四种方法均完成三秒窗，第四抓介入时段未确认",
        "B 装水扁瓶，两宽面独立承托，目标 2 N。每种方法仅 1 抓，按实际先后排列。",
        h=8,
    )
    for i, r in enumerate(d.itertuples()):
        panel = fig.add_axes([0.08 + 0.468 * (i % 2), 0.535 - 0.352 * (i // 2), 0.39, 0.22])
        c = COLOR[r.method]
        setup(panel, f"{r.station}     {DISPLAY.get(r.method, r.method)}", (-0.005, 3), (0, 2.67))
        panel.set_yticks([0, 1, 2])
        panel.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
        panel.axhspan(1.75, 2.25, color=BAND)
        panel.axhline(2, color=SLATE, ls="--", lw=0.9)
        x = grip(root / "bottles/onsite-23-reopen" / r.station)
        panel.plot(x.t, x["mean"], lw=1.8, color=c)
        if i % 2 == 0:
            panel.set_ylabel("双指均力（N）")
        if i >= 2:
            panel.set_xlabel("时间（s）", loc="right", labelpad=-2)
        panel.text(
            0.99,
            1.086,
            f"带内 {r.band:.2%}",
            transform=panel.transAxes,
            ha="right",
            color=c,
            weight="bold",
            fontsize=12,
        )
        panel.plot(r.first_ms / 1000, np.interp(r.first_ms / 1000, x.t, x["mean"]), "o", color=c, ms=5)
        panel.text(
            0.985,
            0.31,
            f"确认建力  {r.settled_ms:.0f} ms     ·     MAE  {r.mae_N:.3f} N",
            ha="right",
            transform=panel.transAxes,
            color=SLATE,
            fontsize=10.5,
        )
        if r.intervention:
            panel.text(
                0.985,
                0.098,
                "现场介入标记为是，时段未知",
                ha="right",
                transform=panel.transAxes,
                color=CORAL,
                fontsize=10.2,
            )
    foot(
        fig,
        "圆点表示首次成功反馈提交。带内须处于目标 ±0.25 N。停后手动卸载，新版固定开位另计。第四抓仍保留在尝试分母中。",
    )
    finish(fig, out, "manual_block")


def tradeoff(tables, out):
    """Compare the quick-response counterexample with the two matched-gain searches."""
    data = pd.read_csv(tables / "simulation_summary.csv")
    arms = [
        ("fixed", "narrow", "固定 5/72", CORAL),
        ("fixed", "joint", "固定 0.5/18", SLATE),
        ("adaptive", "joint", "自适应 0.5/12", COLOR["adaptive"]),
        ("aligned/open_b", "MLP-Summary", "Summary", TEAL),
        ("aligned/open_b", "MLP-History", "History", BLUE),
    ]
    fig = sheet(
        "15     反例与复验",
        "窄条件下的赢家，在快响应条件下有 46 次低力中断",
        "同一三秒规则。两学习组显示 2/25 示范的预指定种子 42。快响应第一组参与联合整定，第二组同时改变了噪声。",
        7.2,
    )
    for j, (scenario, label) in enumerate(
        [
            ("loading", "加载变化   ·   432 条"),
            ("quick", "快响应   ·   320 条"),
            ("velocity78", "提高速度并更换噪声   ·   320 条"),
        ]
    ):
        panel = fig.add_axes([0.165 + 0.274 * j, 0.239, 0.227, 0.476])
        sub = data[(data.experiment == "joint") & (data.scenario == scenario) & data.train_seed.isin([0, 42])]
        panel.set_title(label, fontsize=12, weight="bold", loc="left", pad=18)
        for i, (kind, model, _title, col) in enumerate(arms):
            r = sub[(sub.group == kind) & (sub.method == model)].iloc[0]
            x = r.passed / r.n
            panel.barh(4 - i, 1.0, color="#edf2f4", height=0.46)
            panel.barh(4 - i, x, color=col, height=0.46)
            panel.text(
                0.035,
                4 - i,
                f"{int(r.passed)} 通过",
                va="center",
                fontsize=10.8,
                color="white",
                weight="bold",
            )
            if r.low:
                panel.text(
                    1.02, 4 - i, f"{int(r.low)}", color=CORAL, va="center", fontsize=10.6, weight="bold"
                )
        panel.set(xlim=(0, 1.14), ylim=(-0.57, 4.57))
        panel.set_yticks(range(5), [a[2] for a in arms][::-1] if j == 0 else [])
        panel.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
        panel.tick_params(axis="y", labelsize=11.2)
    fig.text(
        0.165,
        0.124,
        "右侧红字为低力中断次数。未标注即为零。通过按全部尝试计，低力中断是未通过的原因之一。",
        fontsize=11,
        color=SLATE,
    )
    foot(fig, "不同面板的接触和执行器设置不同。不能据此断定某一组在真实瓶身上更好。")
    finish(fig, out, "tradeoff")


def field_path(root, record):
    """Select only the actual recorded version for this visit."""
    folder = (
        "onsite-return-01"
        if record.ordinal == 1
        else "fixed-B"
        if record.ordinal == 2
        else "fixed-B-02"
        if record.ordinal <= 6
        else "fixed-B-04"
        if record.ordinal <= 24
        else "fixed-A-02"
    )
    return root / "bottles" / folder / record.station


def physical_cells(root, tables, out):
    """Plot the middle block in each cell without choosing by score."""
    rows = pd.read_csv(tables / "fixed_position_attempts.csv")
    labels = {
        "fixed": "固定 I-P",
        "adaptive": "自适应 I-P",
        "MLP-Summary": "Summary",
        "MLP-History": "History",
    }
    fig = sheet(
        "16     两个开发瓶的实测轨迹",
        "第二轮实测中，学习组更早达到连续 400 ms 的稳定要求",
        "固定展示四个条件的第 2 个区组，每条线代表一次静臂接触。零点为接触、目标和许可同时有效的时刻。底色为目标 ±0.25 N。",
        8.65,
    )
    for k, (slot, n) in enumerate([("A", 2), ("A", 3), ("B", 2), ("B", 3)]):
        panel = fig.add_axes([0.084 + 0.458 * (k % 2), 0.541 - 0.35 * (k // 2), 0.402, 0.238])
        selected = rows[(rows.slot == slot) & (rows.target_N == n) & (rows.cycle == 2)]
        label = slot + "  " + ("原瓶" if slot == "A" else "装水扁瓶") + f"  ·  {n} N"
        setup(panel, label, (-0.01, 3.005), (0, 2.89 if n == 2 else 4.05))
        panel.axhspan(n - 0.25, n + 0.25, color=BAND)
        panel.axhline(n, color=SLATE, lw=0.95, ls="--")
        panel.set_yticks(range(int(panel.get_ylim()[1]) + 1))
        panel.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
        panel.text(
            0.99,
            1.077,
            f"{selected.station.min()} – {selected.station.max()}",
            transform=panel.transAxes,
            va="bottom",
            ha="right",
            fontsize=10.8,
            color=SLATE,
        )
        for kind in ["fixed", "adaptive", "MLP-Summary", "MLP-History"]:
            (r,) = list(selected[selected.method == kind].itertuples())
            x = grip(field_path(root, r))
            panel.plot(
                x.t,
                x["mean"],
                color={"fixed": SLATE, "adaptive": GOLD}.get(kind, COLOR[kind]),
                lw=1.5,
                label=labels[kind],
            )
        if not k % 2:
            panel.set_ylabel("双指均力（N）")
        if k >= 2:
            panel.set_xlabel("时间（s）", loc="right", labelpad=-3)
    handles, names = panel.get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.076),
        ncol=4,
        handlelength=2.6,
        fontsize=11.2,
    )
    foot(
        fig,
        "每格另有两个区组，汇总统计保留全部 48 次。瓶身经历重复加载，曲线对应不同抓取，不能按相同外部扰动解读。",
    )
    finish(fig, out, "four_methods")


def paired(tables, out):
    """Plot every matched difference, keeping interrupted blocks visible."""
    d = pd.read_csv(tables / "fixed_position_paired.csv")
    fig = sheet(
        "17     实测配对差   ·   12 个区组",
        "两种学习策略的带内时间接近，与自适应 I-P 的差别集中在 3 N",
        "每个点是同瓶、同目标、同轮次的两次实际接触。向右表示左侧所列方法的带内时间更长。虚线为 5 个百分点，即 150 ms。",
        7.8,
    )
    labels = ["History − Summary", "History − 自适应", "Summary − 自适应"]
    groups = [("A", 2), ("B", 2), ("A", 3), ("B", 3)]
    for j, (left, right) in enumerate(
        [("MLP-History", "MLP-Summary"), ("MLP-History", "adaptive"), ("MLP-Summary", "adaptive")]
    ):
        panel = fig.add_axes([0.145 + 0.275 * j, 0.237, 0.244, 0.48])
        panel.set_title(labels[j], loc="left", pad=10, fontsize=12.8, weight="bold")
        panel.set(xlim=(-2.25, 22.5), ylim=(-0.44, 3.44))
        panel.axvspan(-2.25, 5, color="#f3f6f7")
        panel.set_yticks(range(4), ["B    3 N", "A    3 N", "B    2 N", "A    2 N"] if not j else [])
        panel.set_xticks([0, 5, 10, 15, 20])
        panel.axvline(0, c=SLATE, lw=0.9)
        panel.axvline(5, c=GOLD, lw=1.3, ls=(0, (4, 3)))
        panel.grid(axis="y")
        z = d[(d.left == left) & (d.right == right)]
        for i, (slot, goal) in enumerate(groups):
            sub = z[(z.slot == slot) & (z.goal_N == goal)].sort_values("cycle")
            col = BLUE if goal == 2 else TEAL
            for r in sub.itertuples():
                y = 3 - i + 0.15 * (r.cycle - 2)
                panel.scatter(
                    100 * r.band,
                    y,
                    s=53,
                    zorder=3,
                    ec=col,
                    fc=col if r.block not in (1, 4) else "white",
                    lw=1.5,
                )
        panel.set_xlabel("带内差值（百分点）", loc="right")
        panel.text(
            0.01,
            1.14,
            f"平均 {z.band.mean() * 100:+.2f}",
            fontsize=13,
            weight="bold",
            color=TEAL,
            transform=panel.transAxes,
        )
    fig.text(
        0.145,
        0.106,
        "空心点代表过程版本有变化的 B 首轮区组。每格三次重复，点的纵向偏移只为帮助辨读。",
        color=SLATE,
        fontsize=10.6,
    )
    foot(
        fig,
        "预设的主比较按全部尝试计。组内出现未通过或停止时，保留真实可计分时长。各次均在同两件实物上进行。",
    )
    finish(fig, out, "paired_bands")


def drop_detail(root, tables, out):
    """Localize the measured force change and subsequent contact coordinates."""
    visits = pd.read_csv(tables / "fixed_position_attempts.csv")
    fig = sheet(
        "18     单次异常与随后变化",
        "B 在一次 3 N 加载中突降 2.75 N，随后触点也发生变化",
        "上图为同一种自适应 I-P 在 B 上第一次与第二次 3 N 加载。下图按真实执行次序排列，未把两次之间的变化归因于控制器。",
        8.6,
    )
    top = fig.add_axes([0.085, 0.548, 0.528, 0.235])
    setup(top, "三秒主窗   ·   双指均力", (-0.02, 3.02), (0, 3.8))
    top.axhspan(2.75, 3.25, color=BAND)
    top.axhline(3, color=SLATE, lw=0.9, ls="--")
    top.set_xlabel("时间（s）", loc="right", labelpad=-1)
    top.set_ylabel("双指均力（N）")
    for key, col in [("V25", BLUE), ("V13", CORAL)]:
        row = visits.loc[visits.station == key].iloc[0]
        x = grip(field_path(root, row))
        top.plot(x.t, x["mean"], color=col, lw=1.65, label=key + f"   {row.band:.2%}")
    top.legend(loc="lower right")
    top.axvspan(0.66, 0.765, color=CORAL, alpha=0.075)
    side = fig.add_axes([0.687, 0.548, 0.263, 0.235])
    setup(side, "V13   ·   约 18 ms 内的变化", (0.655, 0.77), (0, 3.75))
    sub = x[x.t.between(0.65, 0.78)]
    side.axvspan(row.dip_begin_ms / 1000, row.dip_end_ms / 1000, color=CORAL, alpha=0.13)
    for key, col, title in [("left", GOLD, "左"), ("right", BLUE, "右")]:
        side.plot(sub.t, sub[key], color=col, lw=1.3, marker="o", ms=3, label=title)
    side.set_xlabel("时间（s）", loc="right", labelpad=-1)
    side.set_ylabel("单指力（N）")
    side.set_xticks([0.66, 0.69, 0.72, 0.75])
    side.legend(loc="upper right", ncol=2, fontsize=9, handlelength=0.8, columnspacing=1.0)
    b = visits[visits.slot == "B"]
    p = fig.add_axes([0.085, 0.162, 0.865, 0.237])
    setup(p, "B 逐次首触夹角   ·   由同一抓相邻实角在力样本时刻插值", (0.4, 24.6), (-247.7, -237.0))
    p.axvspan(4.6, 5.4, color=CORAL, alpha=0.09)
    p.axvline(6.5, lw=1.15, c=GOLD, ls="--")
    p.plot(b.ordinal, b.touch_interpolated_deg, c=SLATE, lw=1.2, zorder=2)
    p.scatter(
        b.ordinal,
        b.touch_interpolated_deg,
        c=[
            CORAL if k == "V13" else BLUE if g == 2 else TEAL
            for k, g in zip(b.station, b.target_N, strict=True)
        ],
        s=36,
        zorder=3,
    )
    p.annotate(
        "V13 掉力",
        (5, -244.62),
        (3.12, -242.9),
        color=CORAL,
        arrowprops={"arrowstyle": "->", "color": CORAL},
        fontsize=10,
    )
    p.text(6.7, -246.3, "V14 后人工复位", color=GOLD, fontsize=10.5)
    p.text(24.42, -246.3, "蓝色 2 N      绿色 3 N", color=SLATE, ha="right", fontsize=10.5)
    p.set_ylabel("首触夹角（°）")
    p.set_xticks(b.ordinal, b.station, fontsize=9)
    foot(
        fig,
        "V13 的 3.106 → 0.355 N 出现在主窗 692.5–710.1 ms。现场未报告明显异常。接触变化、材料变形和滑动仍缺少可区分的观测。",
    )
    finish(fig, out, "repeated_loading")


def early_late(tables, out):
    """Contrast early and late measured errors with actual command travel."""
    v = pd.read_csv(tables / "field_endpoints.csv")
    fig = sheet(
        "19     起步与保力",
        "History 的末秒误差较小，Summary 的末秒表现未超过自适应组",
        "每组按 12 次实物记录等权。每个时间段按原生双指均力计算绝对误差，分母只含有效观测时长。各面板横轴范围不同。",
        7.2,
    )
    labels = ["固定 I-P", "自适应 I-P", "Summary", "History"]
    rank = ["fixed", "adaptive", "MLP-Summary", "MLP-History"]
    for j, (key, title, xmax) in enumerate(
        [
            ("mean_early_N", "前 600 ms", 0.95),
            ("mean_late_N", "最后 1 秒", 0.084),
            ("mean_ref_deg", "三秒内累计反馈参考行程", 15.7),
        ]
    ):
        p = fig.add_axes([0.163 + 0.274 * j, 0.262, 0.224, 0.437])
        setup(p, title, (0, xmax), (-0.6, 3.6))
        p.grid(False)
        p.grid(axis="x")
        for i, m in enumerate(rank):
            value = v.loc[(v.scope == "all") & (v.method == m), key].iloc[0]
            p.barh(3 - i, value, height=0.38, color=GOLD if m == "adaptive" else COLOR[m])
            p.text(
                value + xmax * 0.035,
                3 - i,
                format(value, ".3f" if j != 2 else ".2f"),
                va="center",
                color=INK,
                fontsize=11,
                weight="bold",
            )
        p.set_xlabel("MAE（N）" if j != 2 else "行程（°）", loc="right")
        p.set_yticks(range(4), labels[::-1] if not j else [])
    fig.text(
        0.163,
        0.128,
        "控制参考的累计变化不等于夹爪实测行程。History 实测累计行程平均 4.69°，Summary 5.17°，自适应 I-P 4.95°。",
        fontsize=10.5,
        color=SLATE,
    )
    foot(fig, "三秒全窗带内时间为预设主效应。分段误差和累计行程用于分析差异来源，不能据此选择性替换主指标。")
    finish(fig, out, "early_late")


def terminal(root, tables, out):
    """Locate the unsubmitted edge decision and all three actual wake-up rechecks."""
    rows = pd.read_csv(tables / "fixed_position_attempts.csv")
    fig = sheet(
        "20     收尾时序与停机核对",
        "最后一拍留给监测后，三次真实唤醒不再进入位置写入",
        "同一时间基准，0 为三秒评分截止。V14 从等待返回后未重查余量。修复在实际入拍时复核 5 ms，同时保留原来的计划时检查。",
        7.4,
    )
    p = fig.add_axes([0.147, 0.497, 0.693, 0.249])
    p.axvspan(-5, 0, color=BAND)
    p.axvline(0, c=CORAL, lw=1.3)
    p.axvline(-5, c=TEAL, lw=1.1, ls="--")
    keys = ["V14", "V41", "V42", "V45"]
    p.grid(axis="y")
    p.set(xlim=(-6.5, 1.05), ylim=(-0.42, 3.44), xlabel="相对截止时刻（ms）")
    p.set_yticks(range(4), [f"{k}    修复后" if k != "V14" else "V14    修复前" for k in keys][::-1])
    for j, key in enumerate(keys):
        rec = rows[rows.station == key].iloc[0]
        f = field_path(root, rec) / "physical-01/trace/control.jsonl"
        items = [json.loads(line) for line in f.read_bytes().splitlines()]
        end = int(rec.primary_start_ns) + 3_000_000_000
        color = CORAL if not j else TEAL
        if not j:
            tick = next(q for q in items if "read-only deadline expired" in str(q.get("failure_reason")))
            start = (tick["tick_start_ns"] - end) / 1e6
            entered = (tick["adapter_call_ns"] - end) / 1e6
            finished = (tick["adapter_return_ns"] - end) / 1e6
            p.plot([start, entered], [3, 3], lw=2.5, c=GOLD)
            p.plot([entered, finished], [3, 3], lw=3.5, c=color)
            p.text(-3.25, 3.13, "末拍读回超时", fontsize=10.4, c=CORAL)
            p.scatter([finished], [3], marker="x", color=CORAL, s=65, zorder=5)
        else:
            watch = next(q["fv04_terminal_watch"] for q in items if q.get("fv04_terminal_watch"))
            start = (watch["scheduled_ns"] - end) / 1e6
            p.plot([start, 0], [3 - j, 3 - j], lw=2.8, c=color)
        p.scatter([start], [3 - j], s=47, color=color, zorder=4)
        p.text(-5.25, 3 - j, f"{start:.4f}", ha="right", fontsize=10.3, va="center", c=INK)
        p.text(
            1.02,
            (3.42 - j) / 3.86,
            "未提交" if not j else "只监测",
            transform=p.transAxes,
            fontsize=11.3,
            va="center",
            c=color,
            weight="bold",
        )
    for x, title, detail in [
        (
            0.077,
            "V14    计分仍失败",
            "148 条合格提交。最后一拍产生预测，\n未发出新位置。停后仍有约 2.84 N，\n现场随后人工卸载。",
        ),
        (
            0.401,
            "V41、V42、V45    新分支",
            "实际唤醒后只余约 4.68 至 5.00 ms。\n停止前继续监测力和状态。三次均完成\n独立回位核验。",
        ),
        (
            0.727,
            "其余 44 次    原路径",
            "原计划阶段已决定收尾，\n无法用来检验新增分支。\n没有对 V14 做补抓。",
        ),
    ]:
        fig.text(x, 0.318, title, fontsize=12.2, color=INK, weight="bold")
        fig.text(x, 0.273, detail, va="top", fontsize=10.7, color=SLATE, linespacing=1.52)
    foot(
        fig,
        "V14 只读适配器返回在截止后约 0.81 ms。三次后续实测验证了监测路径被采用，无法推断假如没有修复是否一定会超时。",
    )
    finish(fig, out, "actual_timing")


def main():
    """Render from original local measurements and the reviewed derived tables."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    theme()
    bottles(a.root, a.out)
    manual(a.root, a.tables, a.out)
    tradeoff(a.tables, a.out)
    physical_cells(a.root, a.tables, a.out)
    paired(a.tables, a.out)
    drop_detail(a.root, a.tables, a.out)
    early_late(a.tables, a.out)
    terminal(a.root, a.tables, a.out)


if __name__ == "__main__":
    main()
