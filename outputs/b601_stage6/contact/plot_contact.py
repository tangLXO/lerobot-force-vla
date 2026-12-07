"""Plot run-level measured contact response and support for closed-loop identification."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
COLORS = {"bottle": "#22656d", "plush": "#bd652d"}
NAMES = {"bottle": "瓶", "plush": "玩偶"}
PHASES = ["contact_to_air", "confirmed_air", "air_to_release"]
PH_CN = ["接管至腾空", "确认腾空", "腾空结束至松手"]
plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
        "axes.labelcolor": "#303136",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)


def panel(ax, letter, title):
    ax.set_title(letter + "   " + title, loc="left", pad=8, fontsize=11)
    ax.grid(axis="y", color="#dfe2e0", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def export(fig, stem):
    fig.savefig(HERE / (stem + ".png"), dpi=180, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    fig.savefig(HERE / (stem + ".pdf"), bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)


def loading(summary, points, sync):
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 8.7), layout="constrained", gridspec_kw={"height_ratios": [1, 1.24]}
    )
    for gain, letter, ax in zip(("A", "B"), ("a", "b"), axes[0], strict=True):
        panel(ax, letter, f"5 N，同一增益 {gain} 的独立抓取")
        chosen = summary[(summary.primary_4combo) & (summary.gain == gain)]
        for row in chosen.itertuples():
            p = points[points.run == row.run].set_index("threshold_N")
            first, last = p.loc[0.5], p.loc[4.0]
            data = sync[
                (sync.run == row.run)
                & (sync.feedback_receive_ns >= first.onset_time_ns)
                & (sync.feedback_receive_ns <= last.onset_time_ns)
            ]
            at_lo = (
                sync[(sync.run == row.run) & (sync.feedback_receive_ns <= first.onset_time_ns)]
                .iloc[-1]
                .q_measured_deg
            )
            span = last.closure_at_onset_deg - first.closure_at_onset_deg
            color = COLORS[row.object]
            ax.plot(data.q_measured_deg - at_lo, data.force_N_at_feedback, color=color, lw=1.6)
            ax.scatter(
                [0, span],
                [first.observed_force_at_onset_N, last.observed_force_at_onset_N],
                s=24,
                c=color,
                zorder=4,
            )
            ax.annotate(
                f"{NAMES[row.object]} {span:.1f}°",
                (span, last.observed_force_at_onset_N),
                xytext=(3, 5),
                textcoords="offset points",
                color=color,
                fontsize=8,
            )
        ax.set(
            xlim=(-2, 68),
            ylim=(0, 4.8),
            xlabel="自 0.5 N 起始点起的实测闭合角（°）",
            ylabel="原生双指均力（N）",
        )
    ax = axes[1, 0]
    panel(ax, "c", "十条录像中的 0.5 → 4 N 行程")
    ordered = summary.sort_values(["object", "gain", "target_N", "run"]).reset_index(drop=True)
    for y, row in ordered.iterrows():
        col = COLORS[row.object]
        x = row["0.5_to_4_measured_travel_deg"]
        if np.isfinite(x):
            ax.hlines(y, 0, x, color=col, lw=1.5, alpha=0.65)
            ax.scatter(x, y, color=col, s=24)
            ax.text(x + 1.1, y, f"{x:.1f}", va="center", fontsize=8, color=col)
        else:
            ax.text(1, y, "未持续达到 4 N", va="center", fontsize=8, color="#737777")
    ax.set_yticks(
        range(len(ordered)),
        [f"{r.run} · {NAMES[r.object]} · {r.gain} · {r.target_N:g}N" for r in ordered.itertuples()],
        fontsize=8,
    )
    ax.set(xlim=(0, 69), ylim=(len(ordered) - 0.5, -0.5), xlabel="实测夹爪角行程（°）")
    ax = axes[1, 1]
    panel(ax, "d", "各力带中可估计斜率的接触窗")
    coverage = pd.read_csv(HERE / "slope_coverage.csv")
    by = (
        coverage[(coverage.scheme == "phase_band") & (coverage.phase.isin(PHASES))]
        .groupby("force_band_N")
        .sum(numeric_only=True)
    )
    bands = ["<0.5", "0.5-2", "2-4", "4-6", ">=6"]
    lab = ["<0.5", "0.5–2", "2–4", "4–6", "≥6"]
    eligible = by.loc[bands].eligible_windows.to_numpy()
    total = by.loc[bands].candidate_windows.to_numpy()
    ax.barh(range(5), total, color="#dee3e3", label="全部连续 10 拍窗")
    ax.barh(range(5), eligible, color="#446c81", label="通过实际位置激励条件")
    for y, (n, m) in enumerate(zip(eligible, total, strict=True)):
        ax.text(m + 2, y, f"{n}/{m}", va="center", fontsize=8)
    ax.set(
        yticks=range(5),
        yticklabels=lab,
        xlim=(0, 168),
        ylim=(4.7, -0.7),
        xlabel="不重叠窗口数",
        ylabel="双指均力范围（N）",
    )
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    export(fig, "loading_and_coverage")


def diagnostics(summary):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), layout="constrained")
    rng = np.random.default_rng(417)
    ax = axes[0, 0]
    panel(ax, "a", "局部力—实际角斜率含负值")
    slopes = pd.read_csv(HERE / "slopes.csv")
    rows = slopes[(slopes.scheme == "phase") & (slopes.eligible_primary == 1)]
    for j, ph in enumerate(PHASES):
        g = rows[rows.phase == ph]
        for obj, s in g.groupby("object"):
            y = s.slope_N_per_deg.to_numpy()
            ax.scatter(
                j + rng.uniform(-0.17, 0.17, size=len(y)),
                y,
                c=COLORS[obj],
                s=19,
                alpha=0.72,
                edgecolors="none",
            )
        ax.hlines(g.slope_N_per_deg.median(), j - 0.23, j + 0.23, color="#202623", lw=2)
    ax.axhline(0, lw=0.8, color="#899393")
    ax.set(
        xticks=range(3),
        xticklabels=[
            f"{name}\n{(rows.phase == phase).sum()} 窗" for name, phase in zip(PH_CN, PHASES, strict=True)
        ],
        ylabel="双指均力 / 电机实际闭合角（N/°）",
    )
    handles = [Line2D([], [], color=c, marker="o", ls="", label=NAMES[o]) for o, c in COLORS.items()]
    ax.legend(handles=handles, frameon=False, loc="upper right", fontsize=8)
    ax = axes[0, 1]
    panel(ax, "b", "实测角变化与力变化的相关峰")
    peaks = pd.read_csv(HERE / "lag_peaks.csv")
    a = peaks[(peaks.scope == "whole_hold") & (peaks.pair == "q_to_f") & (peaks.diff_ms == 20)].set_index(
        "run"
    )
    b = peaks[(peaks.scope == "whole_hold") & (peaks.pair == "q_to_f") & (peaks.diff_ms == 60)].set_index(
        "run"
    )
    for i, row in enumerate(summary.itertuples()):
        one, two = a.loc[row.run], b.loc[row.run]
        ax.plot(
            [one.near_peak_min_ms, one.near_peak_max_ms],
            [i, i],
            color="#abb5b3",
            lw=2.7,
            solid_capstyle="round",
        )
        ax.scatter(
            one.lag_peak_ms,
            i - 0.09,
            marker="o",
            s=23,
            facecolor=COLORS[row.object] if one.r_peak >= 0.3 else "white",
            edgecolor=COLORS[row.object],
            zorder=3,
        )
        ax.scatter(two.lag_peak_ms, i + 0.1, marker="x", s=23, color=COLORS[row.object], zorder=3)
    ax.axvline(0, color="#929b99", lw=0.7, ls="--")
    ax.set(
        xlim=(-175, 175),
        xticks=[-160, -80, 0, 80, 160],
        ylim=(len(summary) - 0.4, -0.6),
        xlabel="力相对实测角的平移（ms），正值表示力在后",
    )
    ax.set_yticks(range(len(summary)), summary.run, fontsize=7)
    ax.text(
        0.01,
        -0.21,
        "圆：20 ms 差分；叉：60 ms 差分。灰线：距最大相关 ≤0.05 的滞后范围。",
        transform=ax.transAxes,
        fontsize=8,
    )
    ax = axes[1, 0]
    panel(ax, "c", "越接近固定姿态，可用区段越少")
    rel = pd.read_csv(HERE / "relaxation.csv")
    rel = rel[(rel.tol_deg == 0.25) & (rel.duration_min_s == 0.5)]
    kinds = ["measured", "measured_and_command", "measured_command_arm"]
    labels = []
    for i, key in enumerate(kinds):
        g = rel[rel.criterion == key]
        for obj, part in g.groupby("object"):
            y = part.force_change_N
            ax.scatter(
                i + rng.uniform(-0.13, 0.13, len(y)),
                y,
                color=COLORS[obj],
                s=21,
                alpha=0.75,
                edgecolors="none",
            )
        ax.hlines(g.force_change_N.median(), i - 0.18, i + 0.18, color="#222c28", lw=2)
        labels.append(f"{['实测角', '+ 提交角', '+ 六轴姿态'][i]}\n{len(g)} 段 / {g.run.nunique()} 条")
    ax.axhline(0, color="#929b99", lw=0.7)
    ax.set(xticks=range(3), xticklabels=labels, ylabel="末端 − 起始端 100 ms 的力中位数（N）")
    ax = axes[1, 1]
    panel(ax, "d", "持续接管与确认腾空的带内时间")
    for y, row in enumerate(summary.itertuples()):
        col = COLORS[row.object]
        ax.hlines(y, row.hold_time_in_band_pct, row.air_time_in_band_pct, color=col, alpha=0.4)
        ax.scatter(row.hold_time_in_band_pct, y, s=23, facecolors="white", edgecolors=col)
        ax.scatter(row.air_time_in_band_pct, y, s=22, c=col)
    ax.set(xlim=(-4, 104), ylim=(len(summary) - 0.4, -0.6), xlabel="原生均力在目标 ±0.5 N 内的时间占比（%）")
    ax.set_yticks(range(len(summary)), summary.run, fontsize=7)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", mfc="white", mec="#48686c", ls="", label="接管全段"),
            Line2D([], [], marker="o", color="#48686c", ls="", label="确认腾空"),
        ],
        frameon=False,
        loc="lower left",
        fontsize=8,
    )
    export(fig, "dynamics_identifiability")


if __name__ == "__main__":
    summary = pd.read_csv(HERE / "run_summary.csv")
    loading(
        summary, pd.read_csv(HERE / "force_landmarks.csv"), pd.read_csv(HERE / "synchronized_gripper.csv.gz")
    )
    diagnostics(summary)
