"""Display the complete Teacher and model mode traces on a common event-relative time axis."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker

ROOT = Path(__file__).resolve().parent


def draw_track(ax, level, boundary, spans, color):
    height = (level - 0.24, 0.48)
    ax.broken_barh(
        [(boundary[0], boundary[-1] - boundary[0])],
        height,
        facecolors="#e8edf0",
        edgecolors="none",
    )
    ax.broken_barh(spans, height, facecolors=color, edgecolors="none")


def draw():
    data = json.loads((ROOT / "scores.json").read_text(encoding="utf-8"))
    with (ROOT / "timelines.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    chinese_font = Path("C:/Windows/Fonts/msyh.ttc")
    if chinese_font.exists():
        font_manager.fontManager.addfont(str(chinese_font))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(chinese_font)
        ).get_name()
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC", "sans-serif"]
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(9.0, 5.15), sharex="col", gridspec_kw={"width_ratios": [2.05, 1]}
    )
    fig.subplots_adjust(
        left=0.12, right=0.965, bottom=0.16, top=0.73, hspace=0.55, wspace=0.18
    )
    fig.text(
        0.055,
        0.945,
        "示范和两个模型各在什么时候松手",
        fontsize=15,
        weight="bold",
        color="#18293c",
        ha="left",
    )
    fig.text(
        0.055,
        0.88,
        "有色带表示保力，浅灰表示跟随。虚线是示范松手的那一帧。",
        fontsize=9.5,
        color="#465667",
    )
    colors = ("#394c5e", "#7090b2", "#247e7a")
    all_limits = []
    for column, title in enumerate(("整段录像", "松手前后放大")):
        fig.text(
            axes[0, column].get_position().x0,
            0.803,
            title,
            fontsize=10,
            weight="bold",
            color="#475d73",
        )
    for panels, (uid, rec) in zip(axes, data["held_out"].items(), strict=True):
        run = [r for r in rows if r["run_uid"] == uid]
        t = np.array([float(r["recorded_t_s"]) for r in run])
        exit_frame = rec["arms"]["old"]["teacher_exit"]
        t = t - t[exit_frame]
        boundary = np.r_[t, t[-1] + np.median(np.diff(t))]
        all_limits.append((boundary[0], boundary[-1]))
        for level, key, color in zip(
            (2, 1, 0), ("teacher_hold", "old_hold", "new_hold"), colors, strict=True
        ):
            p = np.array([int(r[key]) for r in run], dtype=bool)
            edges = np.diff(np.r_[False, p, False].astype(int))
            starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            spans = [
                (boundary[a], boundary[b] - boundary[a])
                for a, b in zip(starts, stops, strict=True)
            ]
            for ax in panels:
                draw_track(ax, level, boundary, spans, color)
        for ax in panels:
            ax.axvline(
                0, color="#333d47", linewidth=1.1, linestyle=(0, (3, 2)), zorder=4
            )
            ax.set_ylim(-0.5, 2.5)
            ax.tick_params(axis="y", length=0, pad=9)
            ax.tick_params(axis="x", color="#a2a9ad", labelsize=9, length=3)
            ax.spines["bottom"].set_color("#c2cacd")
        panels[0].set_title(
            rec["object"],
            loc="left",
            fontsize=11,
            weight="bold",
            pad=2,
            color="#243b4d",
        )
        panels[0].set_yticks([2, 1, 0], ["示范", "旧抽法", "新抽法"])
        panels[1].set_yticks([])
    axes[-1, 0].set_xlim(
        min(a for a, _ in all_limits) - 0.25, max(b for _, b in all_limits) + 0.25
    )
    axes[-1, 0].xaxis.set_major_locator(ticker.MultipleLocator(5))
    axes[-1, 1].set_xlim(-1, 1)
    axes[-1, 1].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
    fig.text(0.54, 0.045, "相对示范松手的时间（秒）", ha="center", fontsize=10)
    fig.savefig(ROOT / "release_timeline.png", dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
