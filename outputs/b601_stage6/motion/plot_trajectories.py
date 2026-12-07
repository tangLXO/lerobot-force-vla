"""Draw each recorded six-axis maneuver at its real clock time, splitting predictions at replans."""

import csv
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

HERE = Path(__file__).resolve().parent
PAIR = HERE.parents[2] / "outputs/b601_stage5_paired500"


AXES_ZH = ("肩水平", "肩抬升", "肘屈伸", "腕屈伸", "腕偏航", "腕滚转")
PHASE_ZH = {"lift": "抬升", "transport": "搬运", "descent": "可见下降", "placement_adjust": "放置前对齐"}
COLOR = {"teacher": "#232e36", "observed": "#697d99", "A6": "#047979", "A7": "#c36732"}


def render(uid, name, meta, labels, rows, n, pdf):
    """Visually distinguish measured feedback, Teacher command and two block-wise predictions."""
    phases = meta["visual_phases"]
    chosen = [(p, b) for p, b in phases.items() if p in PHASE_ZH]
    assert len(chosen) == 3
    fig, axes = plt.subplots(6, 3, figsize=(11.75, 12.2), squeeze=False)
    fig.subplots_adjust(left=0.086, right=0.985, top=0.88, bottom=0.09, hspace=0.38, wspace=0.26)
    fig.text(
        0.046, 0.971, f"{name}抓放中的六轴关节轨迹", fontsize=21, weight="bold", color="#1e2c33", va="top"
    )
    fig.text(
        0.046,
        0.933,
        f"同一源观察  ·  A6 与 A7 均为 500 次更新、{n} 步去噪  ·  原决策锚点时钟",
        fontsize=11,
        color="#526269",
    )
    legend = [
        Line2D([], [], color=COLOR["teacher"], lw=2.1, label="Teacher 提交"),
        Line2D([], [], color=COLOR["observed"], lw=1.65, ls="-.", label="录像实测关节"),
        Line2D([], [], color=COLOR["A6"], lw=1.7, label="A6 预测"),
        Line2D([], [], color=COLOR["A7"], lw=1.8, ls=(0, (4, 2)), label="A7 预测"),
        Line2D([], [], color="#8a8f94", lw=1, ls=":", label="新块源观察"),
    ]
    fig.legend(
        handles=legend,
        ncol=5,
        loc="center right",
        bbox_to_anchor=(0.986, 0.925),
        fontsize=9,
        frameon=False,
        columnspacing=1.02,
        handlelength=2.0,
    )
    for col, (phase, (begin, end)) in enumerate(chosen):
        ix = np.arange(begin, end)
        source_frame = (ix // 50) * 50
        switches = np.r_[0, np.flatnonzero(np.diff(source_frame) > 0) + 1, len(ix)]
        for j in range(6):
            subset = [r for r in rows if r["phase"] == phase and r["axis"] == labels[j]]
            assert [int(r["frame"]) for r in subset] == ix.tolist()
            t = np.array([float(r["time_s_from_first_anchor"]) for r in subset])
            ax = axes[j, col]
            ax.plot(
                t,
                [float(r["teacher_submitted_deg"]) for r in subset],
                color=COLOR["teacher"],
                lw=2.2,
                zorder=3,
            )
            ax.plot(
                t,
                [float(r["recorded_feedback_deg"]) for r in subset],
                color=COLOR["observed"],
                lw=1.6,
                ls="-.",
                zorder=2.8,
            )
            for arm, ls in (("A6", "-"), ("A7", (0, (4, 2)))):
                vals = np.array([float(r[f"{arm}_500_{n}step_deg"]) for r in subset])
                for start, stop in zip(switches[:-1], switches[1:], strict=True):
                    ax.plot(
                        t[start:stop],
                        vals[start:stop],
                        color=COLOR[arm],
                        ls=ls,
                        lw=1.65 if arm == "A6" else 1.9,
                        marker="o" if stop - start < 2 else None,
                        ms=2.4,
                        zorder=4 if arm == "A6" else 4.5,
                    )
            for k in switches[1:-1]:
                ax.axvline(t[k], color="#92989b", ls=":", lw=0.9, zorder=1)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            formatter = ScalarFormatter(useOffset=False)
            ax.yaxis.set_major_formatter(formatter)
            ax.grid(axis="y", color="#dce3e4", lw=0.6)
            ax.set_axisbelow(True)
            ax.set_xlim(t[0] - 0.008, t[-1] + 0.008)
            ax.tick_params(labelsize=8, length=3, color="#88979d")
            if col == 0:
                ax.set_ylabel(AXES_ZH[j] + "  (°)", fontsize=10)
            if j == 0:
                ax.set_title(f"{PHASE_ZH[phase]}     {begin}–{end - 1} 帧", fontsize=12, weight="bold", pad=9)
            if j == 5:
                ax.set_xlabel("距录像起点 (s)", fontsize=9)
    footer = (
        "玩偶支撑面受遮挡。第三列为可见的最后对齐，未标出独立下降或触台事件。"
        if "placement_adjust" in phases
        else "第三列为双摄可见下降；原标注无法确定表面初次承担载荷的准确一帧。"
    )
    fig.text(0.047, 0.046, footer, fontsize=10, color="#44565f")
    fig.text(
        0.047,
        0.024,
        "每列来自同一条既录示范。纵轴按关节和阶段缩放；预测线在换块处断开，实测角来自原录像。",
        fontsize=9,
        color="#526269",
    )
    pdf.savefig(fig)
    fig.savefig(HERE / f"{uid[:8]}_{n}step.png", dpi=150)
    plt.close(fig)


def main():
    """Write each object's editable two-page PDF, physical source table and per-page previews."""
    fonts = set(font_manager.fontManager.get_font_names())
    family = next((x for x in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if x in fonts), None)
    if family is None:
        raise RuntimeError("A Chinese-capable font is required for these phase labels")
    mpl.rcParams.update(
        {
            "font.family": family,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#9eacb1",
            "axes.unicode_minus": False,
        }
    )
    protocol = json.loads((PAIR / "protocol.json").read_text(encoding="utf-8"))
    with (HERE / "phase_trajectory_source.csv").open(encoding="utf-8", newline="") as f:
        source_rows = list(csv.DictReader(f))
    for uid in protocol["held_out_run_uids"]:
        name = "红盖瓶" if uid.startswith("7816") else "玩偶"
        with PdfPages(HERE / f"{uid[:8]}_six_axes.pdf") as pdf:
            for n in (2, 10):
                render(
                    uid,
                    name,
                    protocol["runs"][uid],
                    protocol["arms"],
                    [r for r in source_rows if r["uid"] == uid],
                    n,
                    pdf,
                )
    print("2 objects, two PDF pages each and 4 PNG previews,", len(source_rows), "physical source rows")


if __name__ == "__main__":
    main()
