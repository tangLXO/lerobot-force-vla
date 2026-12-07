"""Draw observed release events and the full-horizon airborne forecast for both recorded tests."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT.parent / "pi0-b601-release-sampling-20261201"
COLORS = ["#23647A", "#B04B26"]
CJK = [
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
]


def main():
    font = next(path for path in CJK if path.exists())
    font_manager.fontManager.addfont(str(font))
    matplotlib.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=str(font)).get_name(),
            "font.size": 11,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    scores = json.loads((ROOT / "trial_scores.json").read_text(encoding="utf-8"))
    with (ROOT / "frame_predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        frame_rows = list(csv.DictReader(f))
    fig, axs = plt.subplots(
        2, 2, figsize=(12.0, 6.5), gridspec_kw={"width_ratios": [1.06, 1.2]}
    )
    fig.subplots_adjust(
        left=0.18, right=0.96, top=0.76, bottom=0.18, wspace=0.46, hspace=0.44
    )
    fig.text(
        0.04,
        0.95,
        "在半空会预告松手吗？  真正放手时能跟上吗？",
        size=19,
        weight="bold",
        color="#213541",
    )
    fig.text(
        0.041,
        0.898,
        "两条 5 N 录像逐帧重放，每种方法用相同的 8 条录像练了 512 次。",
        size=11,
        color="#465661",
    )
    axs[0, 0].set_title(
        "半空时，模型给接下来一秒排的计划", fontsize=13, pad=18, loc="left"
    )
    axs[0, 1].set_title("相对于夹爪开始松开的时刻", fontsize=13, pad=18, loc="left")
    cmap = LinearSegmentedColormap.from_list(
        "release", ["#E4EEF0", "#ECC7A8", "#BE592D"]
    )
    event_records = []
    for r, (key, episode) in enumerate(scores["episodes"].items()):
        ann = episode["annotation"]
        table = [z for z in frame_rows if z["run"] == key]
        ts = np.array([float(z["recorded_t_s"]) for z in table])
        rel = int(ann["teacher_effective_open"])
        relative_ts = ts - ts[rel]
        models = [episode["models"][k] for k in ("current", "history")]
        vals = [
            int(ann["stable_start"]),
            int(ann["leader_final_open_stroke"]),
            rel,
            models[0]["first_release_frame"],
            models[1]["first_release_frame"],
        ]
        event_records.append(
            [float(relative_ts[int(t)]) for t in vals if t is not None]
        )
        a, b = int(ann["air_start"]), int(ann["air_stop_exclusive"])
        probs = [
            np.load(CONTROL / f"mode_{key}.npz")["probabilities"][1],
            np.load(ROOT / f"history_{key}.npz")["probabilities"],
        ]
        mask = np.stack([(p[a : b - 50 + 1] < 0.5).mean(axis=0) for p in probs])
        ax = axs[r, 0]
        im = ax.imshow(
            mask,
            cmap=cmap,
            vmin=0,
            vmax=1,
            aspect="auto",
            interpolation="nearest",
            extent=(-0.01, 0.99, 1.5, -0.5),
        )
        names = []
        for i, s in enumerate(models):
            cut = s["air_whole_plan"]
            label = "只看当前" if i == 0 else "加上历史"
            names.append(
                f"{label}  {cut['incorrect_any_follow_0_to_49']}/{cut['windows']}"
            )
        ax.set_yticks([0, 1], names)
        ax.tick_params(length=0, pad=6)
        ax.axhline(0.5, color="white", lw=2)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 0.98], ["0", "0.25", "0.50", "0.75", "0.98"])
        if r == 1:
            ax.set_xlabel("从这一帧往后看（秒）", labelpad=5)
        ax.annotate(
            episode["object"],
            (-0.445, 0.5),
            xycoords="axes fraction",
            weight="bold",
            fontsize=15,
            ha="center",
            va="center",
            color="#253D48",
        )

        ax = axs[r, 1]
        labels = [
            "画面看起来放稳",
            "人开始张手",
            "夹爪开始松开",
            "只看当前喊松手",
            "加上历史喊松手",
        ]
        ax.set_yticks(range(5), labels)
        ax.set_ylim(4.55, -0.55)
        ax.tick_params(length=0, pad=6)
        for j, t in enumerate(vals):
            if t is None:
                ax.text(0.015, j, "未见有效切换", va="center", fontsize=9)
                continue
            z = relative_ts[int(t)]
            color = "#60747D" if j < 3 else COLORS[j - 3]
            ax.scatter(z, j, s=47, facecolor=color, zorder=3)
            ax.annotate(
                ("0" if j == 2 else f"{z:+.2f}") + " 秒",
                (z, j),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                fontsize=9.5,
                color=color,
            )
        ax.axvline(0, color="#9AAEB5", lw=0.9, ls="--", zorder=0)
        ax.grid(axis="y", color="#E4EAEC", lw=0.7, zorder=0)
        if r == 1:
            ax.set_xlabel("负数在夹爪松开前，正数在之后（秒）", labelpad=5)
    lower = min(min(x) for x in event_records)
    upper = max(max(x) for x in event_records)
    span = max(0.5, upper - lower)
    for ax in axs[:, 1]:
        ax.set_xlim(lower - 0.08 * span, upper + 0.34 * span)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    cax = fig.add_axes([0.18, 0.085, 0.265, 0.017])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.set_ticklabels(["全都说夹住", "一半说松手", "全都说松手"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=9)
    fig.text(
        0.55,
        0.06,
        "左侧分数表示预告过松手的位置数 / 检查的位置数。",
        fontsize=9.5,
        color="#52636B",
    )
    fig.savefig(ROOT / "release_replay.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
