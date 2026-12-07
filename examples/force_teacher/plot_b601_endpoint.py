"""Plot nominal tool paths of Teacher, frozen and trained six-axis commands on two recorded carries."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from score_b601_arm_plan import fk, load_end_chain


def arm_traces(path, steps):
    with np.load(path, allow_pickle=False) as z:
        select = (z["frame"] % 50) == 0
        valid = z["valid"][select].astype(bool)
        frames = z["frame"][select, None] + np.arange(50)
        return frames[valid], z["target"][select][valid], z[f"pred_{steps}"][select][valid]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["old", "model", "urdf", "annotations", "data", "output"]:
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--steps", type=int, choices=[2, 10], required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    chain = load_end_chain(args.urdf)
    with args.annotations.open(encoding="utf-8-sig", newline="") as stream:
        held = [r for r in csv.DictReader(stream) if r["split"] == "held_out"]
    assert len(held) == 2
    if Path("C:/Windows/Fonts/msyh.ttc").exists():
        font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams.update(
        {"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.7), sharex="col", layout="constrained")
    colors = ["#242E38", "#AD7654", "#146987"]
    labels = ["Teacher 指令", "冻结 π0", args.label]
    for col, a in enumerate(held):
        uid = a["run"]
        frames, teacher, old = arm_traces(args.old / f"held_{uid}.npz", args.steps)
        frames2, teacher2, new = arm_traces(args.model / f"held_{uid}.npz", args.steps)
        np.testing.assert_array_equal(frames, frames2)
        np.testing.assert_array_equal(teacher, teacher2)
        contact, release, stable = (
            int(a[key]) for key in ["teacher_hold_on", "teacher_effective_open", "stable_start"]
        )
        show = (frames >= contact - 20) & (frames <= release + 15)
        t = (frames[show] - contact) / 50
        tool = [fk(q[show], chain)[0] * 1000 for q in (teacher, old, new)]
        start_z = tool[0][t == 0, 2].item()
        for j, xyz in enumerate(tool):
            # Break model lines at each new independently inferred chunk.
            segments = (
                np.split(np.arange(len(t)), np.flatnonzero(np.diff(frames[show] // 50)) + 1)
                if j
                else [np.arange(len(t))]
            )
            for s in segments:
                axes[0, col].plot(t[s], xyz[s, 2] - start_z, color=colors[j], lw=1.65)
                if j:
                    axes[1, col].plot(
                        t[s], np.linalg.norm(xyz[s] - tool[0][s], axis=1), color=colors[j], lw=1.5
                    )
        meta_path = args.data / a["root"] / "meta/teacher_episodes" / (a["episode_uid"] + ".json")
        obj = json.loads(meta_path.read_bytes())["config"]["object_id"]
        axes[0, col].set_title(
            {"red_cap_bottle": "红盖瓶", "small_plush_toy": "软玩偶"}.get(obj, obj), loc="left"
        )
        for ax in axes[:, col]:
            ax.grid(axis="y", color="#E6E9EB", linewidth=0.6)
            ax.axvspan(
                (int(a["air_start"]) - contact) / 50,
                (int(a["air_stop_exclusive"]) - contact) / 50,
                color="#E7F1F3",
                zorder=-2,
            )
            ax.axvline((stable - contact) / 50, linewidth=1, color="#64727F", linestyle=":")
            ax.margins(x=0)
        axes[1, col].set_ylim(bottom=0)
        axes[1, col].set_xlabel("相对示范接触的时间（秒）")
    axes[0, 0].set_ylabel("末端高度变化（mm）")
    axes[1, 0].set_ylabel("距示范末端位置（mm）")
    fig.legend(
        [Line2D([0], [0], color=c, lw=2) for c in colors],
        labels,
        ncols=3,
        loc="outside upper center",
        frameon=False,
    )
    fig.supxlabel(
        f"名义运动学重建，{args.steps} 步去噪。浅色区为确认悬空，虚线为最早确认放稳。每件物体各一次开发抓放。",
        fontsize=8,
        color="#46535D",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in [".png", ".pdf"]:
        fig.savefig(args.output.with_suffix(extension), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
