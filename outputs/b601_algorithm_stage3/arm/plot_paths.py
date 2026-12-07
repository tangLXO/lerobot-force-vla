"""Nominal end-link trajectory from archived source-clock plans, on the common 50-slot grid."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "examples/force_teacher"))
from score_b601_arm_plan import load_end_chain, fk


def main():
    chain = load_end_chain(HERE / "B601-DM.urdf")
    family = FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name()
    from matplotlib import font_manager
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family": family, "font.size": 10, "axes.unicode_minus": False,
                         "axes.spines.right": False, "axes.spines.top": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4), constrained_layout=True)
    variants = [("frozen_v100", "冻结原版 · 十步", "10", "#b38d64"),
                ("all_expert_abs", "扩大专家，绝对角 · 两步", "2", "#745d9a"),
                ("all_expert_rel", "扩大专家，源观察相对角 · 两步", "2", "#009686")]
    for row, (uid, label) in enumerate([("7816e7b8", "红盖瓶"), ("9d6d8602", "玩偶")]):
        traces = []
        for variant, name, steps, color in variants:
            with np.load(HERE / variant / f"held_{uid}.npz") as record:
                grid = record["frame"] % 50 == 0
                mask = record["valid"][grid]
                y = record["target"][grid][mask]
                pred = record["pred_" + steps][grid][mask]
                if not traces:
                    traces.append(("Teacher 提交", "#222d3d", y, 2.2))
                traces.append((name, color, pred, 1.2))
        for name, color, joints, width in traces:
            xyz, _ = fk(joints, chain)
            time = np.arange(len(xyz)) / 50
            axes[row, 0].plot(time, xyz[:, 2] * 1000, color=color, lw=width, label=name)
            axes[row, 1].plot(time, joints[:, 2], color=color, lw=width)
        axes[row, 0].set(ylabel="名义末端高度 (mm)", title=label + " · 末端轨迹")
        axes[row, 1].set(ylabel="关节目标 (°)", title=label + " · 肘屈伸")
        for ax in axes[row]:
            ax.grid(axis="y", alpha=0.18)
            ax.set_xlabel("录像时间 (s)")
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc="outside upper center", frameon=False)
    fig.savefig(HERE / "held_trajectory.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
