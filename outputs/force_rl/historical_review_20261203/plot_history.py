"""Plot existing online training and matched frozen hardware step-downs."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path("outputs/force_rl")
OUT = BASE / "historical_review_20261203"
LIVE = BASE / "rl_frontier_20261110"
MATCH = BASE / "matched_repeat_20261110_01"
BLUE = "#2456A4"
GREEN = "#06755E"
GRAY = "#5A6372"
GOLD = "#C57017"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": "#172334", "text.color": "#172334",
                     "axes.titlesize": 12, "grid.color": "#D9E1E9", "grid.linewidth": 0.6,
                     "axes.titlelocation": "left", "svg.fonttype": "none"})


def stream(path):
    output = {}
    for key in ("t", "target", "force", "actor", "critic", "replay", "reward", "command"):
        output[key] = []
    initial = None
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            rl = row.get("rl") or {}
            if rl.get("stage") not in {"critic_warmup", "train"} or row.get("send_status") != "submitted":
                continue
            anchor = row["decision_anchor_ns"]
            initial = anchor if initial is None else initial
            learner = rl.get("learner") or {}
            reward = rl.get("reward_totals") or {}
            fields = ((anchor-initial)/1e9, row.get("force_target_effective_N"), row.get("force_mean_N"),
                      learner.get("actor_updates"), learner.get("updates"), learner.get("replay_size"),
                      reward.get("reward"), row.get("u_label_deg_s"))
            for key, value in zip(output, fields, strict=True):
                output[key].append(np.nan if value is None else value)
    return {key: np.asarray(value) for key, value in output.items()}


def render_live():
    fig, ax = plt.subplots(3, 2, figsize=(12, 7), layout="constrained",
                           gridspec_kw={"height_ratios": [1.25, 1, 0.85]})
    for column, label in enumerate(("live01", "live02")):
        path, = (LIVE / label).glob("*/run/stream/control.jsonl")
        d = stream(path)
        t = d["t"]
        ax[0, column].set_title(f"{label.upper()}  |  On-robot SAC training")
        ax[0, column].step(t, d["target"], where="post", color=GRAY, ls="--", lw=1.05, label="Target")
        ax[0, column].plot(t, d["force"], color=BLUE, lw=0.8, label="Measured mean")
        ax[0, column].set(ylim=(0, 11.65), yticks=[1, 3, 5, 10])
        counts_ax = ax[1, column]
        for key, color, name in (("critic", BLUE, "Critic updates"), ("actor", GREEN, "Actor updates"),
                                 ("replay", GOLD, "Replay rows")):
            y = d[key]
            first = y[np.isfinite(y)][0]
            counts_ax.plot(t, (y-first)/1000, color=color, lw=1.25, label=name)
        reward = d["reward"]
        ax[2, column].plot(t, (reward-reward[0])/1000, color=GRAY, lw=1.2)
        ax[2, column].axhline(0, color="#9CAAB8", lw=0.6)
        for row in range(3):
            ax[row, column].set_xlim(0, t[-1])
            ax[row, column].grid(axis="y")
            if row < 2:
                ax[row, column].tick_params(labelbottom=False)
        ax[2, column].set_xlabel("Time since first learner-phase submission (s)")
    for row, label in enumerate(("Grip force (N)", "Added count (×1,000)", "Reward sum (×1,000)")):
        ax[row, 0].set_ylabel(label)
    ax[0, 0].legend(loc="upper right", frameon=False, ncols=2)
    ax[1, 0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("Real interaction and learner progress  |  latest two continuations", fontsize=15)
    fig.savefig(OUT / "online_training.png", dpi=180)
    plt.close(fig)


def render_pair():
    fig, axs = plt.subplots(2, 2, figsize=(11.4, 6.4), layout="constrained", sharex="row")
    sessions = [("R01_balanced", "R02_ip"), ("R04_balanced", "R03_ip")]
    for col, names in enumerate(sessions):
        axs[0, col].set_title(f"Pair {col+1}  |  {names[0][:3]} SAC and {names[1][:3]} I-P")
        for run, color, label in zip(names, (BLUE, GOLD), ("Frozen SAC", "I-P"), strict=True):
            with np.load(MATCH / "source_data" / f"{run}_1_1.npz", allow_pickle=False) as d:
                t = d["raw_t"]
                y = d["raw_mean"]
                mask = d["raw_valid"] & (t >= 0) & (t <= 45)
                axs[0, col].plot(t[mask], y[mask], color=color, lw=0.85, alpha=0.88, label=label)
                detail = mask & (t >= 0.8)
                axs[1, col].plot(t[detail], y[detail], color=color, lw=0.8, alpha=0.9)
        for row in range(2):
            axs[row, col].axhspan(0.9, 1.1, color="#CDD9E9", alpha=0.55, label="1 ± 0.1 N")
            axs[row, col].axhline(1, color=GRAY, ls="--", lw=0.75)
            axs[row, col].grid(axis="y")
        axs[0, col].set(xlim=(0, 45), ylim=(0.65, 10.55))
        axs[1, col].set(xlim=(0.8, 45), ylim=(0.75, 1.65), xlabel="Time from 10 → 1 N switch (s)")
    axs[0, 0].set_ylabel("Raw mean force (N)")
    axs[1, 0].set_ylabel("Raw force near 1 N")
    axs[0, 0].legend(frameon=False, loc="upper right")
    fig.suptitle("First 10 → 1 N transition in two completed matched pairs", fontsize=15)
    fig.savefig(OUT / "matched_steps.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    render_live()
    render_pair()

