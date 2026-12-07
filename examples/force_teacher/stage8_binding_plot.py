"""Render the learned binding loss and paired diagnostic comparisons from frozen scores."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stage8_binding_cases import OUT


def draw(path):
    training = pd.read_csv(path / "training_curve.csv")
    novel = (
        pd.read_csv(path / "language_metrics.csv")
        .query("split == 'novel' and family == 'ALL'")
        .set_index("method")
    )
    blind = pd.read_csv(path / "independent/summary.csv").set_index("method")
    methods = ["L0", "L1", "L2"]
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.1), constrained_layout=True)
    for key, label in [("span_ce", "Source span"), ("role_ce", "Task role"), ("first_bce", "First object")]:
        axes[0].plot(training["update"], training[key].rolling(10, min_periods=1).mean(), label=label, lw=1.3)
    axes[0].set(xlabel="Optimizer update", ylabel="Cross-entropy (10-update mean)", title="Learning curves")
    axes[0].legend(fontsize=8)
    axis = axes[1]
    x = np.arange(3)
    for offset, table, key, caption, color in [
        (-0.19, novel, "binding_within_0_5_N", "New templates (186)", "#286484"),
        (0.19, blind, "within_0_5_N", "Independent prompts (14)", "#bb6a2a"),
    ]:
        counts = table.loc[methods, key].to_numpy()
        total = table.loc[methods, "known_bindings"].to_numpy()
        bars = axis.bar(x + offset, 100 * counts / total, 0.36, label=caption, color=color)
        axis.bar_label(
            bars, labels=[f"{c}/{n}" for c, n in zip(counts, total, strict=True)], fontsize=7, padding=2
        )
    axis.set(
        xticks=x,
        xticklabels=["Rules", "Regression", "Pointer"],
        ylabel="Within 0.5 N (%)",
        ylim=(0, 125),
        title="Binding under two language distributions",
    )
    axis.legend(fontsize=7, loc="upper center", ncols=2)
    figure.savefig(path / "binding_diagnostics.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    draw(args.out)
