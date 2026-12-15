"""Generate a paper allocation only. It has no physical entry point or hardware dependencies."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026121625
METHODS = ("T", "F", "A", "SimS", "SimH", "DS", "DH", "DD")


def schedule():
    rng = np.random.default_rng(SEED)
    # Rows are arm positions in three B3 blocks. Each column covers all eight positions.
    # Reverse the matched control block to give each arm one early and one late slot per wave.
    labels = rng.permutation(METHODS)
    ranks = np.array([(1, 4, 7), (2, 3, 8), (3, 7, 4), (4, 8, 3), (5, 1, 6), (6, 2, 5), (7, 6, 1), (8, 5, 2)])
    pairs = rng.permutation(ranks.T, axis=0)
    controls = rng.permutation(["A2", "A3", "B2"])
    rows = []
    for wave, (shift, other) in enumerate(zip(pairs, controls, strict=True), 1):
        for cell in rng.permutation(["B3", other]):
            order = shift if cell == "B3" else 9 - shift
            order = np.argsort(order)
            for j, k in enumerate(order, 1):
                rows.append(
                    {
                        "slot": f"R{len(rows) + 1:02}",
                        "wave": wave,
                        "block": len(rows) // 8 + 1,
                        "order": j,
                        "object_family": cell[0],
                        "target_N": int(cell[1]),
                        "arm": labels[k],
                        "independent_placement": f"U{len(rows) + 1:02}",
                        "first_load_required": True,
                        "first_B3": cell == "B3",
                        "status": "DRAFT_ONLY",
                    }
                )
    df = pd.DataFrame(rows)
    if not (
        df.independent_placement.nunique() == 48
        and df.groupby("block").arm.nunique().eq(8).all()
        and df.groupby("arm").order.nunique().eq(6).all()
        and df.groupby("arm").order.mean().eq(4.5).all()
        and df[df.first_B3].groupby("arm").size().eq(3).all()
        and df[df.first_B3].groupby("arm").order.mean().between(4, 5).all()
        and df.groupby(["wave", "arm"]).first_B3.sum().eq(1).all()
    ):
        raise ValueError("unbalanced allocation")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    path = parser.parse_args().out
    schedule().to_csv(path, index=False, lineterminator="\n", mode="x")
