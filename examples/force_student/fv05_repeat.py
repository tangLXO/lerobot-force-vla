"""Pre-estimate simulated repeatability. These values are never field exploration limits."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
from fv05_sim import Sample, scenario, simulate
from fv05_study import load_actor


def repeats(data, out, n=256):
    out.mkdir(parents=True, exist_ok=False)
    s0 = load_actor(data / "S0.pt")
    rows = []
    for kind in ("noise", "placement"):
        for j in range(0, n, 32):
            jobs = []
            for c in ("X", "Y"):
                for i in range(j, min(n, j + 32)):
                    seed = 3220000 + 2 * i + int(c == "X")
                    case = scenario(c, seed, split="variability")
                    other = (
                        scenario(c, seed + 5000, split="variability")
                        if kind == "placement"
                        else replace(case, trial=replace(case.trial, seed=seed + 5000))
                    )
                    jobs.extend(
                        [
                            Sample(f"{kind}-{seed}-{a}", c, f"{kind}-{seed}", 0, "", s)
                            for a, s in enumerate((case, other))
                        ]
                    )
            frame, _, _ = simulate(s0, jobs)
            frame["kind"] = kind
            rows.append(frame)
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(out / "repeats.csv", index=False)
    diffs = (
        table.groupby(["kind", "condition", "pair"])
        .score_ms.agg(lambda a: abs(a.iloc[1] - a.iloc[0]))
        .reset_index()
    )
    stats = diffs.groupby(["kind", "condition"]).score_ms.quantile([0.5, 0.75, 0.9, 0.95]).unstack(-1)
    stats.to_csv(out / "variability.csv")
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    repeats(args.data, args.out)
