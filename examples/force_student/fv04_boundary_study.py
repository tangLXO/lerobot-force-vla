"""Localize extrapolation of models trained on the earlier constrained workspace.

All projected actions and clipped features are interventions in a development simulator.
They are never imported by the Owner or physical profiles.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_data import load_cache
from fv04_fast import cached_start, design, run
from fv04_fast_eval import PRIMARY, load

from lerobot.force_student.fv04 import COLUMNS, N_STATE, features
from lerobot.force_student.pilot_data import sha256_file


def columns():
    return {
        "no_change": [],
        "current_lead": [3],
        "span_u": [COLUMNS.index("span_u")],
        "ordered_u": [i for i, k in enumerate(COLUMNS) if k.endswith(".relative_u")],
        "ordered_q": [i for i, k in enumerate(COLUMNS) if k.endswith(".relative_q")],
        "ordered": [i for i in range(N_STATE, len(COLUMNS)) if not COLUMNS[i].endswith("valid")],
        "motion": [
            i
            for i, k in enumerate(COLUMNS)
            if k in ("lead_deg", "span_u", "span_q") or k.endswith((".relative_u", ".relative_q"))
        ],
        "all_continuous": [
            i for i, k in enumerate(COLUMNS) if not k.endswith("valid") and k not in ("target_N", "error_N")
        ],
        "training_delta": [],
    }


def experiment(root, out):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False, parents=True)
    settings = design("check")
    initial = cached_start(settings)
    x, y, table, receipt = load_cache(root / "data/workspace")
    train = table.split.eq("train").to_numpy()
    lower, upper = x[train].min(0), x[train].max(0)
    ylo, yhi = float(y[train].min()), float(y[train].max())
    assert np.isclose(ylo, -0.16) and np.isclose(yhi, 0.16)
    first = features(initial.observation())
    summary = []
    for gap in (3.0, 16.0):
        mask = np.array([t.gap == gap for t in settings])
        for j, column in enumerate(COLUMNS):
            summary.append(
                {
                    "gap": gap,
                    "feature": column,
                    "count": int(mask.sum()),
                    "min_train": lower[j],
                    "max_train": upper[j],
                    "min_first": float(first[mask, j].min()),
                    "max_first": float(first[mask, j].max()),
                    "out_of_range": int(
                        ((first[mask, j] < lower[j] - 1e-6) | (first[mask, j] > upper[j] + 1e-6)).sum()
                    ),
                }
            )
    bounds = out / "bounds.csv"
    pd.DataFrame(summary).to_csv(bounds, index=False)
    jobs = []
    for method, seed in itertools.product(("MLP-History", "MLP-Summary"), PRIMARY):
        model, w = load(root, "shared/workspace", method, seed)
        original = model.predict(first)
        active = model.gate.detach().numpy().astype(bool)
        for treatment, mask in columns().items():
            if mask and not active[mask].any():
                continue

            def ctrl(b, mask=mask, model=model, treatment=treatment):
                z = features(b)
                z[:, mask] = np.clip(z[:, mask], lower[mask], upper[mask])
                suggestion = model.predict(z)
                if treatment == "training_delta":
                    suggestion = np.clip(suggestion, ylo, yhi)
                return suggestion

            score, tapes = run(settings, ctrl)
            if treatment == "no_change":
                np.testing.assert_array_equal(tapes["proposed"][0], original)
            file = out / f"{method}_{seed}_{treatment}"
            np.savez_compressed(file.with_suffix(".npz"), **tapes)
            score["initial_proposal"] = tapes["proposed"][0]
            score.to_csv(file.with_suffix(".csv"), index=False)
            jobs.append(
                {
                    "method": method,
                    "train_seed": seed,
                    "weight": w,
                    "treatment": treatment,
                    "name": file.name,
                    "table_sha256": sha256_file(file.with_suffix(".csv")),
                    "trace_sha256": sha256_file(file.with_suffix(".npz")),
                }
            )
            print(
                method,
                seed,
                treatment,
                len(score),
                int(score.stops.sum()),
                int(score.low_pair.sum()),
                int(score.passed.sum()),
                flush=True,
            )
    save_json(
        out / "index.json",
        {
            "code": revision(),
            "bounds_sha256": sha256_file(bounds),
            "data": receipt["fingerprint"],
            "stage": "matched 720 simulation only",
            "columns": columns(),
            "files": jobs,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    args = p.parse_args()
    experiment(args.root, args.root / "open/boundary")
