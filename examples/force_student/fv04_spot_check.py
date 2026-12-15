"""Retrospective field counterexamples and clock diagnostics. No session or hardware actions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import revision, save_json
from fv04_crossed import SEEDS, STUDENTS, original, task_dir
from fv04_crossed_review import exposure
from fv04_regrasp_report import emit

from lerobot.force_student.fv04 import COLUMNS, load_policy
from lerobot.force_student.pilot_data import sha256_file


def inspect_grasps(root, out):
    x, y, t, _ = original(root / "teacher-through-D20")
    dev = t.split.eq("dev").to_numpy()
    held = t[dev].reset_index(drop=True)
    z = x[dev]
    truth = y[dev]
    p = root / "cross-D-review"
    runs = pd.read_csv(p / "runs.csv")
    q = pd.read_csv(p / "visits.csv")
    select = q.query("checkpoint=='budget' and phase=='ALL' and block in ('AA', 'AB', 'BA', 'BB')").set_index(
        ["block", "seed", "method", "station"]
    )
    a = select.loc[select.max_abs_deg.idxmax()]
    if a.max_abs_deg <= 2.15:
        raise ValueError("Missing the observed error")
    results = []
    for r in runs.itertuples():
        if r.block not in ("AA", "AB", "BA", "BB"):
            continue
        path = task_dir(root / "cross-D", r.block, r.method, r.seed) / "budget.pt"
        if sha256_file(path) != r.budget_sha256:
            raise ValueError("Evidence mismatch")
        net, _, source = load_policy(path)
        if source["fingerprint"] != r.fingerprint:
            raise ValueError("Wrong source")
        pred = net.predict(z)
        for station, idx in held.groupby("station").indices.items():
            series = held.iloc[idx]
            j = idx[0]
            f = (float(z[j, 0]) + float(z[j, 1])) / 2
            cell = held.slot.iat[j] + str(int(held.target_N.iat[j]))
            d = (float(z[j, COLUMNS.index("prev_diff_L")]) + float(z[j, COLUMNS.index("prev_diff_R")])) / 2
            err = abs(pred[idx] - truth[idx])
            ref = select.loc[r.block, r.seed, r.method, station]
            if (
                abs(ref.mae_deg - float(err.mean())) > 1e-7
                or abs(ref.max_abs_deg - float(err.max())) > 1e-7
                or exposure(r.block, cell) != ref.exposure
                or not z[j, COLUMNS.index("prev_valid")]
            ):
                raise ValueError("Different physical decision")
            results.append(
                {
                    "block": r.block,
                    "seed": r.seed,
                    "method": r.method,
                    "station": station,
                    "exposure": ref.exposure,
                    "cell": cell,
                    "first_tick": int(series.tick_id.iat[0]),
                    "first_force_N": f,
                    "first_change_N": d,
                    "first_target_N": int(series.target_N.iat[0]),
                    "first_dt_s": float(z[j, COLUMNS.index("dt_s")]),
                    "first_actual_deg": truth[j],
                    "first_prediction_deg": pred[j],
                    "wrong_first_sign": np.sign(truth[j]) != np.sign(pred[j]),
                    "worst_tick": int(series.tick_id.iat[int(err.argmax())]),
                    "peak_error_deg": err.max(),
                    "mae": float(err.mean()),
                    "mae_skip_ten": float(err[10:].mean()),
                }
            )
    records = pd.DataFrame(results)
    if len(records) != len(STUDENTS) * 4 * len(SEEDS) * 5:
        raise ValueError("Incomplete comparison")
    emit(records, out / "first_decisions.csv")
    f = records.groupby(["method", "cell", "exposure"], as_index=False).agg(
        mae=("mae", "mean"),
        first_sign_errors=("wrong_first_sign", "sum"),
        runs=("block", "size"),
        max_error=("peak_error_deg", "max"),
        mae_skip_ten=("mae_skip_ten", "mean"),
    )
    emit(f, out / "counterexamples.csv")
    w = records.loc[records.peak_error_deg.idxmax()]
    print(w.to_dict())
    same = records[(records.block == w.block) & (records.seed == w.seed) & (records.station == w.station)]
    emit(same, out / "largest_cross_error.csv")


def historical_clock(root, out):
    a = pd.read_csv(root / "cross-D-review/learning.csv")
    a = a[a.block.isin(["AA", "AB", "BA", "BB"])].copy()
    a["weight"] = a.block.map({"AA": 0.4, "AB": 0.2, "BA": 0.3, "BB": 0.1})
    a["sampling"] = "six"
    b = pd.concat(
        [pd.read_csv(root / f / "learning.csv") for f in ("real-fits", "d-extra-review")], ignore_index=True
    )
    b = b[b.group.str.startswith(("actual/", "diff_actual/"))].copy()
    b["weight"] = 1.0
    b["sampling"] = "fourteen"
    b["seed"] = b.train_seed
    v = pd.concat([a, b], ignore_index=True)
    v = v[(v.epoch <= 100) & v.method.isin(["MLP-Summary", "MLP-Delta", "MLP-History"])].copy()
    v["weighted_mae"] = v.dev_grasp_mae_deg * v.weight
    summary = v.groupby(["sampling", "method", "seed", "epoch", "updates"], as_index=False).agg(
        mae=("weighted_mae", "sum"), total=("weight", "sum")
    )
    if not np.allclose(summary.total, 1.0) or Counter(summary[summary.updates == 595].sampling) != {
        "six": 15,
        "fourteen": 15,
    }:
        raise ValueError("Unexpected overlap")
    emit(summary, out / "shared_clock.csv")
    f = pd.DataFrame(map(json.loads, (root / "d14-fast.jsonl").read_bytes().splitlines()))
    if len(f) != 4 or f.hardware.any() or f.motor_commands.sum() or not f.clean.all():
        raise ValueError("Not a software-only startup comparison")
    emit(f, out / "startup_loopback.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    inspect_grasps(a.root, a.out)
    historical_clock(a.root, a.out)
    save_json(
        a.out / "verification.json",
        {
            "code": revision(),
            "post_hoc": True,
            "sha256": {f.name: sha256_file(f) for f in sorted(a.out.glob("*.csv"))},
        },
    )


if __name__ == "__main__":
    main()
