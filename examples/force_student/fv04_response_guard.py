"""Recheck the loading study on the faster servo family. This is open development work."""

from __future__ import annotations

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import CAL, ROOT, revision, save_json
from fv04_observed import read
from fv04_response import GAINS, TUNE_EXPIRY, MatchedAdaptive, cases, fast, load, rollout
from fv04_stress import stress_inputs

from lerobot.force_student.pilot_data import sha256_file

ADAPT_SHA = "d5fe6d6c16de92f02acd852bf3cb8a38d0e3f06166f86500d03a2acbd071802e"


def quicker(shift=False):
    return tuple(
        replace(
            c,
            trial=replace(
                c.trial,
                target_n=target,
                seed=c.trial.seed + (770 if shift else 0),
                profile=replace(c.trial.profile, max_speed_deg_s=78.0 if shift else 54.0),
            ),
        )
        for c in stress_inputs()
        if c.trial.pulse_sign == 0
        for target in (2.0, 3.0)
    )


def faster(group, pair, ref, items, net=None):
    if net:
        fn = net.predict_batch
    elif group == "adaptive":
        fn = MatchedAdaptive(
            len(items),
            pair,
            ref,
            {**CAL, "contact_proxy_N": 0.1},
            {"estimate_expiry_ms": TUNE_EXPIRY, "adaptive_multiplier_bounds": [0.5, 1.5]},
        )
        fn.ip.previous = fast.cached_start(items).reset_force.copy()
    else:
        fn = fast.controls("fixed", len(items), pair, ref, fast.cached_start(items))
    return fast.run(items, fn, trace=True)


def key(parts):
    def s(d):
        return [
            int(d.stops.sum()),
            int(d.low_pair.sum()),
            int((~d.built).sum()),
            int((~d.end_stable).sum()),
            int((~d.passed).sum()),
        ]

    cost = float(
        np.mean([d.mae_N.mean() + 0.002 * d.travel_deg.mean() + 0.035 * d.peak_over_N.mean() for d in parts])
    )
    return [*np.sum([s(d) for d in parts], axis=0).tolist(), cost]


def run_grid(task):
    group, i, pair, ref = task
    torch.set_num_threads(1)
    a, _ = rollout(cases("grid"), group, pair, ref)
    b, _ = faster(group, pair, ref, quicker())
    row = {"group": group, "index": i, "kp": pair[0], "ki": pair[1], "key": key([a, b])}
    for label, d in (("loading", a), ("quick", b)):
        for k, v in {
            "n": len(d),
            "passed": int(d.passed.sum()),
            "low": int(d.low_pair.sum()),
            "stops": int(d.stops.sum()),
            "unstable": int((~d.end_stable).sum()),
            "travel_max": d.travel_deg.max(),
            "travel": d.travel_deg.mean(),
            "mae_N": d.mae_N.mean(),
            "peak": d.peak_N.max(),
            "changed": int(d.changed.sum()),
        }.items():
            row[label + "_" + k] = v.item() if isinstance(v, np.generic) else v
    return row


def arm(job):
    root, out, config, scenario, group, method, seed = job
    torch.set_num_threads(1)
    reference = config["reference"]
    model = None
    if seed:
        model, sign = load(root, group, method, seed)
        pair = None
    else:
        pair = config[group] if method == "joint" else [5.0, 72.0] if method == "narrow" else [2.0, 50.0]
        sign = str(pair)
    if scenario == "loading":
        d, tape = rollout(cases("evaluation"), group, pair, reference, net=model)
    else:
        d, tape = faster(group, pair, reference, quicker(scenario == "velocity78"), net=model)
    d = d.assign(scenario=scenario, group=group, method=method, train_seed=seed, source=sign)
    file = out / (scenario + "_" + group.replace("/", "_") + f"_{method}_{seed}")
    d.to_csv(file.with_suffix(".csv"), index=False, lineterminator="\n")
    np.savez_compressed(file.with_suffix(".npz"), **tape)
    rec = {
        "group": group,
        "method": method,
        "seed": seed,
        "scenario": scenario,
        "n": len(d),
        "source": sign,
        "csv": sha256_file(file.with_suffix(".csv")),
        "npz": sha256_file(file.with_suffix(".npz")),
        "name": file.name,
    }
    print(
        scenario,
        group,
        method,
        seed,
        int(d.passed.sum()),
        "max travel",
        round(d.travel_deg.max(), 1),
        "max peak",
        round(d.peak_N.max(), 3),
        flush=True,
    )
    return rec


def study(root, out, jobs):
    site = root / "bottles/response-dev/adaptive.json"
    if sha256_file(site) != ADAPT_SHA:
        raise ValueError("Changed reference")
    ref = read(site)["reference_n_per_deg"]
    out.mkdir(parents=True, exist_ok=False)
    version = revision()
    save_json(
        out / "protocol.json",
        {
            "code": version,
            "no_hardware": True,
            "grid": GAINS,
            "selection": [
                "stops",
                "low",
                "build_failed",
                "end_unstable",
                "failed",
                "equal_panel_stage9_cost",
            ],
            "calibration": ADAPT_SHA,
            "panels": ["loading", "quick", "velocity78"],
        },
    )
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        grid = []
        for result in pool.map(
            run_grid,
            [(group, i, pair, ref) for i, pair in enumerate(GAINS) for group in ("fixed", "adaptive")],
        ):
            grid.append(result)
            if len(grid) % 16 == 0:
                print("joint grid", len(grid), flush=True)
        selected = {"reference": ref}
        for kind in ("fixed", "adaptive"):
            winner = min((r for r in grid if r["group"] == kind), key=lambda r: r["key"])
            selected[kind] = [winner["kp"], winner["ki"]]
            print("winner", kind, winner, flush=True)
        save_json(out / "gains.json", {"code": version, "selected": selected, "grid": grid})
        pd.DataFrame(grid).to_csv(out / "grid.csv", index=False, lineterminator="\n")
        arms = [
            (a, k, 0) for a, k in itertools.product(("fixed", "adaptive"), ("joint", "narrow", "previous"))
        ]
        arms += list(
            itertools.product(
                ("aligned/open_b", "aligned/open_fixed"), ("MLP-Summary", "MLP-History"), range(42, 47)
            )
        )
        evidence = list(
            pool.map(
                arm,
                [
                    (root, out, selected, panel, *item)
                    for panel, item in itertools.product(("loading", "quick", "velocity78"), arms)
                ],
            )
        )
    save_json(
        out / "index.json",
        {
            "version": version,
            "files": {k: sha256_file(out / k) for k in ("protocol.json", "grid.csv", "gains.json")},
            "receipts": evidence,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    study(args.root, args.out, args.jobs)
