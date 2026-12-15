"""Post-hoc matched nuisance interventions in simulation only. No motor, original holdout, or fitting."""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_evaluate import checkpoint
from fv04_workspace import DATA, STEP, Condition, cases, policy, run

from lerobot.force_student.contact_simulation import Trial
from lerobot.force_student.fv04 import METHODS, load_policy
from lerobot.force_student.pilot_data import sha256_file

KEYS = ["contact", "goal_N", "initial_N", "noise_seed", "pulse"]
FACTORS = ["opening", "cold", "position_age_ms"]


def design():
    """Cross position origin, startup history and receive phase at fixed dynamics and innovations."""
    profiles = {c.trial.profile.name: c.trial.profile for c in cases("check")}
    if len(profiles) != len(DATA["check"]):
        raise ValueError("Missing mechanical assumptions")
    coords = itertools.product(
        profiles.values(),
        (1.75, 3.0, 5.0),
        (0.22, 1.70),
        (741, 742),
        (-1, 0, 1),
        (-244.92, -244.92 + 3660 * STEP),
        (False, True),
        (0, 1, 5, 7),
    )
    return [
        Condition(Trial(p, g, pulse, s), load, age, o, cold) for p, g, load, s, pulse, o, cold, age in coords
    ]


def jobs(archive, relative=False):
    if relative:
        yield from itertools.product(
            ("relative_archive", "relative_workspace", "relative_sim"), METHODS, (42, 43, 44)
        )
        return
    if not archive:
        yield from (("classic", method, 0) for method in ("fixed", "adaptive"))
    for src in ["archive"] if archive else ["pilot", "sim", "workspace"]:
        for method in METHODS:
            for seed in (42,) if src == "pilot" else (42, 43, 44):
                yield src, method, seed


def worker(job):
    root, out, code, source, method, seed = job
    torch.set_num_threads(1)
    file = f"{source}_{method}_{seed}"
    suite = design()
    if source == "classic":
        path = root / "workspace/tuning.json"
        cfg = json.loads(path.read_bytes())
        pred = policy(method, len(suite), cfg[method]["pair"], cfg["reference"])
        digest = sha256_file(path)
    else:
        group = "main" if source == "pilot" and method in METHODS[:2] else "shared"
        src = source
        if source.startswith("relative_"):
            group, src = source.split("_", 1)
        path, digest = checkpoint(root / group / src, f"{method}_s{seed}", "best")
        learner, _, _ = load_policy(path)
        pred = learner.predict_batch
    df, tape = run(suite, pred, trace=True)
    df = df.assign(method=method, source=source, train_seed=seed, policy_sha256=digest)
    if len(df) != 3456 or df.duplicated(KEYS + FACTORS).any() or not df.groupby(KEYS).size().eq(16).all():
        raise ValueError("Unmatched contrasts")
    # Keep proposed and executed changes, position and measured two-finger native series for all rows.
    t = out / f"{file}.npz"
    dest = out / f"{file}.csv"
    np.savez_compressed(t, **tape)
    df.to_csv(dest, index=False, lineterminator="\n")
    print(
        file,
        "n",
        len(df),
        "stops",
        df.stops.sum(),
        "not built",
        (~df.built).sum(),
        "MAE",
        df.mae_N.mean(),
        flush=True,
    )
    return {
        "revision": code,
        "name": file,
        "weight": digest,
        "table": sha256_file(dest),
        "tape": sha256_file(t),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    parser.add_argument("--jobs", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--archive", action="store_true")
    mode.add_argument("--relative", action="store_true")
    args = parser.parse_args()
    out = args.root / (
        "factor_relative" if args.relative else ("factor_archive" if args.archive else "factor_core")
    )
    out.mkdir(parents=True, exist_ok=False)
    code = revision()
    trials = [(args.root, out, code, *j) for j in jobs(args.archive, args.relative)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        index = list(pool.map(worker, trials))
    save_json(out / "index.json", {"revision": code, "arms": index, "units_per_arm": 3456})


if __name__ == "__main__":
    main()
