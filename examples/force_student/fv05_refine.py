"""Separate second protocol: isolate credit propagation, state coverage and steady-state drift."""

from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

from fv05_study import grid, study


def variants():
    old = grid()
    result = {}
    for prior, mix, focus in product((False, True), (0.0, 0.5), (False, True)):
        result[f"A_t{int(prior)}_m{int(mix * 10)}_b{int(focus)}"] = replace(
            old["A_q5_f4_lr10"], horizon_prior=prior, mc_mix=mix, focus=focus, stratify_q=focus
        )
    base = result["A_t1_m5_b1"]
    result.update(
        A_fast=replace(base, actor_interval=1),
        A_low=replace(base, retention=0.005),
        A_state=replace(base, retention=0.005, stable_weight=10),
        A_high=replace(base, actor_lr=3e-5, retention=0.005),
        control_A_mixed=replace(base, shuffle=True),
        control_A_state=replace(base, retention=0.005, stable_weight=10, shuffle=True),
    )
    for steps, memory, stable in product((32, 64), (0, 6), (1, 10, 50)):
        result[f"R_n{steps}_m{memory}_s{stable}"] = replace(
            old[f"R_n{steps}_m{memory}_lr10"], stable_weight=stable
        )
    for name in ("equal", "reverse"):
        result[f"control_R_state_{name}"] = replace(result["R_n64_m0_s10"], weight=name)
    return result


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[51, 52, 53])
    p.add_argument("--upto", type=int, default=30)
    p.add_argument("--eval-seed", type=int, default=781000)
    p.add_argument("--dev", type=int, default=16)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--full", action="store_true")
    p.add_argument("--independent", action="store_true")
    p.add_argument("--configs", nargs="+")
    return p.parse_args()


if __name__ == "__main__":
    args = arguments()
    settings = variants()
    if args.configs:
        settings = {k: settings[k] for k in args.configs}
    study(
        args.data,
        args.out,
        settings,
        seeds=args.seeds,
        upto=args.upto,
        eval_seed=args.eval_seed,
        n_dev=args.dev,
        workers=args.workers,
        verbose=args.full,
        independent=args.independent,
    )
