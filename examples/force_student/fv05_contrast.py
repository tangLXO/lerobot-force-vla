"""Compare paired critic calibration to individual TD and weighted supervised learning."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

from fv05_refine import arguments, variants
from fv05_study import study


def candidates():
    base = variants()
    settings = {}
    for aux, hold, reg in product((0.0, 0.05, 0.5), (1, 20), (0.005, 0.05)):
        key = f"A_pair{int(100 * aux)}_s{hold}_r{int(1000 * reg)}"
        settings[key] = replace(base["A_t1_m5_b1"], pair_aux=aux, stable_weight=hold, retention=reg)
    for replay, hold, (tau, tie) in product((0, 6), (1, 50), ((30, 10), (40, 35), (60, 65))):
        settings[f"R_m{replay}_s{hold}_t{tie}"] = replace(
            base[f"R_n64_m{replay}_s{hold}"], tau_ms=tau, tie_ms=tie
        )
    for key in ("A_pair5_s20_r5", "A_pair50_s1_r50"):
        settings[f"control_{key}"] = replace(settings[key], shuffle=True)
    for name in ("equal", "reverse"):
        settings[f"control_R_{name}"] = replace(settings["R_m0_s50_t10"], weight=name)
    for key in ("A_pair50_s20_r5", "R_m0_s50_t10", "R_m6_s50_t10"):
        settings[f"fixed_{key}"] = replace(settings[key], fixed_gap_ms=45.0)
    settings["shuffle_A"] = replace(settings["A_pair50_s20_r5"], shuffle=True)
    settings["legacy_A"] = base["A_t0_m5_b1"]
    return settings


if __name__ == "__main__":
    args = arguments()
    grid = candidates()
    if args.configs:
        grid = {k: grid[k] for k in args.configs}
    study(
        args.data,
        args.out,
        grid,
        seeds=args.seeds,
        upto=args.upto,
        eval_seed=args.eval_seed,
        n_dev=args.dev,
        workers=args.workers,
        verbose=args.full,
        independent=args.independent,
    )
