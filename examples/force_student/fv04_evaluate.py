"""Evaluate the frozen local feedback policies on matched environments and independent noise."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from fv04_bench import ROOT, controller, revision, rollout, save_json
from stage8_feedback_protocol import scenarios

from lerobot.force_student.fv04 import ABLATIONS, METHODS, load_policy
from lerobot.force_student.pilot_data import sha256_file


def checkpoint(base, key, which):
    """Verify the exact weights reloaded in another process."""
    directory = base / key
    path = directory / f"{which}.pt"
    receipt = json.loads((directory / "reload.json").read_bytes())["checkpoints"][which]
    if receipt["max_abs_deg"] != 0 or sha256_file(path) != receipt["sha256"]:
        raise ValueError(f"Unverified checkpoint {key}")
    return path, receipt["sha256"]


def record(
    root,
    directory,
    cases,
    cache,
    name,
    seed,
    *,
    variant="best",
    spec=None,
    transform=None,
    role="legacy",
):
    """One candidate takes all decisions in each rollout. Save independent post-step raw observations."""
    suffix = f"{name}_s{seed}" if seed is not None else name
    output = directory / f"{suffix}.csv"
    directory.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if cache is None:
        spec = spec or json.loads((root / "classics.json").read_bytes())
        policy = controller(name, len(cases), spec)
        origin = sha256_file(root / "classics.json")
    else:
        path, origin = checkpoint(cache, suffix, variant)
        node, _, receipt = load_policy(path)
        if node.method != name or receipt["seed"] != seed:
            raise ValueError("Method/seed do not match the specified run")
        policy = node.predict_batch if transform is None else transform(node, cases)
    table, traces = rollout(cases, policy, traces=True)
    table["method"] = name
    table["train_seed"] = seed
    table["variant"] = variant
    table["suite"] = role
    table["policy_sha256"] = origin
    artifact = output.with_suffix(".npz")
    np.savez_compressed(artifact, **traces)
    table.to_csv(output, index=False, lineterminator="\n")
    summary = {
        "revision": revision(),
        "trace_sha256": sha256_file(artifact),
        "table_sha256": sha256_file(output),
        "policy_sha256": origin,
        "elapsed_s": time.perf_counter() - start,
        "n": len(cases),
        "stops": int(table.protection.sum()),
        "builds": int(table.build_ok.sum()),
        "mae_N": float(table.mae_planned_penalized_N.mean()),
        "role": role,
    }
    save_json(output.with_suffix(".json"), summary)
    print(
        suffix, variant, role, summary["n"], summary["stops"], summary["builds"], summary["mae_N"], flush=True
    )
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument(
        "--source", choices=["sim", "family", "pilot", "recovery", "adaptive", "new"], default="sim"
    )
    p.add_argument("--experiment", default="main")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--methods", choices=METHODS + ABLATIONS, nargs="+", default=METHODS)
    p.add_argument("--variants", nargs="+", choices=["best", "budget", "last"], default=["best"])
    args = p.parse_args()
    torch.set_num_threads(1)
    root = args.root
    base = root / args.experiment / args.source
    for variant in args.variants:
        for seed in args.seeds:
            for method in args.methods:
                record(
                    root,
                    base / "legacy" / variant,
                    scenarios("evaluation"),
                    base,
                    method,
                    seed,
                    variant=variant,
                )


if __name__ == "__main__":
    main()
