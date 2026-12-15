"""Pair all open-start candidates by their physical and noise settings, using fresh inference loads."""

from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_evaluate import checkpoint
from fv04_fast import BAND, LIMIT, SOURCES, baseline, design, run

from lerobot.force_student.fv04 import METHODS, load_policy
from lerobot.force_student.pilot_data import sha256_file

CLASSICS = ("original_A", "original_B", "fixed", "adaptive")
ARCHIVES = ("shared/sim", "relative/sim", "shared/workspace", "relative/workspace")
NEW = tuple("relative/" + v for v in SOURCES)
CORRECTED = tuple("aligned/" + v for v in SOURCES)
PRIMARY = (42, 43, 44)
EXTRA = (45, 46)


def roster(extra=False):
    if extra:
        return list(itertools.product(CORRECTED, METHODS, EXTRA))
    return (
        [("classic", k, 0) for k in CLASSICS]
        + [("pilot", m, 42) for m in METHODS]
        + list(itertools.product(ARCHIVES + NEW + CORRECTED, METHODS, PRIMARY))
    )


def source(group, method):
    if group == "pilot":
        return "main/pilot" if method in ("MLP-Summary", "MLP-Current") else "shared/pilot"
    return group


def load(root, group, method, seed):
    key = source(group, method)
    if group in CORRECTED or group == "aligned/open_b":
        root = root / "aligned_clock"
    w, sha = checkpoint(root / key, f"{method}_s{seed}", "best")
    net, _, info = load_policy(w)
    if net.method != method or info["seed"] != seed or info["source"] != key.split("/")[1]:
        raise ValueError("Inconsistent method or data source")
    return net, sha


def tuning(root, mode):
    return (root if mode == "legacy" else root / "aligned_clock") / "open/tuning.json"


def evaluate(args):
    root, out, mode, group, method, seed, code = args
    torch.set_num_threads(1)
    started = time.perf_counter()
    name = group.replace("/", "_") + f"_{method}_{seed}"
    dest = out / name
    cases = scenes(mode)
    if method in CLASSICS:
        path = tuning(root, mode)
        tune = json.loads(path.read_bytes())
        sha = sha256_file(path)
        pair = {"original_A": [2.5, 12.0], "original_B": [2.0, 25.0]}.get(method)
        if not pair:
            pair = tune[method]["pair"]
        kind = "adaptive" if method == "adaptive" else "fixed"
        table, tape = baseline(cases, kind, pair, tune["reference"], trace=True)
    else:
        net, sha = load(root, group, method, seed)
        table, tape = run(cases, net.predict_batch, trace=True)
    table = table.assign(group=group, method=method, train_seed=seed, policy_sha256=sha)
    table.to_csv(dest.with_suffix(".csv"), index=False, lineterminator="\n")
    np.savez_compressed(dest.with_suffix(".npz"), **tape)
    check = {
        "name": name,
        "revision": code,
        "method": method,
        "train_seed": seed,
        "group": group,
        "policy_sha256": sha,
        "table": sha256_file(dest.with_suffix(".csv")),
        "trace": sha256_file(dest.with_suffix(".npz")),
        "n": len(table),
        "mae": float(table.mae_N.mean()),
        "stops": int(table.stops.sum()),
        "passed": int(table.passed.sum()),
        "seconds": time.perf_counter() - started,
    }
    save_json(dest.with_suffix(".json"), check)
    print(
        name, "passed", check["passed"], "stopped", check["stops"], "MAE", round(check["mae"], 5), flush=True
    )
    return check


def scenes(mode):
    if mode == "legacy":
        return design("check", original_clock=True)
    if mode in ("check", "extra"):
        return design("check")
    # Cross only position receipt age. Other innovations, materials, targets, delays, timing and gaps
    # remain identical across the four measurements, including the decision phase.
    if mode in ("ages", "feedback_ages"):
        return tuple(
            replace(c, age_ns=age, approach_age_ns=c.age_ns if mode == "feedback_ages" else None)
            for c in design("check")
            if c.trial.target_n == 5.0 and c.trial.pulse_sign == 0
            for age in (50_000, 480_000, 3_000_000, 14_950_000)
        )
    raise ValueError("Unknown additional development protocol")


def schedule(mode):
    entries = roster(extra=mode == "extra")
    if mode == "legacy":
        entries = [q for q in entries if q[0] not in CORRECTED]
    if mode in ("ages", "feedback_ages"):
        entries = [q for q in entries if q[1] in (*CLASSICS, "MLP-Summary", "MLP-History")]
    return entries


def execute(root, out, mode, workers):
    out.mkdir(exist_ok=False, parents=True)
    code = revision()
    items = schedule(mode)
    save_json(
        out / "protocol.json",
        {
            "code": code,
            "software_only": True,
            "mode": mode,
            "roster": items,
            "cases": [asdict(t) for t in scenes(mode)],
            "engine": sha256_file(Path(__file__).with_name("fv04_fast.py")),
            "tuning": sha256_file(tuning(root, mode)),
        },
    )
    jobs = [(root, out, mode, *k, code) for k in items]
    if workers == 1:
        proofs = [evaluate(q) for q in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            proofs = list(pool.map(evaluate, jobs))
    save_json(out / "index.json", {"protocol_sha256": sha256_file(out / "protocol.json"), "files": proofs})


def validated(root, folder, mode, runs):
    """Check the frozen origins and recalculate the denominator, band and MAE from post-action pairs."""
    index = json.loads((folder / "index.json").read_bytes())
    protocol = json.loads((folder / "protocol.json").read_bytes())
    items = schedule(mode)
    if (
        index["protocol_sha256"] != sha256_file(folder / "protocol.json")
        or not protocol["software_only"]
        or protocol["mode"] != mode
        or [tuple(t) for t in protocol["roster"]] != items
        or len(index["files"]) != len(items)
        or protocol["cases"] != [asdict(t) for t in scenes(mode)]
        or protocol["tuning"] != sha256_file(tuning(root, mode))
    ):
        raise ValueError("Unpaired scenario records")
    outputs = []
    for (group, method, seed), receipt in zip(items, index["files"], strict=True):
        label = group.replace("/", "_") + f"_{method}_{seed}"
        entry = folder / label
        expected = (
            protocol["tuning"]
            if method in CLASSICS
            else runs.loc[
                (runs.group == source(group, method)) & (runs.method == method) & (runs.train_seed == seed),
                "best_sha256",
            ].item()
        )
        if (
            receipt["name"] != label
            or receipt["revision"] != protocol["code"]
            or receipt["policy_sha256"] != expected
            or receipt != json.loads(entry.with_suffix(".json").read_bytes())
            or receipt["table"] != sha256_file(entry.with_suffix(".csv"))
            or receipt["trace"] != sha256_file(entry.with_suffix(".npz"))
        ):
            raise ValueError("Changed action stream")
        t = pd.read_csv(entry.with_suffix(".csv"), float_precision="round_trip")
        if not (
            t.method.eq(method).all()
            and t.group.eq(group).all()
            and t.train_seed.eq(seed).all()
            and t.policy_sha256.eq(expected).all()
            and t.case.tolist() == list(range(len(protocol["cases"])))
        ):
            raise ValueError("Inconsistent method or settings")
        with np.load(entry.with_suffix(".npz"), allow_pickle=False) as tape:
            raw = tape["raw"]
            valid = tape["valid"]
            if raw.shape != (len(t), 1200, 2) or not np.isfinite(raw).all():
                raise ValueError("Unmatched horizon")
            known = valid[:, :-1] & valid[:, 1:]
            error = abs(raw.astype(float).mean(2)[:, :-1] - t.goal_N.to_numpy()[:, None])
            np.testing.assert_allclose(t.mae_N, np.where(known, error, LIMIT).mean(1), atol=1e-9)
            np.testing.assert_allclose(t.band, (known & (error <= BAND)).sum(1) / 1200, atol=1e-9)
            np.testing.assert_allclose(t.coverage, known.sum(1) / 1200)
            np.testing.assert_allclose(t.travel_deg, abs(tape["delta"]).sum(0))
            np.testing.assert_array_equal(t.decisions, tape["active"].sum(0))
            np.testing.assert_array_equal(
                t.passed, ~t.stops & ~t.low_pair & t.built & t.band.ge(0.8) & t.coverage.ge(0.95)
            )
            np.testing.assert_allclose(t.peak_N, np.where(tape["recorded"], raw.max(2), 0).max(1))
            if (tape["delta"][~tape["active"]] != 0).any() or (
                tape["active"][1:] & ~tape["active"][:-1]
            ).any():
                raise ValueError("A rejected decision changed the reference")
        outputs.append(t)
    data = pd.concat(outputs, ignore_index=True)
    cols = [
        "contact",
        "goal_N",
        "pulse",
        "noise_seed",
        "gap",
        "surface",
        "position_age_ms",
        "first_decision_ms",
        "reset_force_N",
        "reset_delta",
        "first_feedback_N",
    ]
    if (data.groupby("case")[cols].nunique() != 1).any().any():
        raise ValueError("Different handover per policy")
    return data, pd.DataFrame(index["files"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["legacy", "check", "extra", "ages", "feedback_ages"])
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    execute(args.root, args.root / "open" / args.mode, args.mode, args.jobs)
