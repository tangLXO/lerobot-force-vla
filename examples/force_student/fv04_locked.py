"""Freeze exact artifacts before a single predeclared FV04 comparison. No online or test-set selection."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from fv04_bench import (
    CFG,
    DEV_SEEDS,
    PROTOCOL,
    ROOT,
    SEPARATION,
    TASK,
    benchmark,
    fixed_spec,
    revision,
    save_json,
    suite_digest,
)
from fv04_data import load_cache
from fv04_evaluate import checkpoint, record

from lerobot.force_student.fv04 import ABLATIONS, METHODS, load_policy
from lerobot.force_student.pilot_data import sha256_file

LOCK = "5b35d32d21a8cb176b65adf8cb8d3f80de41977bd3023ac3a913b47806dda36d"
SEEDS = (42, 43, 44)
PLAN = (
    ("main", "sim", METHODS, SEEDS + (45, 46)),
    ("shared", "sim", METHODS, SEEDS),
    ("balanced", "sim", METHODS, SEEDS),
    ("shared", "recovery", METHODS, SEEDS),
    ("shared", "adaptive", METHODS, SEEDS),
    ("shared", "family", METHODS, SEEDS),
    ("diff", "sim", ABLATIONS, SEEDS),
)
SOURCES = (
    [
        "examples/force_student/" + name + ".py"
        for name in (
            "fv04_locked",
            "fv04_evaluate",
            "fv04_bench",
            "stage9a_benchmark",
            "stage8_feedback",
            "stage8_feedback_protocol",
            "stage7_contact",
            "fv04_train",
            "fv04_data",
        )
    ]
    + [
        "src/lerobot/force_student/" + name + ".py"
        for name in (
            "fv04",
            "model",
            "contact_simulation",
            "multiscale_feedback",
            "contact_response",
            "causal",
            "pilot_data",
        )
    ]
    + [
        "outputs/b601_stage9a/protocol.json",
        CFG["stage8_gain_file"],
        CFG["local_slope_calibration"],
        "research/tasks/FV-04-TRAIN-EVAL/PROTOCOL.md",
        "research/tasks/FV-04-TRAIN-EVAL/locked.json",
    ]
)


def read(path):
    return json.loads(path.read_bytes())


def model_digest(model):
    """Bind tensors and buffers independent of wall times and optimizer archive serialization."""
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode())
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def expand(root, target):
    """Bind the compact pre-training manifest to the existing Stage 9A unknown-contact validator."""
    locked = TASK / "locked.json"
    if suite_digest(locked) != LOCK:
        raise ValueError("Invalid pre-training suite digest")
    s = read(locked)
    if (
        s["contact_separation"] != SEPARATION
        or set(DEV_SEEDS) & set(s["seeds"])
        or s["role"] != "sealed_unknown_contact"
        or set(s["targets_N"]) & {3.0, 4.0, 5.0, 3.5, 6.0}
    ):
        raise ValueError("Wrong contact tolerances or reused seeds/goals")
    cfg = {**CFG, "current_gain_file": (root / "fixed/winner.json").relative_to(ROOT).as_posix()}
    definition = benchmark.evaluation_digest(cfg, PROTOCOL["response"])
    doc = {k: s[k] for k in ("profiles", "role", "session_id")}
    doc.update(
        evaluation_definition_sha256=definition,
        trials=[
            {"profile": p["name"], "target_N": f, "pulse": pulse, "seed": seed}
            for p, f, pulse, seed in itertools.product(s["profiles"], s["targets_N"], s["pulses"], s["seeds"])
        ],
    )
    if target.exists():
        if read(target) != doc:
            raise ValueError("Expanded suite differs from registered conditions")
    else:
        save_json(target, doc)
    cfg["sealed_suite"] = {
        "sha256": sha256_file(target),
        "additional_development_suites": [],
        "contact_separation": SEPARATION,
    }
    cases, role = benchmark.cases_from_file(target, cfg, PROTOCOL["response"])
    if role != "sealed_unknown_contact" or len(cases) != 960:
        raise ValueError("Expected all 960 unique and held-out trials")
    return cases, definition


def code_identity():
    h = {p: suite_digest(ROOT / p) for p in SOURCES}
    for name, digest in h.items():
        blob = subprocess.check_output(["git", "show", "HEAD:" + name], cwd=ROOT, env=os.environ.copy())
        if hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError("Uncommitted experiment code or protocol: " + name)
    return h


def classical_identity(root):
    spec = read(root / "classics.json")
    if spec["fixed"] != fixed_spec(root) or spec["grid_sha256"] != sha256_file(root / "adaptive_grid.csv"):
        raise ValueError("Invalid conventional gain receipt")
    return {
        "parameters": {
            k: spec[k] for k in ("fixed", "adaptive", "multiplier_bounds", "expiry_ms", "calibration")
        },
        "sha256": {
            p: sha256_file(root / p)
            for p in ("fixed/winner.json", "fixed/trials.csv", "adaptive_grid.csv", "classics.json")
        },
    }


def roster(root):
    """No developer-defined substitutions at scoring time, even for the failed arms."""
    result = []
    for name in ("fixed", "adaptive"):
        result.append(
            {
                "experiment": "classics",
                "source": "none",
                "method": name,
                "seed": None,
                "origin": sha256_file(root / "classics.json"),
            }
        )
    sources = {}
    for exp, source, methods, seeds in PLAN:
        if source not in sources:
            _, _, _, receipt = load_cache(root / "data" / source)
            sources[source] = receipt["fingerprint"]
        base = root / exp / source
        for method, seed in itertools.product(methods, seeds):
            key = f"{method}_s{seed}"
            weights, digest = checkpoint(base, key, "best")
            run = read(base / key / "summary.json")
            model, _, stamp = load_policy(weights)
            if (
                run["best"]["sha256"] != digest
                or run["fingerprint"] != sources[source]
                or run["source"] != source
                or run["seed"] != seed
                or run["method"] != method
                or model.method != method
                or stamp["seed"] != seed
                or stamp["source"] != source
                or stamp["fingerprint"] != run["fingerprint"]
                or stamp["epoch"] != run["best"]["epoch"]
                or run["stop"] != "plateau_after_reduction"
                or run["last"]["epoch"] < run["reduced_at"] + 25
            ):
                raise ValueError("Unexpected training or selection provenance " + key)
            result.append(
                {
                    "experiment": exp,
                    "source": source,
                    "method": method,
                    "seed": seed,
                    "training": run["versions"],
                    "epoch": stamp["epoch"],
                    "origin": digest,
                    "model_sha256": model_digest(model),
                }
            )
    return sources, result


def declaration(root):
    work = root / "sealed"
    definition_path = work / "suite.json"
    cases, definition = expand(root, definition_path)
    inputs, policies = roster(root)
    release = {
        "schema": "fv04.frozen/1",
        "session_id": read(definition_path)["session_id"],
        "manifest_sha256_lf": LOCK,
        "expanded_sha256": sha256_file(definition_path),
        "stage9a_definition": definition,
        "files_sha256_lf": code_identity(),
        "n_scenarios": len(cases),
        "sources": inputs,
        "classics": classical_identity(root),
        "selection": "best by development only. Primary original main/sim seeds 42-44. "
        "Matched v2 shared/sim and training coverage repair shared/recovery reported alongside. "
        "All other contrasts, including 45-46, are sensitivity checks. "
        "No within-seed model switching. No interventions or post-holdout tuning.",
        "learned_candidate": "MLP-Summary (main/sim, 42, 43, 44; mirrored by shared/sim)",
        "estimand": "History-Summary, Late-Early, Summary-adaptive. First stops and coverage, "
        "then fixed-horizon measured MAE including 12 N for each missing decision. "
        "Preserve distinct model seeds and pair by trial. Average within contact then "
        "resample the 16 whole contacts with replacement, 20000 replicates, RNG 20261215.",
        "policies": policies,
    }
    return release, cases


def freeze(root):
    destination = root / "sealed/release.json"
    if destination.exists() or (root / "sealed/results").exists():
        raise FileExistsError("Registered or started evaluation. No amendments in place.")
    release, _ = declaration(root)
    save_json(destination, {"registration_commit": revision(), **release})
    print(
        f"Frozen {len(release['policies'])} controllers. No rollouts.", sha256_file(destination), flush=True
    )


def run_directory(root, item):
    return root / "sealed/results" / item["experiment"] / item["source"]


def status(root, item):
    directory = run_directory(root, item)
    suffix = item["method"] + ("" if item["seed"] is None else f"_s{item['seed']}")
    path = directory / (suffix + ".json")
    if not path.exists():
        return None
    r = read(path)
    if (
        r["policy_sha256"] != item["origin"]
        or r["role"] != "fv04-20261215-a"
        or r["n"] != 960
        or r["table_sha256"] != sha256_file(path.with_suffix(".csv"))
        or r["trace_sha256"] != sha256_file(path.with_suffix(".npz"))
    ):
        raise ValueError("Completed result changed: " + str(path))
    return {"receipt": path.relative_to(root).as_posix(), "sha256": sha256_file(path), "code": r["revision"]}


def one(root, item):
    torch.set_num_threads(1)
    cases, _ = expand(root, root / "sealed/suite.json")
    if status(root, item) is not None:
        raise FileExistsError("Never recompute a completed policy")
    method, seed = item["method"], item["seed"]
    base = None if seed is None else root / item["experiment"] / item["source"]
    record(root, run_directory(root, item), cases, base, method, seed, role="fv04-20261215-a")
    return status(root, item)


def evaluate(root, jobs, resume):
    release_path = root / "sealed/release.json"
    canonical = TASK / "RELEASE.json"
    tracked = subprocess.check_output(
        ["git", "show", "HEAD:" + canonical.relative_to(ROOT).as_posix()], cwd=ROOT, env=os.environ.copy()
    )
    if (
        not canonical.is_file()
        or read(canonical) != read(release_path)
        or json.loads(tracked) != read(release_path)
    ):
        raise ValueError("Commit the identical release before scoring")
    frozen = read(release_path)
    payload, _ = declaration(root)
    if {"registration_commit": frozen["registration_commit"], **payload} != frozen:
        raise ValueError("Changed code, checkpoints, data, gains or scoring after freeze")
    work = root / "sealed"
    if (work / "done.json").exists():
        raise FileExistsError("Completed, no second opening")
    start = work / "opened.json"
    if resume:
        if not start.exists() or read(start)["release_sha256"] != sha256_file(release_path):
            raise ValueError("No matching session to resume")
    elif start.exists() or (work / "results").exists():
        raise FileExistsError("Session already opened")
    else:
        save_json(start, {"release_sha256": sha256_file(release_path), "commit": revision()})
    policies = frozen["policies"]
    missing = [p for p in policies if status(root, p) is None]
    print(f"{len(missing)} of {len(policies)} to execute", flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for receipt in pool.map(one, itertools.repeat(root), missing):
            if not receipt:
                raise ValueError("Lost evaluation receipt")
    index = [status(root, p) for p in policies]
    if not all(index):
        raise ValueError("Missing evaluation")
    save_json(work / "done.json", {"registered": sha256_file(release_path), "results": index})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["freeze", "evaluate", "verify"])
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    root = args.root.resolve()
    torch.set_num_threads(1)
    if args.action == "freeze":
        freeze(root)
    elif args.action == "evaluate":
        evaluate(root, args.jobs, args.resume)
    else:
        frozen = read(root / "sealed/release.json")
        actual, _ = declaration(root)
        completed = read(root / "sealed/done.json")
        index = [status(root, p) for p in actual["policies"]]
        if (
            {"registration_commit": frozen["registration_commit"], **actual} != frozen
            or read(TASK / "RELEASE.json") != frozen
            or not all(index)
            or completed != {"registered": sha256_file(root / "sealed/release.json"), "results": index}
        ):
            raise ValueError("Locked evaluation did not reconcile")
        print("Verified", len(index), "complete receipts, tables and raw traces")


if __name__ == "__main__":
    main()
