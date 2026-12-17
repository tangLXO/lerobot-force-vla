"""Paired FV04 development simulations. No access to motors or Sensor devices."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import stage9a_benchmark as benchmark
from stage8_feedback import IncrementalIP
from stage8_feedback_protocol import GAINS, PROFILES, SETTINGS, scenarios

from lerobot.force_student.contact_simulation import (
    RAW_NS,
    SUBSTEPS,
    ContactBatch,
    ContactProfile,
    Trial,
)
from lerobot.force_student.pilot_data import sha256_file

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "research/tasks/FV-04-TRAIN-EVAL"


@cache
def benchmark_inputs():
    """The collection station must not require any previous experimental outputs."""
    protocol = benchmark.read(ROOT / "outputs/b601_stage9a/protocol.json")
    cfg = protocol["benchmark"]
    return protocol, cfg, benchmark.read(ROOT / cfg["local_slope_calibration"])["calibration"]


def __getattr__(name):
    """Keep the original imports for the offline benchmark scripts."""
    keys = ("PROTOCOL", "CFG", "CAL")
    if name not in keys:
        raise AttributeError(name)
    return benchmark_inputs()[keys.index(name)]


DEV_SEEDS = (91041, 91043, 91047)
SEPARATION = dict(zip(benchmark.CONTACT_AXES, (0.04, 0.08, 0.04, 0.15), strict=True))


def save_json(path, data):
    """Atomic writes let readers inspect checkpoints while training continues."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    tmp.replace(path)


def revision():
    """Record Git identity and check for a shadow import from another worktree."""
    import lerobot

    if Path(lerobot.__file__).resolve().parents[2] != ROOT:
        raise RuntimeError("This process imported LeRobot from a different worktree")
    # Windows C runtime drops empty variables when a dataset helper restores os.environ.
    # Preserve the complete mapping, including empty Git config values, for child processes.
    git = shutil.which("git")
    if not git:
        raise RuntimeError("Git is required to identify the capture revision")
    return subprocess.check_output(
        [git, "rev-parse", "HEAD"], cwd=ROOT, env=os.environ.copy(), text=True
    ).strip()


def development():
    return [
        Trial(p, 4.0, pulse, seed)
        for p in PROFILES
        if p.split == "dev"
        for pulse in (-1, 0, 1)
        for seed in DEV_SEEDS
    ]


def lock_suite(directory):
    """Generate once before training. Reading this manifest does not execute an evaluation."""
    rng = np.random.default_rng(2026121504)
    profiles = []
    for index in range(16):
        for _ in range(1000):
            k = float(rng.uniform(0.115, 0.38) if index < 8 else rng.uniform(0.42, 0.855))
            p = ContactProfile(
                f"new_{index:02}",
                "soft" if index < 8 else "firm",
                "test",
                k,
                float(rng.uniform(0.07, 0.52)),
                float(rng.uniform(0.035, 0.21)),
                float(rng.uniform(0.32, 0.9)),
                float(rng.uniform(0.033, 0.058)),
                int(rng.integers(3, 10)),
                float(rng.uniform(76, 99)),
                float(rng.uniform(0.024, 0.038)),
            )
            if all(
                any(
                    abs(getattr(p, key) - getattr(q, key)) >= threshold
                    for key, threshold in SEPARATION.items()
                )
                for q in PROFILES + profiles
            ):
                profiles.append(p)
                break
        else:
            raise ValueError("No distinct profile found")
    seeds = [int(i) for i in rng.choice(np.arange(5_000_000, 6_000_000), 5, replace=False)]
    suite = {
        "profiles": [asdict(p) for p in profiles],
        "seeds": seeds,
        "targets_N": [3.25, 4.5, 4.75, 5.75],
        "pulses": [-1, 0, 1],
        "contact_separation": SEPARATION,
        "role": "sealed_unknown_contact",
        "session_id": "fv04-20261215-a",
    }
    path = directory / "locked.json"
    if path.exists() and benchmark.read(path) != suite:
        raise ValueError("Locked suite changed")
    if not path.exists():
        save_json(path, suite)
    print("Locked, no rollouts", len(profiles) * len(seeds) * 12, sha256_file(path))


def selection(table):
    """Same ordering of failures and costs used by Stage 9A."""
    d = table[table.pulse_attempt]
    failure = ~d.pre_stable | d.protection | ~d.end_stable | (d.departed & ~d.recovered)
    return [
        float(table.protection.mean()),
        float((~table.pre_stable).mean()),
        float(failure.mean()),
        float(
            table.mae_planned_penalized_N.mean()
            + 0.002 * table.command_travel_deg.mean()
            + 0.035 * table.max_overshoot_N.mean()
        ),
    ]


def fixed_spec(root):
    receipt = benchmark.read(root / "fixed/winner.json")
    protocol, cfg, _ = benchmark_inputs()
    digest = benchmark.evaluation_digest(cfg, protocol["response"], include_winner=False)
    if receipt["selection_definition_sha256"] != digest or receipt["trial_table_sha256"] != sha256_file(
        root / "fixed/trials.csv"
    ):
        raise ValueError("Fixed gain receipt mismatch")
    chosen = receipt["selected"]
    return [chosen["kp"], chosen["ki"]]


def tune_adaptive(root):
    """Fit the baseline gains of the actual adaptive policy, retaining the historical C2 arm."""
    start = time.perf_counter()
    code = revision()
    trials = scenarios("tuning")
    fixed = fixed_spec(root)
    _, bench_cfg, bench_cal = benchmark_inputs()
    calibration = benchmark.calibrate(bench_cfg, fixed, bench_cal)
    ref = calibration["reference_N_per_deg"]
    scores = []
    rows = []
    for index, pair in enumerate(GAINS):
        ip = benchmark.AdaptiveIP(len(trials), pair, ref, bench_cal, bench_cfg)
        table = pd.DataFrame(benchmark.simulate(trials, ip, bench_cfg))
        scores.append({"index": index, "base": list(pair), "objective": selection(table)})
        rows.append(table.assign(grid_index=index, kp=pair[0], ki=pair[1]))
        if (index + 1) % 8 == 0:
            print("Adaptive", index + 1, "of", len(GAINS), round(time.perf_counter() - start, 2), flush=True)
    path = root / "adaptive_grid.csv"
    pd.concat(rows).to_csv(path, index=False)
    spec = {
        "fixed": fixed,
        "calibration": calibration,
        "grid": scores,
        "adaptive": min(scores, key=lambda r: (r["objective"], r["index"]))["base"],
        "version": code,
        "elapsed_s": time.perf_counter() - start,
        "cases": len(trials),
        "grid_sha256": sha256_file(path),
        "multiplier_bounds": bench_cfg["adaptive_multiplier_bounds"],
        "expiry_ms": bench_cfg["estimate_expiry_ms"],
    }
    save_json(root / "classics.json", spec)
    print("Fixed and adaptive bases", fixed, spec["adaptive"], "reference", ref)


def controller(name, n, spec):
    if name == "fixed":
        return IncrementalIP(np.tile(spec[name], (n, 1)))
    if name not in {"adaptive", "stage9_C2"}:
        raise ValueError(name)
    _, bench_cfg, bench_cal = benchmark_inputs()
    return benchmark.AdaptiveIP(
        n,
        spec["fixed" if name == "stage9_C2" else "adaptive"],
        spec["calibration"]["reference_N_per_deg"],
        bench_cal,
        bench_cfg,
    )


def phase(tick, target, force, settled):
    """Diagnostic labels only. Mark the timed disturbance separately from the measured deviation."""
    _, bench_cfg, _ = benchmark_inputs()
    d = force - target
    return np.select(
        [~settled, d < -bench_cfg["band_N"], d > bench_cfg["band_N"]],
        ["loading", "underforce_recovery", "overforce_correction"],
        default="stable_hold",
    )


def rollout(cases, policy, *, traces=False):
    """Call the controller at each decision and score only measured post-action readings."""
    _, bench_cfg, _ = benchmark_inputs()
    plant = ContactBatch(cases, SETTINGS)
    n, ticks = plant.size, SETTINGS.ticks
    delta = np.zeros((ticks, n))
    raw = np.zeros((n, ticks * SUBSTEPS, 2), dtype=np.float32)
    metadata = {}
    if traces:
        for k in (
            "proposal",
            "reference",
            "angle_pre",
            "previous",
            "left_pre",
            "right_pre",
            "factor",
            "new_slope",
            "usable",
            "active",
            "clipped",
        ):
            metadata[k] = np.zeros_like(delta)
    counts = np.zeros((n, 5), dtype=int)
    adaptive = isinstance(policy, benchmark.AdaptiveIP)
    for t in range(ticks):
        b = plant.observation()
        proposed = policy(b)
        factor = np.ones(n)
        if adaptive:
            factor = policy.ip.ki / policy.base[1]
            changed = abs(factor - 1) > 1e-10
            counts[:, 0] += plant.active & policy.valid
            counts[:, 1] += plant.active & policy.usable
            counts[:, 2] += plant.active & changed
            counts[:, 3] += plant.active & ~policy.usable
            counts[:, 4] += plant.active
        if traces:
            for k, a in (
                ("proposal", proposed),
                ("previous", b.prev_command_close_deg),
                ("angle_pre", b.measured_close_deg),
                ("left_pre", b.force_now[:, 0]),
                ("right_pre", b.force_now[:, 1]),
                ("factor", factor),
            ):
                metadata[k][t] = a
            if adaptive:
                metadata["new_slope"][t] = policy.valid
                metadata["usable"][t] = policy.usable
        r = plant.advance(proposed)
        delta[t] = r["delta"]
        if traces:
            for k in ("reference", "active", "clipped"):
                metadata[k][t] = r[k]
        raw[:, t * SUBSTEPS : (t + 1) * SUBSTEPS] = plant.observation().force[:, -SUBSTEPS:]
    raw_times = np.arange(1, ticks * SUBSTEPS + 1, dtype=np.int64) * RAW_NS
    clocks = raw_times[SUBSTEPS - 1 :: SUBSTEPS]
    obs = raw[:, SUBSTEPS - 1 :: SUBSTEPS].mean(2)
    rows = []
    for i, c in enumerate(cases):
        hit = np.flatnonzero(raw[i].max(1) > SETTINGS.finger_limit_n)
        if (int(hit[0]) // SUBSTEPS if len(hit) else -1) != plant.stop_tick[i]:
            raise ValueError("Native protection trigger mismatch")
        valid = clocks <= (raw_times[hit[0]] if len(hit) else clocks[-1])
        scores = benchmark.score(c, clocks, obs[i], raw_times, raw[i], delta[:, i], valid, bench_cfg)
        hold = valid & (clocks > 1_000_000_000)
        err = abs(obs[i].astype(float) - c.target_n)
        name = c.profile.name
        row = {
            "case": i,
            "profile": name,
            "family": c.profile.family,
            "contact": c.profile.split,
            "target_N": c.target_n,
            "force_set": "seen"
            if c.target_n in (3.0, 5.0)
            else "interpolation"
            if 3 < c.target_n < 5
            else "extrapolation",
            "pulse": c.pulse_sign,
            "seed": c.seed,
            **scores,
            "hold_valid_ticks": int(hold.sum()),
            "hold_observed_N": float(err[hold].mean()) if hold.any() else None,
            "accepted_steps": int(plant.stop_tick[i] + 1) if len(hit) else ticks,
            "hold_planned_N": float((err[hold].sum() + SETTINGS.finger_limit_n * (200 - hold.sum())) / 200),
            "build_ok": scores["build_confirm_s"] is not None,
            "penalty_ticks": ticks - int(valid.sum()),
        }
        if traces:
            active = metadata["active"][:, i].astype(bool)
            row.update(
                clips=int(metadata["clipped"][:, i].sum()),
                peak_proposed_deg=float(abs(metadata["proposal"][active, i]).max()),
                peak_accepted_deg=float(abs(delta[active, i]).max()),
            )
        if adaptive:
            row.update(
                zip(
                    (
                        "valid_estimates",
                        "usable_estimates",
                        "multiplier_changes",
                        "fallback",
                        "adaptive_ticks",
                    ),
                    counts[i].tolist(),
                    strict=True,
                )
            )
        rows.append(row)
    if traces:
        metadata.update(measured=obs.T, raw=raw, delta=delta)
    return pd.DataFrame(rows), metadata


def compare_classics(root):
    code = revision()
    spec = benchmark.read(root / "classics.json")
    cases = scenarios("evaluation")
    frames = []
    for method in ("fixed", "adaptive", "stage9_C2"):
        if method == "stage9_C2" and spec["fixed"] == spec["adaptive"]:
            continue
        policy = controller(method, len(cases), spec)
        table, traces = rollout(cases, policy, traces=True)
        table["method"] = method
        np.savez_compressed(root / f"{method}.npz", **traces)
        frames.append(table)
        print(
            method,
            table.mae_planned_penalized_N.mean(),
            table.protection.sum(),
            table.build_ok.sum(),
            flush=True,
        )
    pd.concat(frames).to_csv(root / "classical.csv", index=False)
    save_json(root / "classical_run.json", {"revision": code, "sha256": sha256_file(root / "classical.csv")})


def suite_digest(path):
    """Make the suite digest independent of Git checkout line endings."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
