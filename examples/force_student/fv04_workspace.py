"""Post-handover software stress test with an 8 degree/s rate cap, varying openings and small actions.

These are assumed plants for development. No new evaluations of the frozen 960 scenarios or live sessions.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import CAL, CFG, ROOT, benchmark, revision, save_json
from fv04_evaluate import checkpoint
from stage8_feedback import IncrementalIP
from stage8_feedback_protocol import GAINS

from lerobot.force_student.contact_simulation import (
    CONTROL_NS,
    RAW_NS,
    SUBSTEPS,
    WARM_TICKS,
    ContactBatch,
    ContactProfile,
    SimSettings,
    Trial,
)
from lerobot.force_student.fv04 import METHODS, features, load_policy
from lerobot.force_student.pilot_data import sha256_file

CONFIG = SimSettings(
    ticks=150,
    pulse_start_s=1.8,
    pulse_end_s=2.25,
    surface_displacement_deg=0.45,
    lower_angle_deg=-270,
    upper_angle_deg=-100,
    max_increment_deg=0.16,
    finger_limit_n=6.0,
    band_n=0.25,
)
BAND = 0.25
RATE = 0.16
STEP = 0.021856938854460335
# stiffness, curvature, relaxation fraction, relaxation time, servo, raw delay, sensor noise
DATA = {
    "train": [
        (0.47, 0.12, 0.08, 0.4, 0.055, 2, 0.006),
        (0.65, 0.20, 0.12, 0.55, 0.086, 6, 0.014),
        (0.91, 0.08, 0.06, 0.5, 0.10, 4, 0.008),
        (1.13, 0.10, 0.10, 0.72, 0.045, 5, 0.004),
    ],
    "dev": [(0.58, 0.18, 0.07, 0.62, 0.072, 3, 0.01), (0.99, 0.15, 0.13, 0.53, 0.09, 5, 0.008)],
    "check": [
        (0.45, 0.19, 0.12, 0.68, 0.094, 6, 0.016),
        (0.55, 0.09, 0.06, 0.43, 0.048, 4, 0.010),
        (0.69, 0.11, 0.15, 0.6, 0.125, 7, 0.008),
        (0.81, 0.17, 0.09, 0.53, 0.052, 3, 0.012),
        (1.08, 0.16, 0.1, 0.4, 0.082, 4, 0.007),
        (1.20, 0.09, 0.11, 0.65, 0.065, 5, 0.004),
    ],
}


@dataclass(frozen=True)
class Condition:
    trial: Trial
    initial: float
    age: int
    opening: float
    cold: bool | None = None


def cases(part):
    kernel = {"tune": "train", "calibrate": "train"}.get(part, part)
    goals, initial, seeds = {
        "train": ([1.5, 3.0, 5.0], [0.22, 1.70], [701, 702, 703]),
        "dev": ([2.3, 4.0], [0.22, 1.70], [714, 715]),
        "tune": ([1.5, 3.0, 5.0], [0.22, 1.70], [719]),
        "calibrate": ([3.0], [0.22], [721]),
        "check": ([1.75, 2.0, 2.65, 3.0, 4.25, 5.0], [0.22, 1.70], [732, 733, 734, 735]),
    }[part]
    rows = []
    for i, (k, c, r, t, v, d, s) in enumerate(DATA[kernel]):
        p = ContactProfile(f"{kernel}_{i}", "soft" if k < 0.8 else "firm", kernel, k, c, r, t, v, d, 48.0, s)
        for target, load, j, pulse in itertools.product(goals, initial, range(len(seeds)), (-1, 0, 1)):
            seed = seeds[j]
            # Opening and position readback phase vary without using the commanded force.
            z = np.random.default_rng(seed * 100 + i * 7 + round(10 * load))
            age = int((i + j + int(load > 1)) % 4)
            angle = float(z.uniform(-249, -155))
            if part == "check" and j == 0:
                angle = -244.92
            if part == "calibrate" and pulse:
                continue
            rows.append(Condition(Trial(p, target, pulse, seed), load, [0, 1, 5, 7][age], angle))
    return rows


class Workcell(ContactBatch):
    """Original force dynamics, with a re-originated initial equilibrium and quantized measured positions."""

    def __init__(self, conditions):
        trials = [q.trial for q in conditions]
        super().__init__(trials, CONFIG)
        initial = np.array([q.initial for q in conditions])
        self.q = np.array([q.opening for q in conditions])
        self.reference = self.q.copy()
        self.mean_force = initial
        self.memory = (2 * initial / self.k) / (1 + np.sqrt(1 + self.curve * initial / (5 * self.k)))
        self.surface = self.q - self.memory
        self.imbalance *= 0.2
        warm = slice(0, self._raw + 1)
        self._q_hist[:, warm] = self.q[:, None]
        self._ref_hist[:, warm] = self.reference[:, None]
        self._cmd[:, : self._tick] = self.reference[:, None]
        self._force_hist[:, warm] = (
            self._finger_load()[:, None, :]
            + self.noise_sd[:, None, None] * self.innovations[self.seed_index, warm]
        )
        self.age = np.array([q.age for q in conditions])
        self.cold = np.array(
            [
                j % 2 != 0 if x.cold is None else x.cold
                for j, x in zip(self.seed_index, conditions, strict=True)
            ]
        )

    def observation(self, back_ticks=0):
        b = super().observation(back_ticks)
        raw = (self._tick - back_ticks) * SUBSTEPS
        ix = raw - self.age[:, None] - np.arange(9, -1, -1)[None, :] * SUBSTEPS
        position = np.rint(self._q_hist[self.row[:, None], ix] / STEP) * STEP
        times = self.clock_offset_ns + ix * RAW_NS
        # A pure prior alignment succeeded one decision before the first learned proposal.
        # Alternate between cold and fully populated histories without padding.
        warm = ~self.cold
        boundary = self.clock_offset_ns + (WARM_TICKS - 1) * CONTROL_NS

        def allow(clk):
            return warm[:, None] | (clk >= boundary - 19_000_000)

        return replace(
            b,
            position=position,
            position_time_ns=times,
            measured_close_deg=position[:, -1],
            position_mask=allow(times),
            force_mask=allow(b.force_time_ns),
            command_mask=allow(b.command_time_ns),
        )


def policy(method, n, gains, ref):
    if method == "fixed":
        return IncrementalIP(np.tile(gains, (n, 1)))
    if method == "adaptive":
        return benchmark.AdaptiveIP(n, gains, ref, CAL, CFG)
    raise ValueError("Unknown classic")


def run(cases_, predict, *, collect=False, trace=False):
    env = Workcell(cases_)
    n = len(cases_)
    goal = env.target
    history = []
    y = []
    proposal = []
    measured = []
    native = []
    angle = []
    control = []
    count = np.zeros((n, 4), dtype=np.int32)
    for _ in range(CONFIG.ticks):
        b = env.observation()
        history.append(features(b) if collect else None)
        pred = predict(b)
        if isinstance(predict, benchmark.AdaptiveIP):
            factor = predict.ip.ki / predict.base[1]
            count[:, 0] += env.active & predict.valid
            count[:, 1] += env.active & predict.usable
            count[:, 2] += env.active & (abs(factor - 1) > 1e-10)
        # Limit motion only from what is known before this decision. Same cap for every arm.
        prev = b.prev_command_close_deg
        box = np.clip(prev + np.clip(pred, -RATE, RATE), b.measured_close_deg - 1, b.measured_close_deg + 1)
        was_active = env.active.copy()
        result = env.advance(box - prev)
        if isinstance(predict, benchmark.AdaptiveIP):
            # Hold past observations and state fixed. Measure actual actuator opportunity at this tick.
            plain = np.clip(
                prev + np.clip(pred / factor, -RATE, RATE), b.measured_close_deg - 1, b.measured_close_deg + 1
            )
            plain = (
                np.clip(
                    prev + np.clip(plain - prev, -RATE, RATE), CONFIG.lower_angle_deg, CONFIG.upper_angle_deg
                )
                - prev
            )
            count[:, 3] += was_active & (abs(plain - result["delta"]) > 1e-10)
        y.append(result["delta"])
        proposal.append(pred)
        control.append(result["reference"])
        angle.append(b.measured_close_deg)
        measured.append(b.force_now.mean(1))
        native.append(env._force_hist[:, env._raw - SUBSTEPS + 1 : env._raw + 1].copy())
    delta = np.array(y)
    proposed = np.array(proposal)
    raw = np.concatenate(native, axis=1)
    hit = raw.max(2) > CONFIG.finger_limit_n
    lengths = np.where(hit.any(1), hit.argmax(1) + 1, raw.shape[1])
    valid = np.arange(raw.shape[1])[None, :] < lengths[:, None]
    act = np.arange(CONFIG.ticks)[:, None] < ((lengths + 7) // 8)
    avg = raw.mean(2)
    err = abs(avg - goal[:, None])
    inside = (err <= BAND) & valid
    penalty = np.where(valid, err, 6.0)
    now = np.arange(1, raw.shape[1] + 1) * 0.0025
    prior = now < CONFIG.pulse_start_s
    # 161 consecutive native observations span 400 ms including both endpoints.
    runlen = np.cumsum(inside[:, prior], axis=1, dtype=np.int32)
    padded = np.pad(runlen, ((0, 0), (1, 0)))
    dwells = padded[:, 161:] - padded[:, :-161] == 161
    built = dwells.any(1)
    confirm = np.where(built, (dwells.argmax(1) + 161) * 0.0025, np.nan)
    early = now <= 1.0
    last = now > 2.5
    table = pd.DataFrame(
        {
            "case": np.arange(n),
            "contact": [s.trial.profile.name for s in cases_],
            "goal_N": goal,
            "initial_N": [s.initial for s in cases_],
            "pulse": env.pulse_sign,
            "noise_seed": [s.trial.seed for s in cases_],
            "opening": [s.opening for s in cases_],
            "position_age_ms": 0.5 + env.age * 2.5,
            "cold": env.cold,
            "stops": hit.any(1),
            "built": built,
            "confirm_s": confirm,
            "complete": ~hit.any(1),
            "mae_N": penalty.mean(1),
            "hold_N": penalty[:, ~early].mean(1),
            "early_N": penalty[:, early].mean(1),
            "tail_N": penalty[:, last].mean(1),
            "signed_tail_N": np.where(hit.any(1), np.nan, avg[:, last].mean(1) - goal),
            "coverage": valid.mean(1),
            "band": inside.mean(1),
            "tight_band": ((err <= 0.04) & valid).mean(1),
            "clips": ((abs(proposed - delta) > 1e-8) & act).sum(0),
            "end_stable": inside[:, -161:].all(1),
            "peak_finger_N": np.where(valid, raw.max(2), 0.0).max(1),
            "travel_deg": abs(delta).sum(0),
            "new_estimates": count[:, 0],
            "usable": count[:, 1],
            "changes": count[:, 2],
            "changed_after_limits": count[:, 3],
            "active_decisions": act.sum(0),
        }
    )
    arrays = {"delta": delta, "proposed": proposed}
    if collect:
        arrays.update(x=np.stack(history), measured=np.array(measured))
    if trace:
        arrays.update(raw=raw, angle=np.array(angle), reference=np.array(control))
    return table, arrays


def objective(t):
    return [int(t.stops.sum()), int((~t.built).sum()), int((~t.end_stable).sum()), float(t.mae_N.mean())]


def select(root):
    dest = root / "workspace"
    dest.mkdir(exist_ok=False)
    trials = cases("tune")
    table = []
    started = time.perf_counter()
    info = {"revision": revision(), "tune_trials": len(trials)}
    reference = None
    for name in ("fixed", "adaptive"):
        for i, pair in enumerate(GAINS):
            pred = policy(name, len(trials), pair, reference)
            t, _ = run(trials, pred)
            table.append({"method": name, "index": i, "pair": list(pair), "objective": objective(t)})
            if (i + 1) % 16 == 0:
                print(name, i + 1, round(time.perf_counter() - started, 1), flush=True)
        winner = min([w for w in table if w["method"] == name], key=lambda w: w["objective"])
        info[name] = winner
        if name == "fixed":
            train = cases("calibrate")
            plant = Workcell(train)
            controller = policy("fixed", len(train), winner["pair"], None)
            values = []
            for _ in range(CONFIG.ticks):
                b = plant.observation()
                values.extend(benchmark.estimated_slopes(b, CAL))
                pred = controller(b)
                prev = b.prev_command_close_deg
                plant.advance(
                    np.clip(
                        prev + np.clip(pred, -RATE, RATE), b.measured_close_deg - 1, b.measured_close_deg + 1
                    )
                    - prev
                )
            slope = np.array(values)
            valid = slope[np.isfinite(slope) & (slope > 0)]
            if not len(valid):
                raise ValueError("No slope evidence")
            reference = float(np.median(valid))
            info["reference"] = reference
            info["valid_slopes"] = len(valid)
    info.update(trials=table, seconds=time.perf_counter() - started)
    save_json(dest / "tuning.json", info)
    print("Winners", info["fixed"], info["adaptive"], info["reference"], flush=True)


def prepare(root):
    from fv04_data import checked_cache

    data = root / "workspace/tuning.json"
    tune = json.loads(data.read_bytes())
    x = []
    table = []
    counts = {}
    for part in ("train", "dev"):
        cond = cases(part)
        net = policy("fixed", len(cond), tune["fixed"]["pair"], tune["reference"])
        scores, arrays = run(cond, net, collect=True)
        if scores.stops.sum() or not scores.complete.all():
            raise ValueError("Protected Teacher trial")
        counts[part] = objective(scores)
        scores.to_csv(root / f"workspace/teacher_{part}.csv", index=False)
        m = arrays["measured"]
        for i, c in enumerate(cond):
            t = c.trial
            signed = m[:, i] - t.target_n
            dwell = np.convolve(abs(signed) <= BAND, np.ones(21), mode="full")[: len(signed)]
            built = np.maximum.accumulate(dwell == 21)
            phase = np.select(
                [~built, signed < -BAND, signed > BAND],
                ["loading", "underforce_recovery", "overforce_correction"],
                default="stable_hold",
            )
            table.append(
                pd.DataFrame(
                    {
                        "run_uid": f"bounded_{part}_{i}",
                        "split": part,
                        "profile": t.profile.name,
                        "phase": phase,
                        "target_N": t.target_n,
                        "tick_id": np.arange(CONFIG.ticks),
                        "delta_deg": arrays["delta"][:, i],
                        "proposal_deg": arrays["proposed"][:, i],
                        "initial_N": c.initial,
                        "opening": c.opening,
                        "pulse": t.pulse_sign,
                        "seed": t.seed,
                    }
                )
            )
            x.append(arrays["x"][:, i, :])
    checked_cache(
        root / "data/workspace",
        np.concatenate(x),
        pd.concat(table),
        {
            "source": "workspace",
            "counts_by_trial": counts,
            "gains": tune["fixed"]["pair"],
            "teacher": "retuned fixed IP",
            "tune_sha256": sha256_file(data),
        },
    )


def validate_workspace(net):
    table, _ = run(cases("dev"), net.predict_batch)
    losses = objective(table)
    metrics = {
        "dev_protection": losses[0],
        "dev_build": int(table.built.sum()),
        "dev_mae_N": losses[-1],
        "dev_band": float(table.band.mean()),
        "dev_pre_stable": int(table.built.sum()),
    }
    return losses, metrics


def compare(root, out):
    document = json.loads((root / "workspace/tuning.json").read_bytes())
    hold = cases("check")
    results = []
    checks = []
    out.mkdir(parents=True, exist_ok=False)
    for source in ["classic", "pilot", "shared_sim", "workspace"]:
        if source == "classic":
            jobs = [(m, 0) for m in ("fixed", "adaptive")]
        else:
            jobs = list(itertools.product(METHODS, (42,) if source == "pilot" else (42, 43, 44)))
        for method, seed in jobs:
            filename = f"{source}_{method}_{seed}"
            if source == "classic":
                pred = policy(method, len(hold), document[method]["pair"], document["reference"])
                sha = sha256_file(root / "workspace/tuning.json")
            else:
                group = "main" if source == "pilot" and method in ("MLP-Current", "MLP-Summary") else "shared"
                src = "sim" if source == "shared_sim" else source
                path, sha = checkpoint(root / group / src, f"{method}_s{seed}", "best")
                net, _, _ = load_policy(path)
                pred = net.predict_batch
            table, arrays = run(hold, pred, trace=True)
            table = table.assign(method=method, source=source, train_seed=seed, policy_sha256=sha)
            target = out / f"{filename}.npz"
            np.savez_compressed(target, **arrays)
            results.append(table)
            checks.append({"name": filename, "sha256": sha256_file(target), "weight": sha})
            print(filename, objective(table), flush=True)
    results = pd.concat(results)
    dest = out / "trials.csv"
    results.to_csv(dest, index=False)
    for field in ("goal_N", "train_seed", "initial_N", "cold", "contact", "pulse", "position_age_ms", "ALL"):
        keys = ["source", "method"] + ([] if field == "ALL" else [field])
        small = results.groupby(keys).agg(
            n=("case", "size"),
            stops=("stops", "sum"),
            built=("built", "sum"),
            stable=("end_stable", "sum"),
            planned=("mae_N", "mean"),
            tail=("tail_N", "mean"),
            band=("band", "mean"),
            tight=("tight_band", "mean"),
            hold=("hold_N", "mean"),
            max_finger_N=("peak_finger_N", "max"),
            clips=("clips", "sum"),
            changed=("changes", "sum"),
            decisions=("active_decisions", "sum"),
        )
        small.to_csv(out / f"{field}.csv")
    save_json(out / "index.json", {"code": revision(), "trials_sha256": sha256_file(dest), "results": checks})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["tune", "prepare", "compare"])
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.mode == "tune":
        select(args.root)
    elif args.mode == "prepare":
        prepare(args.root)
    else:
        compare(args.root, args.root / "workspace/comparison")


if __name__ == "__main__":
    main()
