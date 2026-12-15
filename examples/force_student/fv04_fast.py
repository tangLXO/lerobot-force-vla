"""Additional development study with approach, measured reset and deployment-scale timestamps.

This module has no physical mode and contains only assumed simulated dynamics. It never reuses the
previously sealed cases or selects a controller from a physical episode.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import CAL, ROOT, benchmark, revision, save_json
from fv04_data import checked_cache
from fv04_workspace import DATA, STEP, policy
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
from lerobot.force_student.fv04 import features
from lerobot.force_student.pilot_data import sha256_file

LIMIT = 14.709975
BAND = 0.25
TARGET_TICKS = 150
WARM = WARM_TICKS * SUBSTEPS
CFG = SimSettings(
    ticks=TARGET_TICKS,
    pulse_start_s=1.8,
    pulse_end_s=2.25,
    surface_displacement_deg=0.45,
    lower_angle_deg=-270.0,
    upper_angle_deg=0.0,
    max_increment_deg=60.0,
    finger_limit_n=LIMIT,
    band_n=BAND,
)
SOURCES = ("open_fixed", "open_adaptive")
NS = 1_000_000_000


@dataclass(frozen=True)
class Start:
    trial: Trial
    surface: float
    gap: float
    age_ns: int
    phase_ns: int
    write_ns: int
    original_clock: bool = False
    approach_age_ns: int | None = None


def design(part, *, original_clock=False):
    params = {
        "calibrate": ([3.0], (817,), (3.0,), (0,)),
        "tune": ([1.5, 3.0, 5.0], (819,), (3.0, 16.0), (-1, 0, 1)),
        "train": ([1.5, 3.0, 5.0], (821, 822, 823), (3.0, 16.0), (-1, 0, 1)),
        "dev": ([2.3, 4.0], (824, 825), (3.0, 16.0), (-1, 0, 1)),
        "check": ([2.0, 3.0, 4.25, 5.0, 5.75], (826, 827, 828, 829), (3.0, 16.0), (-1, 0, 1)),
    }
    targets, seeds, gaps, pulses = params[part]
    kernel = "train" if part in ("calibrate", "tune") else part
    items = []
    for i, (k, c, r, t, v, d, s) in enumerate(DATA[kernel]):
        profile = ContactProfile(
            f"{kernel}_{i}", "soft" if k < 0.8 else "firm", kernel, k, c, r, t, v, d, 48.0, s
        )
        for target, gap, j, pulse in itertools.product(targets, gaps, range(len(seeds)), pulses):
            seed = seeds[j]
            rng = np.random.default_rng(113 * seed + 317 * i + int(gap))
            surface = float(rng.uniform(-251, -166))
            if j == 0 and part == "check":
                surface = -239.3
            slot = (j + i + int(gap > 4)) % 4
            age = (50_000, 480_000, 3_000_000, 14_950_000)[slot]
            phase = int(rng.integers(300_000, 2_480_000))
            write = int(rng.integers(950_000, 4_300_000))
            if not original_clock:
                # The modeled target must exist by the start of its first driven substep.
                write = min(write, d * RAW_NS - phase - 1)
            items.append(
                Start(Trial(profile, target, pulse, seed), surface, gap, age, phase, write, original_clock)
            )
    return tuple(items)


def closed_position(q):
    return np.rint(q / STEP) * STEP


class Station(ContactBatch):
    """First-order servo and delayed reference. Clocks are constant per trajectory and differ across cases."""

    def __init__(self, cases, *, approach=False):
        self.cases = cases
        super().__init__([c.trial for c in cases], CFG, initial_gap_deg=1.0)
        if len({c.original_clock for c in cases}) != 1:
            raise ValueError("Cannot mix clock versions within an environment")
        self.original_clock = cases[0].original_clock
        self.age = np.array([c.age_ns for c in cases], dtype=np.int64)
        self.before_age = np.array(
            [c.age_ns if c.approach_age_ns is None else c.approach_age_ns for c in cases], dtype=np.int64
        )
        self.phase = np.array([c.phase_ns for c in cases], dtype=np.int64)
        self.write = np.array([c.write_ns for c in cases], dtype=np.int64)
        self.surface = np.array([c.surface for c in cases])
        self.imbalance *= 0.2
        self.q = self.surface - np.array([c.gap for c in cases])
        self.reference = self.q.copy()
        self._cmd[:, :WARM_TICKS] = self.q[:, None]
        self._q_hist[:, : WARM + 1] = self._ref_hist[:, : WARM + 1] = self.q[:, None]
        self.begin = np.full(len(cases), WARM_TICKS, dtype=int)
        self.onset = np.zeros(len(cases), dtype=int)
        if not self.original_clock and (
            np.any(self.delay < 1)
            or np.any(self.delay * RAW_NS < self.phase + self.write)
            or np.any(self.phase < 200_000)
            or np.any(self.phase >= RAW_NS)
            or np.any(np.maximum(self.age, self.before_age) >= CONTROL_NS)
            or np.any(np.minimum(self.age, self.before_age) < 0)
        ):
            raise ValueError("Clock, servo delay or previous readback age is inconsistent")
        self.initialized = approach
        if not approach:
            self.approach()

    def measured(self, relative_ns):
        """Sample the servo at receipt time from its last state and known delayed target.

        The reference takes effect at the first simulation boundary following its modeled delay,
        never before the submitted write. The current candidate is unavailable.
        """
        ix, remainder = np.divmod(relative_ns, RAW_NS)
        if ix.max() > self._raw or ix.min() < 0:
            raise ValueError("Measurement outside the integrated past")
        q = self._q_hist[self.row[:, None], ix]
        if self.original_clock:
            return closed_position(q)
        delayed_index = ix + 1 - self.delay[:, None]
        if delayed_index.max() > self._raw or delayed_index.min() < 0:
            raise ValueError("Position receipt needs an unobserved target")
        driven = self._ref_hist[self.row[:, None], delayed_index]
        fraction = remainder / RAW_NS
        alpha = -np.expm1(fraction * np.log1p(-self.servo_alpha[:, None]))
        step = fraction * self.max_step[:, None]
        return closed_position(q + np.clip(alpha * (driven - q), -step, step))

    def snapshot_angle(self, raw):
        # Only the pre-contact profile is in effect until the reset has been committed.
        return self.measured((raw * RAW_NS + self.phase - self.before_age)[:, None])[:, 0]

    def approach(self):
        """Keep prefix rows acquired by 100 deg/s closure, followed by a pure measured reset.

        Shift each independent prefix to a common feedback tick, including actuator delay buffers.
        Only the subsequent noise sequence is restarted, with an independent paired seed.
        """
        pre = Station(self.cases, approach=True)
        # Prefix and post-reset innovations must be independent. Pulse starts well after all resets.
        prefix = np.stack(
            [
                np.random.default_rng(200_000 + int(s)).normal(size=pre.innovations.shape[1:])
                for s in np.unique([c.trial.seed for c in self.cases])
            ]
        )
        pre.innovations = prefix.astype("f4")
        pre._force_hist[:, : WARM + 1] = (
            pre.noise_sd[:, None, None] * pre.innovations[pre.seed_index, : WARM + 1]
        )
        self.reset_force = np.empty(self.size)
        self.reset_delta = np.empty(self.size)
        self.approach_steps = np.zeros(self.size, dtype=int)
        self.reset_residual = np.empty(self.size)
        ready = np.zeros(self.size, dtype=bool)
        for i in range(50):
            mean = pre._force_hist[:, pre._raw].astype(float).mean(1)
            reset = (mean >= 0.1) & ~ready
            now = pre.snapshot_angle(pre._raw)
            delta = np.where(reset, np.minimum(now - pre.reference, 0), 2.0)
            result = pre.advance(np.where(ready, 0.0, delta))
            if not pre.active[~ready].all():
                raise ValueError("Peak during common approach")
            if reset.any():
                idx = np.flatnonzero(reset)
                # Reset was based on the observation before these eight new raw samples.
                self.approach_steps[idx] = i
                self.begin[idx] = WARM_TICKS - (i + 1)
                self.reset_force[idx] = mean[idx]
                self.reset_delta[idx] = result["delta"][idx]
                self.reset_residual[idx] = result["reference"][idx] - now[idx]
                for name in ("q", "reference", "memory", "mean_force"):
                    getattr(self, name)[idx] = getattr(pre, name)[idx]
                for name in ("_q_hist", "_force_hist", "_ref_hist"):
                    getattr(self, name)[idx, : WARM + 1] = getattr(pre, name)[
                        idx, pre._raw - WARM : pre._raw + 1
                    ]
                for name in ("_cmd", "_deltas"):
                    getattr(self, name)[idx, :WARM_TICKS] = getattr(pre, name)[
                        idx, pre._tick - WARM_TICKS : pre._tick
                    ]
                f = pre._force_hist[idx, WARM : pre._raw + 1].astype(float).mean(2)
                self.onset[idx] = np.argmax(f >= 0.1, axis=1) + WARM - pre._raw
                ready[idx] = True
            if ready.all():
                break
        if not ready.all() or (self.onset > -SUBSTEPS).any() or (self.onset < -WARM).any():
            raise ValueError("No witnessed onset and reset")
        self.initialized = True

    def observation(self, back_ticks=0):
        if back_ticks:
            raise ValueError("Use the recorded observations for replay")
        b = super().observation()
        tick = self._tick
        anchor = self.clock_offset_ns + tick * CONTROL_NS + self.phase
        offset = np.arange(9, -1, -1) * CONTROL_NS
        observed_at = anchor[:, None] - offset
        before = tick - np.arange(9, -1, -1) < WARM_TICKS
        ages = np.where(before, self.before_age[:, None], self.age[:, None])
        pstamp = observed_at - ages
        q = self.measured(pstamp - self.clock_offset_ns)
        cstamp = anchor[:, None] - offset - CONTROL_NS + self.write[:, None]
        start = self.clock_offset_ns + self.begin * CONTROL_NS + self.phase
        cmask = cstamp >= start[:, None]
        return replace(
            b,
            anchor_ns=anchor,
            previous_anchor_ns=anchor - CONTROL_NS,
            position=q,
            position_time_ns=pstamp,
            # History.observe retains the readback carried by the first decision.
            position_mask=(pstamp if self.original_clock else observed_at) >= start[:, None],
            measured_close_deg=q[:, -1],
            command_time_ns=cstamp,
            command_mask=cmask,
            command_delta_mask=cmask,
            force_mask=b.force_time_ns >= start[:, None],
        )


@lru_cache(maxsize=4)
def cached_start(cases):
    return Station(cases)


def controls(kind, n, pair, slope, pre):
    controller = policy(kind, n, pair, slope)
    ip = controller.ip if kind == "adaptive" else controller
    ip.previous = pre.reset_force.copy()
    return controller


def protect(prev, measured, delta):
    # All trials use the same 20 ms reference period and the original static controller limits.
    return np.clip(
        prev + np.clip(delta, -60.0, 60.0),
        np.maximum(-270.0, measured - 100.0),
        np.minimum(0.0, measured + 100.0),
    )


def first_dwell(mask):
    """Earliest span of 400 ms, using actual pairs of samples at both endpoints."""
    count = np.cumsum(mask, axis=1, dtype=np.int32)
    ok = count[:, 160:] - np.pad(count, ((0, 0), (1, 0)))[:, :-161] == 161
    return np.where(ok.any(1), ok.argmax(1) + 160, -1)


def run(cases, predict, *, collect=False, trace=False, calibrate=False):
    """Apply each policy to its own observations. No recorded post-action force is replayed."""
    env = copy.deepcopy(cached_start(cases))
    n = env.size
    casts = []
    given = []
    proposals = []
    executed = []
    elig = []
    slopes = []
    counts = np.zeros((n, 4), dtype=int)
    cutoff = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    end = env.onset * RAW_NS + 200_000 + 3 * NS
    for j in range(TARGET_TICKS):
        b = env.observation()
        if collect:
            casts.append(features(b))
        ready = env.active & (j * CONTROL_NS + env.phase + 5_000_000 <= end)
        tracking = np.abs(env.reference - b.measured_close_deg)
        rejected = ready & (tracking > 100.0)
        cutoff[rejected] = j * CONTROL_NS + env.phase[rejected]
        env.active &= ~rejected
        ready &= env.active
        if calibrate:
            v = benchmark.estimated_slopes(b, CAL)
            slopes.extend(v[ready & np.isfinite(v) & (v > 0)])
        suggestion = predict(b)
        reference = protect(env.reference, b.measured_close_deg, suggestion)
        if isinstance(predict, benchmark.AdaptiveIP):
            multiplier = predict.ip.ki / predict.base[1]
            unchanged = protect(env.reference, b.measured_close_deg, suggestion / multiplier)
            counts[:, 0] += ready & predict.valid
            counts[:, 1] += ready & predict.usable
            counts[:, 2] += ready & (abs(multiplier - 1) > 1e-10)
            counts[:, 3] += ready & (abs(reference - unchanged) > 1e-8)
        result = env.advance(np.where(ready, reference - env.reference, 0.0))
        proposals.append(suggestion)
        executed.append(result["delta"])
        given.append(b.force_now.astype(float).mean(1))
        elig.append(ready)
    native_idx = env.onset[:, None] + np.arange(1, 1201) + WARM
    raw = env._force_hist[env.row[:, None], native_idx]
    target = env.target
    mean = raw.astype(float).mean(2)
    error = mean - target[:, None]
    peaks = raw.max(2) >= LIMIT
    arrival = (native_idx - WARM) * RAW_NS + 200_000
    recorded = (np.cumsum(peaks, axis=1) - peaks == 0) & (arrival <= cutoff[:, None])
    aligned = arrival >= (env.phase + env.write - CONTROL_NS)[:, None]
    low = ((mean < 0.1) | ((raw.min(2) <= 0) & aligned)) & recorded
    weak = low.any(1)
    # The Teacher can still act after a low pair. End independent scoring exactly at its arrival.
    legal = recorded if env.original_clock else recorded & (np.cumsum(low, axis=1) - low == 0)
    # 1,200 arrivals provide 1,199 time intervals. The final unbracketed tail receives no credit.
    known = legal[:, :-1] & legal[:, 1:]
    within = (abs(error) <= BAND) & legal
    band = (within[:, :-1] & known).sum(1) / 1200.0
    elapsed = np.arange(1, 1201) * 0.0025 - 0.0002
    pulse_s = CFG.pulse_start_s - env.onset * 0.0025 - 0.0002
    dwell = first_dwell(within & (elapsed < pulse_s[:, None]))
    settled = dwell >= 0
    any_dwell = first_dwell(within)
    last = np.all(within[:, -161:], axis=1)
    coverage = known.sum(1) / 1200.0
    high = (peaks & recorded).any(1) | (cutoff < end)
    passed = (~high) & (~weak) & settled & (band >= 0.8) & (coverage >= 0.95)
    ae = abs(error[:, :-1])
    cost = np.where(known, ae, LIMIT)
    observed = np.divide((known * ae).sum(1), known.sum(1), where=known.any(1), out=np.full(n, np.nan))
    delta = np.stack(executed)
    proposed = np.stack(proposals)
    active = np.stack(elig)
    cue = env.phase * 1e-6 - env.onset * 2.5 - 0.2
    score = pd.DataFrame(
        {
            "case": env.row,
            "contact": [t.profile.name for t in env.trials],
            "goal_N": env.target,
            "gap": [c.gap for c in cases],
            "surface": env.surface,
            "position_age_ms": env.age * 1e-6,
            "pulse": env.pulse_sign,
            "noise_seed": [t.seed for t in env.trials],
            "approach_steps": env.approach_steps,
            "reset_force_N": env.reset_force,
            "reset_delta": env.reset_delta,
            "reset_lead_deg": env.reset_residual,
            "first_decision_ms": cue,
            "first_feedback_N": given[0],
            "stops": high,
            "low_pair": weak,
            "complete": (~high) & (~weak),
            "built": settled,
            "passed": passed,
            "field_band_pass": (~high) & (~weak) & (any_dwell >= 0) & (band >= 0.8) & (coverage >= 0.95),
            "any_settled": any_dwell >= 0,
            "built_s": np.where(settled, (dwell + 1) * 0.0025 - 0.0002, np.nan),
            "first_entry_s": np.where(within.any(1), (within.argmax(1) + 1) * 0.0025 - 0.0002, np.nan),
            "end_stable": last,
            "band": band,
            "coverage": coverage,
            "mae_N": cost.mean(1),
            "observed_N": observed,
            "initial_N": cost[:, :240].mean(1),
            "hold_N": cost[:, 400:].mean(1),
            "final_bias_N": np.where(~legal[:, -1], np.nan, error[:, -400:].mean(1)),
            "peak_N": np.where(recorded, raw.max(2), 0).max(1),
            "above_six": (recorded & (raw.max(2) >= 6)).any(1),
            "peak_over_N": np.maximum(0, np.where(recorded, error, -np.inf).max(1)),
            "first_low_s": np.where(weak, (low.argmax(1) + 1) * 0.0025, np.nan),
            "clock": "v1" if env.original_clock else "v2",
            "initial_age_ms": env.before_age * 1e-6,
            "observed_band": ((abs(error[:, :-1]) <= BAND) & recorded[:, :-1] & recorded[:, 1:]).sum(1)
            / 1200.0,
            "peak_delta_deg": abs(delta).max(0),
            "travel_deg": abs(delta).sum(0),
            "clips": (active & (abs(delta - proposed) > 1e-8)).sum(0),
            "decisions": active.sum(0),
            "estimates": counts[:, 0],
            "usable": counts[:, 1],
            "multipliers": counts[:, 2],
            "changed": counts[:, 3],
        }
    )
    arrays = {
        "raw": raw,
        "valid": legal,
        "recorded": recorded,
        "delta": delta,
        "proposed": proposed,
        "active": active,
        "measured": np.stack(given),
        "onset": env.onset,
    }
    if collect:
        arrays["x"] = np.stack(casts)
    if calibrate:
        arrays["slopes"] = np.asarray(slopes)
    if trace:
        ix = np.arange(WARM, WARM + TARGET_TICKS * SUBSTEPS, SUBSTEPS)
        arrays.update(reference=env._cmd[:, WARM_TICKS : WARM_TICKS + TARGET_TICKS], q=env._q_hist[:, ix])
    return score, arrays


def objective(table):
    return [
        int(table.stops.sum()),
        int((~table.built).sum()),
        int((~table.end_stable).sum()),
        int((~table.passed).sum()),
        float(table.mae_N.mean()),
    ]


def baseline(cases, kind, pair, slope=None, **kw):
    return run(cases, controls(kind, len(cases), pair, slope, cached_start(cases)), **kw)


def select(root):
    directory = root / "open"
    directory.mkdir(exist_ok=False)
    started = time.perf_counter()
    cases = design("tune")
    result = {"code": revision(), "n": len(cases), "clock": "receipt_v2"}
    ref = None
    for method in ("fixed", "adaptive"):
        grid = []
        for i, pair in enumerate(GAINS):
            table, _ = baseline(cases, method, pair, ref)
            grid.append(
                {
                    "index": i,
                    "kp": pair[0],
                    "ki": pair[1],
                    "n": len(table),
                    "key": objective(table),
                    "band": float(table.band.mean()),
                    "peak_N": float(table.peak_N.max()),
                }
            )
            if i % 16 == 15:
                print(method, i + 1, round(time.perf_counter() - started, 2), flush=True)
        best = min(grid, key=lambda v: v["key"])
        result[method] = {"pair": [best["kp"], best["ki"]], "key": best["key"], "grid": grid}
        if method == "fixed":
            _, arrays = baseline(design("calibrate"), method, result[method]["pair"], calibrate=True)
            if not len(arrays["slopes"]):
                raise ValueError("No calibration evidence")
            ref = float(np.median(arrays["slopes"]))
            result.update(
                reference=ref, slopes=len(arrays["slopes"]), calibration_samples=arrays["slopes"].tolist()
            )
        save_json(directory / (method + ".json"), result[method])
        print(method, best, ref, flush=True)
    result.update(seconds=time.perf_counter() - started)
    save_json(directory / "tuning.json", result)


def prepare(root, *, reference_b=False):
    tune_path = root / "open/tuning.json"
    tune = json.loads(tune_path.read_bytes())
    sources = ("open_b",) if reference_b else SOURCES
    if reference_b and tune.get("clock") != "receipt_v2":
        raise ValueError("The B demonstration comparison needs the corrected clock")
    if any((root / "data" / name).exists() for name in sources):
        raise FileExistsError("Choose a new data destination")
    matrices = {k: [] for k in sources}
    tables = {k: [] for k in sources}
    counts = {}
    for part in ("train", "dev"):
        cases = design(part)
        both = {}
        valid = np.ones(len(cases), dtype=bool)
        for src in sources:
            method = "fixed" if reference_b else src.removeprefix("open_")
            pair = [2.0, 25.0] if reference_b else tune[method]["pair"]
            frame, arrays = baseline(cases, method, pair, tune["reference"], collect=True)
            frame.to_csv(root / "open" / f"{src}_{part}.csv", index=False)
            valid &= ~frame.stops.to_numpy()
            both[src] = arrays
        counts[part] = {"planned": len(cases), "retained": int(valid.sum())}
        if not valid.any():
            raise ValueError("No shared Teacher cases")
        for i in np.flatnonzero(valid):
            c = cases[i]
            if not np.array_equal(both[sources[0]]["active"][:, i], both[sources[-1]]["active"][:, i]):
                raise ValueError("Different active budgets on common cases")
            for src, a in both.items():
                active = a["active"][:, i]
                inputs = a["x"][active, i]
                err = a["measured"][active, i] - c.trial.target_n
                built = np.maximum.accumulate(
                    np.convolve(abs(err) <= BAND, np.ones(21), mode="full")[: len(err)] == 21
                )
                stage = np.select(
                    [~built, err < -BAND, err > BAND],
                    ["loading", "underforce_recovery", "overforce_correction"],
                    default="stable_hold",
                )
                matrices[src].append(inputs)
                tables[src].append(
                    pd.DataFrame(
                        {
                            "run_uid": f"open_{part}_{i}",
                            "split": part,
                            "profile": c.trial.profile.name,
                            "phase": stage,
                            "tick_id": np.flatnonzero(active),
                            "target_N": c.trial.target_n,
                            "gap": c.gap,
                            "delta_deg": a["delta"][active, i],
                            "proposal_deg": a["proposed"][active, i],
                            "age_ns": c.age_ns,
                            "pulse": c.trial.pulse_sign,
                            "seed": c.trial.seed,
                        }
                    )
                )
    for src in sources:
        directory = root / "data" / src
        if directory.exists():
            raise FileExistsError(str(directory))
        checked_cache(
            directory,
            np.concatenate(matrices[src]),
            pd.concat(tables[src]),
            {
                "source": src,
                "teacher": "reference_B" if reference_b else src.removeprefix("open_"),
                "gains": [2.0, 25.0] if reference_b else tune[src.removeprefix("open_")]["pair"],
                "common_cases": counts,
                "tuning_sha256": sha256_file(tune_path),
            },
        )
    print(counts, flush=True)


def validation(net):
    table, _ = run(design("dev"), net.predict_batch)
    return objective(table), {
        "dev_protection": int(table.stops.sum()),
        "dev_build": int(table.built.sum()),
        "dev_pre_stable": int(table.built.sum()),
        "dev_mae_N": float(table.mae_N.mean()),
        "dev_pass": int(table.passed.sum()),
        "dev_band": float(table.band.mean()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("tune", "prepare", "prepare-b"))
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "tune":
        select(args.root)
    else:
        prepare(args.root, reference_b=args.action == "prepare-b")
