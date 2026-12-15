"""Causal, single-decision perturbations of frozen policies. No optimisation, hardware or reward loop."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

import fv04_disturbances as sim
import numpy as np
import pandas as pd
import torch
from fv04_bench import revision, save_json
from fv04_panel import ARMS, check, read
from fv04_window import score

from lerobot.force_student.pilot_data import sha256_file as sim_sha

RULES = ("first", "approach", "fall", "rebound", "high", "quiet", "held_fall", "held_rebound", "held_high")
VARIANTS = [("baseline", 0)] + [
    (key, sign * (0.05 if key == "quiet" else 0.4)) for key, sign in product(RULES, (-1, 1))
]
ARMS_CF = [(m, s) for m, s in ARMS if m not in ("A", "F")]


def situations(indices):
    # Fresh contact draws in each stratum and a separate bank of common random numbers.
    result = []
    with patch.object(sim, "DESIGN_SEED", 2026121617):
        pool = sim.scenes(indices)
    for scene in pool:
        i = int(scene.trial.profile.name[1:])
        j = scene.trial.seed % 100
        if scene.trial.target_n != (2.0, 2.5, 3.0)[(i // 3 + j) % 3]:
            continue
        p = replace(scene.trial.profile, name=f"Q{i:02}")
        seed = 850000 + 100 * i + j
        rng = np.random.default_rng(seed)
        result.append(
            replace(
                scene,
                trial=replace(scene.trial, profile=p, seed=seed),
                gap=rng.uniform(3.0, 11.0),
                surface=rng.uniform(-246.5, -240.0),
                phase_ns=int(rng.integers(300_000, 2_450_000)),
                write_ns=int(rng.integers(1_100_000, 4_200_000)),
            )
        )
    return tuple(result)


class OneShot:
    def __init__(self, n):
        self.tick = 0
        self.prefix_gap_deg = 0.0
        self.shared_indices = np.repeat(np.arange(n) * len(VARIANTS), len(VARIANTS))
        self.rule = np.tile([v[0] for v in VARIANTS], n)
        self.step = np.tile([v[1] for v in VARIANTS], n)
        self.when = np.full(len(self.rule), -1)
        self.state = np.full((len(self.rule), 6), np.nan)
        self.previous = None
        self.fell = np.zeros(len(self.rule), bool)
        self.held = self.fell.copy()
        self.held_low = self.fell.copy()
        self.dwell = np.zeros(len(self.rule), int)

    def wrap(self, policy):
        def decide(obs):
            normal = policy(obs).astype(float)
            # Each group represents one run up to the intervention. Use exactly one proposal
            # for this prefix, even when vector kernels round identical inputs differently.
            # Every branch recomputes its OWN feedback immediately after the intervention.
            shared = self.when < 0
            source = self.shared_indices[shared]
            gap = float(abs(normal[shared] - normal[source]).max())
            self.prefix_gap_deg = max(self.prefix_gap_deg, gap)
            check(gap <= 1e-6, f"unmatched pre-intervention proposals {gap} at tick {self.tick}")
            normal[shared] = normal[source]
            f = obs.force_now.astype(float).mean(1)
            d = f - self.previous if self.previous is not None else np.zeros_like(f)
            prior = f - d
            err = obs.target_n - f
            self.dwell = np.where(abs(err) <= 0.25, self.dwell + 1, 0)
            drop = (d <= -0.45) & (err > 0.25) & (prior >= 0.5 * obs.target_n)
            rising = (d >= 0.04) & (f >= 0.60 * obs.target_n) & (err > 0)
            flags = {
                "first": self.tick == 0,
                "approach": rising & ~self.fell & (self.tick < 40),
                "held_fall": self.held & drop,
                "held_rebound": self.held_low & rising,
                "held_high": self.held & (err < -0.25),
                "fall": drop,
                "rebound": rising & self.fell,
                "high": err < -0.25,
                "quiet": (self.dwell >= 21) & (abs(d) <= 0.025),
            }
            apply = np.zeros(len(normal), bool)
            for key, mask in flags.items():
                apply |= (self.rule == key) & mask
            apply &= self.when < 0
            self.when[apply] = self.tick
            lead = obs.prev_command_close_deg - obs.measured_close_deg
            self.state[apply] = np.column_stack((f, err, d, lead, normal, obs.prev_feedback_delta_deg))[apply]
            self.previous = f
            self.held_low |= self.held & drop
            self.held |= self.dwell >= 21
            self.fell |= drop
            self.tick += 1
            return normal + np.where(apply, self.step, 0.0)

        return decide


def compare(items, m, seed):
    n = len(VARIANTS)
    c = tuple(item for item in items for _ in VARIANTS)
    intervention = OneShot(len(items))
    table, tape = sim.run(c, m, seed, intervention=intervention)
    a = score(
        table,
        tape,
        [s.event for s in c],
        np.array([s.ramp for s in c]),
        np.array([s.write_ns for s in c]),
        spot=False,
    )
    ix = np.arange(len(c))
    base = ix - ix % n
    tick = intervention.when
    safe = np.maximum(tick, 0)
    j = safe * 8 - tape["onset"] - 1
    last = np.minimum(j, 1199)
    reached = (tick >= 0) & tape["active"][safe, ix] & (j < 1200)
    # The low sample itself is retained as evidence but cannot start an eligible branch.
    reached &= (tape["valid"].sum(1) > j + 1) | ((j == 1199) & a.complete.to_numpy())
    end = np.where(tick < 0, 1200, j + 1)
    before = np.arange(1200) < end[:, None]
    mismatch = (tape["raw"] != tape["raw"][base]).any(2) & before
    if mismatch.any():
        i, j = np.argwhere(mismatch)[0]
        raise ValueError(
            f"state prefix {m} {seed} {c[i]} {i} sample {j}: {tape['raw'][i, j]} vs {tape['raw'][base[i], j]}"
        )
    earlier = np.arange(150)[:, None] < np.where(tick < 0, 150, tick)
    for name in ("proposed", "delta"):
        check(np.array_equal(tape[name][earlier], tape[name][:, base][earlier]), "action prefix")
    through = np.arange(150)[None, :] <= np.where(tick < 0, 149, tick)[:, None]
    check(np.array_equal(tape["q"][through], tape["q"][base][through]), "position prefix")
    effective = tape["delta"][safe, ix] - tape["delta"][safe, base]
    check(
        np.allclose(
            tape["proposed"][safe, ix][reached] - tape["proposed"][safe, base][reached],
            intervention.step[reached],
            rtol=0,
            atol=1e-7,
        ),
        "action change",
    )
    check(
        np.allclose(tape["raw"][ix, last, :].mean(1)[reached], intervention.state[reached, 0], atol=1e-6),
        "decision force",
    )
    details = pd.DataFrame(
        intervention.state, columns=["force", "error", "diff", "lead", "proposal", "last_delta"]
    )
    for name in (
        "window_pass",
        "passed",
        "complete",
        "low_pair",
        "stops",
        "band",
        "mae_N",
        "overshoot_N",
        "eligible",
        "recovered",
        "steady_end",
        "terminal_plan_N",
        "travel_deg",
        "confirm_ms",
        "reversals",
        "trigger_ms",
        "triggered",
        "event_scored",
        "reload",
        "recovery_ms",
        "reload_ms",
        "missing_ms",
        "peak_N",
    ):
        details[name] = a[name].to_numpy()
        details["b_" + name] = a[name].to_numpy()[base]
    details["rule"] = intervention.rule
    details["step"] = intervention.step
    details["tick"] = tick
    details["reached"] = reached
    details["effect_deg"] = np.where(reached, effective, np.nan)
    details["changed"] = reached & (abs(effective) > 1e-7)
    details["at_ms"] = np.where(reached, a.first_decision_ms + tick * 20, np.nan)
    details["event"] = [s.event for s in c]
    details["split"] = ["explore" if s.block < 2 else "repeat" for s in c]
    details["family"] = [s.trial.profile.family for s in c]
    details["speed"] = ["slow" if s.trial.profile.servo_s >= 0.125 else "fast" for s in c]
    details["age_ms"] = a.position_age_ms
    details["goal"] = a.goal_N
    details["noise"] = a.noise_seed
    details["contact"] = a.contact
    details["fit"] = seed
    details["arm"] = m
    for name in ("tick", "reached"):
        z = details[name].to_numpy().reshape(-1, n)[:, 1:]
        check(np.array_equal(z[:, ::2], z[:, 1::2]), "missing counterfactual pair")
    details.attrs["prefix_gap_deg"] = intervention.prefix_gap_deg
    return details


def work(task):
    out, i, m, seed = task
    start = time.perf_counter()
    torch.set_num_threads(1)
    file = out / f"q{i:02}_{m}_{seed}.parquet"
    meta = file.with_suffix(".json")
    if meta.exists():
        rec = read(meta)
        check(rec["sha256"] == sim_sha(file), "different branch file")
        return rec
    df = compare(situations([i]), m, seed)
    df.to_parquet(file, index=False)
    r = {
        "file": file.name,
        "arm": m,
        "fit": seed,
        "contact": i,
        "sha256": sim_sha(file),
        "rows": len(df),
        "reached": int(df.reached.sum()),
        "max_duplicate_proposal_gap_deg": df.attrs["prefix_gap_deg"],
        "seconds": time.perf_counter() - start,
    }
    save_json(meta, r)
    return r


def main(out, jobs, resume, continue_prefix):
    start = time.perf_counter()
    protocol = out / "protocol.json"
    continuation = out / "continuation.json"
    if continue_prefix:
        prev = read(protocol)
        check(
            prev["code"] == "9471a4992dc32673270a3a29e36ab298dfff696d"
            and not continuation.exists()
            and prev["variants"] == [list(v) for v in VARIANTS]
            and prev["arms"] == [list(v) for v in ARMS_CF],
            "unexpected starting point",
        )
        verified = sorted(p.name for p in out.glob("q*.json"))
        save_json(
            continuation, {"code": revision(), "original": prev["code"], "verified_prefix_files": verified}
        )
    elif resume:
        check(
            read(continuation if continuation.exists() else protocol)["code"] == revision(),
            "changed branch protocol",
        )
    else:
        out.mkdir(parents=True, exist_ok=False)
        save_json(
            protocol,
            {"code": revision(), "variants": VARIANTS, "arms": ARMS_CF, "physical": False, "jobs": jobs},
        )
    tasks = [(out, i, m, s) for i in range(48) for m, s in ARMS_CF]
    records = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for rec in pool.map(work, tasks):
            records.append(rec)
            if len(records) % 26 == 0:
                print(len(records), "/", len(tasks), round(time.perf_counter() - start, 1), flush=True)
    save_json(
        out / "index.json",
        {
            "code": read(protocol)["code"],
            "records": records,
            "continuation": read(continuation) if continuation.exists() else None,
            "seconds": time.perf_counter() - start,
            "protocol": sim_sha(protocol),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=8)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--continue-prefix", action="store_true")
    main(**vars(cli.parse_args()))
