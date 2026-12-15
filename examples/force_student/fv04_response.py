"""Open-start development with two measured loading ranges. No physical I/O or actuator commands."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fv04_fast as fast
import numpy as np
import pandas as pd
import torch
from fv04_bench import CAL, ROOT, benchmark, revision, save_json
from fv04_bottles_audit import before_and_after
from fv04_fast_eval import load
from fv04_observed import read
from fv04_transfer import events
from stage7_contact import local_slope
from stage8_feedback_protocol import GAINS

from lerobot.force_rl.adaptive_ip import AdaptiveIP, AdaptiveIPConfig
from lerobot.force_student.contact_simulation import ContactProfile, Trial
from lerobot.force_student.fv04 import METHODS
from lerobot.force_student.fv04_online import History, successful_write
from lerobot.force_student.pilot_data import sha256_file

S = "MLP-Summary"
H = "MLP-History"
TUNE_EXPIRY = 200


# Use the same excitation measured in earlier development. Transfer no simulated reference value.
def estimate_config(reference, expiry=TUNE_EXPIRY):
    return AdaptiveIPConfig(
        "onsite_development", "fv04-3N-cal-A03-B03", reference, CAL["excitation_deg"], 0.1, 0.5, 1.5, expiry
    )


def observations(root, slot, config):
    """Pass the actual 2.5/12 histories to the production estimator. This is not adaptive control."""
    folder = root / "bottles" / f"cal-{slot}-03"
    evidence = before_and_after(folder)
    rows, raw, _ = events(folder / "physical-01/trace")
    result = read(folder / "physical-01/execution.json")
    if (
        not evidence["started"]
        or not result["window_pass"]
        or result["controller"]["method"] != "calibration"
    ):
        raise ValueError("Incomplete calibration window")
    zero = result["score"]["primary"]["start_ns"]
    est = AdaptiveIP(config, local_slope)
    history = History()
    entries = []
    for row in rows:
        if "fv04" not in row:
            continue
        history.observe(row)
        anchor = row["decision_anchor_ns"]
        write = successful_write(row)
        if row.get("feedback_stage") == "force_feedback" and write is not None:
            prefix = [a for a in raw if anchor - 200_000_000 < a[1] <= anchor and a[2] <= anchor]
            b = history.batch(row, prefix)
            ob = SimpleNamespace(
                history=np.column_stack((b.force[0], b.force_mask[0])),
                timestamps_ns=b.force_time_ns[0],
                arrival_timestamps_ns=b.force_arrival_ns[0],
            )
            # AdaptiveIP.propose uses a frozen dataclass and does not submit to the Owner.
            from lerobot.force_control.teacher import TeacherProposal
            from lerobot.force_control.types import ControlPhase

            x = SimpleNamespace(
                now_ns=anchor,
                joint_received_ns=row["feedback_received_ns"],
                q_measured_deg=row["q_measured_deg"],
                q_prev_sent_deg=row["q_prev_sent_deg"],
                dt_control_s=row["dt_control_s"],
            )
            args = {
                k: row[k]
                for k in ("delta_i_deg", "delta_p_deg", "delta_raw_deg", "u_raw_deg_s", "q_candidate_deg")
            }
            proposal = TeacherProposal(
                revision=0,
                phase=ControlPhase.FORCE_TRACK,
                next_phase=ControlPhase.FORCE_TRACK,
                inputs=x,
                command_enabled=True,
                target_N=3.0,
                target_version=0,
                error_N=3.0 - row["force_mean_N"],
                **args,
            )
            temp = row.copy()
            scaled = est.propose(temp, proposal, ob)
            state = temp["adaptive_ip"]
            entries.append(
                {
                    "slot": slot,
                    "tick": row["tick_id"],
                    "at_ms": (anchor - zero) * 1e-6,
                    "force_N": row["force_mean_N"],
                    "estimate": state["slope_n_per_deg"],
                    "updated": anchor == est.estimated_at,
                    "age_ms": None if est.estimated_at is None else (anchor - est.estimated_at) * 1e-6,
                    "usable": state["usable"],
                    "multiplier": state["multiplier"],
                    "base_deg": row["delta_raw_deg"],
                    "scaled_proposal_deg": scaled.delta_raw_deg,
                    "expiry": config.expiry_ms,
                    "executed_adaptive": False,
                    "receipt": evidence["receipt"],
                }
            )
        if row["phase"] != "FAULT":
            history.commit(row)
            if write is not None:
                est.commit(write, row["q_sent_deg"])
    if len(entries) != 149:
        raise ValueError("Unexpected number of calibrated decisions")
    return pd.DataFrame(entries)


def calibration(root, out):
    observed = [observations(root, k, estimate_config(1.0)) for k in "AB"]
    medians = [float(x.loc[x.updated, "estimate"].median()) for x in observed]
    if not np.isfinite(medians).all() or min(medians) <= 0:
        raise ValueError("Invalid per-instance calibration")
    reference = float(np.median(medians))
    doc = {"schema": "b601.adaptive_ip/1", **asdict(estimate_config(reference))}
    save_json(out / "adaptive.json", doc)
    frames = []
    for expiry in (50, 100, 200, 500):
        for key in "AB":
            frames.append(observations(root, key, estimate_config(reference, expiry)))
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(out / "age_queries.csv", index=False, lineterminator="\n")
    save_json(
        out / "measured.json",
        {
            "reference": reference,
            "per_bottle": medians,
            "receipts": [x.receipt.iloc[0] for x in observed],
            "estimates": [int(x.updated.sum()) for x in observed],
        },
    )
    print("Reference", medians, reference, flush=True)
    return reference


# The two ranges cover observed loading slopes and actuator response. These are sensitivity fixtures.
# An optional irreversible change in the simulated force law is triggered by load, not by clock time.
GRID = (
    (0.78, 0.135, 3, 76, 0.00, 0.0, 0.0),
    (0.90, 0.190, 5, 80, 0.00, 0.0, 0.0),
    (0.30, 0.130, 3, 68, 0.00, 0.0, 0.0),
    (0.245, 0.208, 5, 78, 0.00, 0.0, 0.0),
    (0.28, 0.160, 4, 80, 2.40, 0.84, 0.36),
    (0.26, 0.204, 6, 80, 2.20, 0.75, 0.40),
)
EXTRA = (
    (0.64, 0.125, 3, 68, 0, 0, 0),
    (0.72, 0.162, 6, 71, 0, 0, 0),
    (0.82, 0.184, 5, 82, 0, 0, 0),
    (0.89, 0.211, 3, 72, 0, 0, 0),
    (0.99, 0.171, 4, 71, 0, 0, 0),
    (1.08, 0.226, 6, 80, 0, 0, 0),
    (0.20, 0.138, 3, 72, 0, 0, 0),
    (0.245, 0.215, 5, 70, 0, 0, 0),
    (0.29, 0.169, 4, 82, 0, 0, 0),
    (0.23, 0.150, 4, 70, 1.95, 0.65, 0.32),
    (0.26, 0.125, 6, 73, 2.40, 1.18, 0.43),
    (0.29, 0.195, 5, 77, 2.20, 0.75, 0.34),
    (0.315, 0.167, 3, 82, 2.44, 0.91, 0.395),
    (0.335, 0.205, 6, 72, 2.60, 0.64, 0.47),
    (0.27, 0.218, 4, 80, 2.90, 0.95, 0.38),
    (0.26, 0.145, 3, 78, 3.18, 0.85, 0.33),
    (0.21, 0.230, 7, 67, 2.35, 0.57, 0.41),
    (0.35, 0.190, 6, 78, 2.15, 1.30, 0.42),
)


def cases(part):
    policies = GRID if part == "grid" else EXTRA
    result = []
    for i, (k, tau, delay, speed, corner, _floor, _after) in enumerate(policies):
        kind = "drop" if corner else ("soft" if k < 0.5 else "firm")
        p = ContactProfile(f"{part}_{i:02}", kind, part, k, 0, 0.06, 0.55, tau, delay, speed, 0.006)
        for target, gap, seed in itertools.product(
            (2.0, 3.0), (3.0, 10.0), range(3 if part == "grid" else 6)
        ):
            # Matched no external pulse. Contact nonlinearity is activated by each policy's own force history.
            trial = Trial(p, target, 0, (57331 if part == "grid" else 70331) + seed)
            age = (50_000, 2_700_000, 5_100_000, 14_100_000)[(i + seed) % 4]
            result.append(
                fast.Start(trial, -242 if i % 2 == 0 else -246, gap, age, 600_000 + 235_000 * seed, 2_600_000)
            )
    return tuple(result)


class ChangeStation(fast.Station):
    """A drop at first threshold crossing, a 15 ms transition, then a changed local slope."""

    def __init__(self, items):
        super().__init__(items)
        self.condition = np.asarray(
            [
                (GRID if c.trial.profile.split == "grid" else EXTRA)[int(c.trial.profile.name[-2:])][4:]
                for c in items
            ]
        )
        self.switch = np.full(len(items), -1, dtype=int)
        self.where_q = self.q.copy()
        self.cued_N = self.mean_force.copy()
        thresholds = self.condition[:, 0]
        if ((thresholds > 0) & (self._force_hist[:, : fast.WARM + 1].mean(2).max(1) >= thresholds)).any():
            raise ValueError("Assumed change before the policy started")

    def _finger_load(self):
        if not hasattr(self, "condition"):
            return super()._finger_load()
        threshold, after, slope = self.condition.T
        triggered = (self.switch < 0) & (threshold > 0) & (self.mean_force >= threshold) & self.active
        self.switch[triggered] = self._raw - fast.WARM
        self.where_q[triggered] = self.q[triggered]
        self.cued_N[triggered] = self.mean_force[triggered]
        phase = np.clip((self._raw - fast.WARM - self.switch) / 6.0, 0.0, 1.0)
        changed = np.maximum(0.0, after + slope * (self.q - self.where_q))
        self.mean_force = np.where(
            self.switch >= 0, self.cued_N * (1 - phase) + changed * phase, self.mean_force
        )
        return super()._finger_load()


@lru_cache(maxsize=3)
def initial(items):
    return ChangeStation(items)


class MatchedAdaptive(benchmark.AdaptiveIP):
    """Like the Owner, do not use pre-reset command and position excitation at the first estimate."""

    def __call__(self, b):
        if not hasattr(self, "origin"):
            self.origin = b.anchor_ns.copy()
        # At first feedback the measured reset has been submitted, and the current observation just arrived.
        eligible_pos = b.position_time_ns > self.origin[:, None] - 20_000_000
        eligible_cmd = b.command_time_ns >= self.origin[:, None] - 20_000_000
        return super().__call__(
            replace(
                b, position_mask=b.position_mask & eligible_pos, command_mask=b.command_mask & eligible_cmd
            )
        )


def rollout(items, kind, pair, reference, expiry=TUNE_EXPIRY, net=None):
    if net is None:
        if kind == "adaptive":
            ctrl = MatchedAdaptive(
                len(items),
                pair,
                reference,
                {**CAL, "contact_proxy_N": 0.1},
                {"estimate_expiry_ms": expiry, "adaptive_multiplier_bounds": [0.5, 1.5]},
            )
            ctrl.ip.previous = initial(items).reset_force.copy()
        else:
            ctrl = fast.controls("fixed", len(items), pair, None, initial(items))
    else:
        ctrl = net.predict_batch
    # Only the isolated simulation's starting state factory changes. Keep all v2 guards and scoring intact.
    switches = []

    def recorded(env, actions):
        result = fast.Station.advance(env, actions)
        switches.append(env.switch.copy())
        return result

    initial(items)
    with patch.object(fast, "cached_start", initial), patch.object(ChangeStation, "advance", recorded):
        frame, arrays = fast.run(items, ctrl, trace=True)
    arrays["dynamic_transition"] = switches[-1]
    condition = initial(items).condition
    frame["kind"] = [c.trial.profile.family for c in items]
    frame["transition_N"] = condition[:, 0]
    frame["triggered"] = arrays["dynamic_transition"] >= 0
    frame["trigger_raw"] = arrays["dynamic_transition"]
    frame["raw_past_drop"] = (
        np.maximum(0, (arrays["valid"].sum(1) + arrays["onset"] - arrays["dynamic_transition"])).astype(int)
        * frame.triggered
    )
    change = arrays["raw"].mean(2)
    drop = change[:, :-8] - change[:, 8:]
    frame["max_fall_N"] = np.where(arrays["valid"][:, 8:], drop, 0).max(1)
    return frame, arrays


def grid_job(args):
    i, kind, pair, ref = args
    cases_ = cases("grid")
    a, _ = rollout(cases_, kind, pair, ref)
    return {
        "index": i,
        "method": kind,
        "kp": pair[0],
        "ki": pair[1],
        "count": len(a),
        "key": fast.objective(a),
        "passed": int(a.passed.sum()),
        "stops": int(a.stops.sum()),
        "low": int(a.low_pair.sum()),
        "triggered": int(a.triggered.sum()),
        "peak_N": float(a.peak_N.max()),
        "band": float(a.band.mean()),
        "mae_N": float(a.mae_N.mean()),
        "travel": float(a.travel_deg.mean()),
        "changed": int(a.changed.sum()),
    }


def design():
    return (
        [(k, k, 0, 0) for k in ("original_A", "original_B", "fixed", "adaptive")]
        + [("adaptive", f"expiry_{t}", 0, t) for t in (50, 100, 500)]
        + [("pilot", S, 42, 0)]
        + [
            (g, m, s, 0)
            for g, m, s in itertools.product(("aligned/open_b", "aligned/open_fixed"), METHODS, range(42, 47))
        ]
    )


def evaluate_job(args):
    root, out, tune, group, method, seed, expiry = args
    torch.set_num_threads(1)
    net = None
    item = out / (group.replace("/", "_") + f"_{method}_{seed}")
    if group in ("original_A", "original_B", "fixed", "adaptive"):
        gains = {"original_A": (2.5, 12.0), "original_B": (2.0, 25.0)}.get(group, tune.get(group))
        if not gains:
            raise ValueError("Unknown classic")
        sha = hashlib.sha256(
            json.dumps([group, gains, tune["reference"], expiry or TUNE_EXPIRY]).encode()
        ).hexdigest()
    else:
        gains = None
        net, sha = load(root, group, method, seed)
    data, arr = rollout(cases("evaluation"), group, gains, tune["reference"], expiry or TUNE_EXPIRY, net)
    data = data.assign(group=group, method=method, seed=seed, source_sha256=sha)
    file = item.with_suffix(".csv")
    large = item.with_suffix(".npz")
    if file.exists() or large.exists():
        raise ValueError("Existing study, do not overwrite")
    data.to_csv(file, index=False, lineterminator="\n")
    np.savez_compressed(large, **arr)
    print(
        group,
        method,
        seed,
        "passed",
        int(data.passed.sum()),
        "stops",
        int(data.stops.sum()),
        "MAE",
        round(data.mae_N.mean(), 5),
        flush=True,
    )
    return {
        "name": item.name,
        "group": group,
        "method": method,
        "seed": seed,
        "expiry": expiry,
        "weight": sha,
        "scores": sha256_file(file),
        "arrays": sha256_file(large),
    }


def study(root, out, jobs):
    if len(GAINS) != 64:
        raise ValueError("Expected the same 64-pair grid")
    out.mkdir(parents=True, exist_ok=False)
    code = revision()
    save_json(
        out / "protocol.json",
        {
            "code": code,
            "order": design(),
            "gains": GAINS,
            "grid": [asdict(t) for t in cases("grid")],
            "evaluation": [asdict(t) for t in cases("evaluation")],
            "predefined_expiry_ms": TUNE_EXPIRY,
            "targets_N": [2.0, 3.0],
            "groups": [GRID, EXTRA],
            "physical": False,
        },
    )
    ref = calibration(root, out)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = []
        work = [(i, kind, pair, ref) for i, pair in enumerate(GAINS) for kind in ("fixed", "adaptive")]
        for row in pool.map(grid_job, work):
            rows.append(row)
            if len(rows) % 16 == 0:
                print("Tuning", len(rows), "/", len(work), flush=True)
        result = {"reference": ref}
        for k in ("fixed", "adaptive"):
            winner = min((r for r in rows if r["method"] == k), key=lambda r: r["key"])
            result[k] = [winner["kp"], winner["ki"]]
        print("Selected with matched budgets", result, flush=True)
        save_json(out / "gains.json", {"code": code, "selected": result, "grid": rows})
        receipts = list(pool.map(evaluate_job, [(root, out, result, *item) for item in design()]))
    files = ["gains.json", "measured.json", "age_queries.csv", "protocol.json", "adaptive.json"]
    save_json(
        out / "complete.json",
        {"code": code, "files": {k: sha256_file(out / k) for k in files}, "receipts": receipts},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    study(args.root, args.out, args.jobs)
