"""Common simulation/measurement protocol for fixed, tuned, adaptive and learned local feedback."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stage7_contact import local_slope
from stage8_feedback import HistoricGRU, IncrementalIP
from stage8_feedback_protocol import GAINS, PROFILES, SETTINGS, TEST_SEEDS, TRAIN_SEEDS, TUNE_SEEDS, scenarios

from lerobot.force_student.contact_response import MS, ContactFeedbackGRU, Samples, encode_history
from lerobot.force_student.contact_simulation import (
    CONTROL_HZ,
    RAW_HZ,
    SUBSTEPS,
    WARM_TICKS,
    ContactBatch,
    ContactProfile,
    Trial,
)
from lerobot.force_student.pilot_data import sha256_file

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/b601_stage9a"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def estimated_slopes(b, cal):
    """The existing local estimator observes only time-stamped input and successful command histories."""
    mask = (
        b.force_mask
        & (b.force_arrival_ns <= b.anchor_ns[:, None])
        & (b.force_time_ns <= b.anchor_ns[:, None])
    )
    pm = b.position_mask & (b.position_time_ns <= b.anchor_ns[:, None])
    out = local_slope(
        b.force,
        mask,
        b.force_time_ns,
        b.force_arrival_ns,
        b.position,
        pm,
        b.position_time_ns,
        np.ones(len(mask)),
        cal["excitation_deg"],
        cal["contact_proxy_N"],
    )
    k = np.where((out[:, 0] > 0) & (out[:, 1] > 0), out[:, 1], np.nan)
    for i in np.flatnonzero(np.isfinite(k)):
        cm = b.command_mask[i] & (b.command_time_ns[i] <= b.anchor_ns[i])
        q, u = b.position[i, pm[i]], b.command[i, cm]
        if len(u) < 2 or (u[-1] - u[0]) * np.sign(q[-1] - q[0]) < cal["excitation_deg"]:
            k[i] = np.nan
    return k


def calibrate(settings, gains, cal):
    """Estimate a median across distinct training contacts with observable, induced travel."""
    trials = [
        Trial(p, settings["reference_calibration_goal_N"], 0, settings["reference_calibration_seed"])
        for p in PROFILES
        if p.split == "train"
    ]
    plant = ContactBatch(trials, SETTINGS)
    ip = IncrementalIP(np.tile(gains, (len(trials), 1)))
    observed = []
    for _ in range(SETTINGS.ticks):
        b = plant.observation()
        observed.append(np.where(plant.active, estimated_slopes(b, cal), np.nan))
        plant.advance(ip(b))
    array = np.stack(observed)
    medians = [float(np.median(col[np.isfinite(col)])) for col in array.T if np.isfinite(col).any()]
    if not medians:
        raise ValueError("No excited training contact for adaptive-reference calibration")
    return {
        "reference_N_per_deg": float(np.median(medians)),
        "by_train_profile": {
            t.profile.name: {
                "valid_ticks": int(np.isfinite(col).sum()),
                "median_N_per_deg": float(np.nanmedian(col)) if np.isfinite(col).any() else None,
            }
            for t, col in zip(trials, array.T, strict=True)
        },
    }


class AdaptiveIP:
    def __init__(self, n, gains, reference, thresholds, cfg):
        self.base = np.asarray(gains)
        self.ip = IncrementalIP(np.tile(gains, (n, 1)))
        self.reference, self.thresholds, self.cfg = reference, thresholds, cfg
        self.last_time = np.full(n, -1, np.int64)
        self.estimate = np.full(n, reference)
        self.valid = self.usable = np.zeros(n, dtype=bool)

    def __call__(self, b):
        estimate = estimated_slopes(b, self.thresholds)
        valid = np.isfinite(estimate)
        self.valid = valid
        self.last_time[valid] = b.anchor_ns[valid]
        self.estimate[valid] = estimate[valid]
        usable = (self.last_time >= 0) & (b.anchor_ns - self.last_time <= self.cfg["estimate_expiry_ms"] * MS)
        factor = np.where(usable, self.reference / self.estimate, 1.0)
        factor = np.clip(factor, *self.cfg["adaptive_multiplier_bounds"])
        self.usable = usable
        self.ip.kp, self.ip.ki = self.base[:, None] * factor
        return self.ip(b)


class Learned:
    """Candidate-only adapter shared by C3/C4/C5. No controller or privileged plant state enters it."""

    def __init__(self, model, max_age_ms):
        self.model = model.eval()
        self.max_age_ms = max_age_ms

    def __call__(self, b):
        def source(i, values, clock, arrivals, mask):
            vector = values[i].reshape(len(mask[i]), 2 if values.ndim == 3 else 1)
            keep = mask[i] & np.isfinite(vector).all(1)
            return Samples(clock[i, keep], arrivals[i, keep], vector[keep])

        histories = []
        for i, t in enumerate(b.anchor_ns):
            f = source(i, b.force, b.force_time_ns, b.force_arrival_ns, b.force_mask)
            q = source(i, b.position, b.position_time_ns, b.position_time_ns, b.position_mask)
            u = source(i, b.command, b.command_time_ns, b.command_time_ns, b.command_mask)
            histories.append(
                encode_history(
                    f, q, u, decision_ns=int(t), start_ns=int(t) - 200 * MS, max_age_ms=self.max_age_ms
                )
            )
        with torch.inference_mode():
            return self.model(
                torch.from_numpy(np.stack([h.bins for h in histories])),
                torch.from_numpy(np.stack([h.state for h in histories])),
                torch.as_tensor(b.target_n, dtype=torch.float32),
            ).numpy()


def first_confirmed(times, inside, eligible, dwell_ns, max_gap_ns=60 * MS):
    start = None
    previous = None
    for t, valid in zip(times, inside & eligible, strict=True):
        if previous is not None and t - previous > max_gap_ns:
            start = None
        previous = t
        if not valid:
            start = None
        elif start is None:
            start = int(t)
        elif t - start >= dwell_ns:
            return start, int(t)
    return None, None


def score(case, clocks, measured, raw_times, fingers, delta, active, cfg):
    """Inputs are measured signals. Times are relative to takeover; retain the full planned denominator."""
    target, dwell = case.target_n, round(cfg["dwell_s"] * 1e9)
    onset, end = round(SETTINGS.pulse_start_s * 1e9), round(SETTINGS.pulse_end_s * 1e9)
    inside = abs(measured - target) <= cfg["band_N"]
    pre = clocks < onset
    entry, settled = first_confirmed(clocks, inside, active & pre, dwell)
    pre_stable = settled is not None and bool(
        (inside & active)[pre & (clocks >= clocks[pre][-1] - dwell)].all()
    )
    pulse = (clocks >= onset) & (clocks < end)
    departed = bool(case.pulse_sign and np.any(active & pulse & ~inside))
    post_entry, confirm = first_confirmed(clocks, inside, active & (clocks >= end), dwell)
    # A trip during a native substep terminates observation at that substep, including the causal trigger.
    hit = np.flatnonzero(fingers.max(1) > SETTINGS.finger_limit_n)
    stop = int(hit[0]) if len(hit) else None
    observable = fingers if stop is None else fingers[: stop + 1]
    raw_mean = observable.mean(1)
    stopped = stop is not None
    eligible = bool(case.pulse_sign and pre_stable and departed)
    returned = bool(eligible and confirm is not None)
    relapsed = bool(returned and np.any(active & (clocks > confirm) & ~inside))
    observed = abs(measured[active] - target)
    accepted = delta[np.arange(len(delta)) <= (stop // SUBSTEPS if stopped else len(delta))]
    signs = np.sign(accepted[abs(accepted) > cfg["action_sign_deadband_deg"]])
    last_stable = bool(not stopped and (inside & active)[clocks >= clocks[-1] - dwell].all())
    return {
        "completed": not stopped,
        "protection": stopped,
        "planned_ticks": len(clocks),
        "valid_ticks": len(observed),
        "mae_observed_N": float(observed.mean()) if len(observed) else None,
        "mae_planned_penalized_N": (
            float(observed.sum()) + (len(clocks) - len(observed)) * SETTINGS.finger_limit_n
        )
        / len(clocks),
        "max_overshoot_N": max(0.0, float(raw_mean.max()) - target),
        "max_undershoot_N": max(0.0, target - float(raw_mean.min())),
        "peak_left_N": float(observable[:, 0].max()),
        "peak_right_N": float(observable[:, 1].max()),
        "build_entry_s": entry / 1e9 if entry is not None else None,
        "build_confirm_s": settled / 1e9 if settled is not None else None,
        "pre_stable": pre_stable,
        "pulse_attempt": bool(case.pulse_sign),
        "departed": departed,
        "eligible_departure": eligible,
        "confirmed_return": returned,
        "recovered": bool(returned and not stopped and not relapsed and last_stable),
        "return_entry_after_end_s": (post_entry - end) / 1e9 if returned else None,
        "return_confirm_after_end_s": (confirm - end) / 1e9 if returned else None,
        "relapsed_after_return": relapsed,
        "end_stable": last_stable,
        "in_band_fraction_planned": float((inside & active).mean()),
        "command_reversals": int((signs[1:] != signs[:-1]).sum()),
        "command_travel_deg": float(abs(accepted).sum()),
        "stop_source_ns": int(raw_times[stop]) if stopped else None,
        "trigger_left_N": float(fingers[stop, 0]) if stopped else None,
        "trigger_right_N": float(fingers[stop, 1]) if stopped else None,
    }


def simulate(cases, policy, cfg):
    plant = ContactBatch(cases, SETTINGS)
    if isinstance(policy, HistoricGRU):
        policy.warm(plant)
    first = plant.observation()
    t0 = int(first.force_time_ns[0, -1])
    b, deltas, forces, times = first, [], [], []
    valid_counts, applied_counts = np.zeros(len(cases), int), np.zeros(len(cases), int)
    for _ in range(SETTINGS.ticks):
        proposed = policy(b)
        if isinstance(policy, AdaptiveIP):
            valid_counts += policy.valid & plant.active
            applied_counts += policy.usable & plant.active
        result = plant.advance(proposed)
        deltas.append(result["delta"])
        b = plant.observation()
        forces.append(b.force[:, -SUBSTEPS:].copy())
        times.append(b.force_time_ns[0, -SUBSTEPS:] - t0)
    raw_times = np.concatenate(times)
    clocks = raw_times[SUBSTEPS - 1 :: SUBSTEPS]
    raw = np.concatenate(forces, axis=1)
    rows = []
    for i, case in enumerate(cases):
        crossing = np.flatnonzero(raw[i].max(1) > SETTINGS.finger_limit_n)
        expected = int(crossing[0]) // SUBSTEPS if len(crossing) else -1
        if expected != plant.stop_tick[i]:
            raise ValueError("Measured native threshold crossing disagrees with plant protection receipt")
        active = clocks <= raw_times[crossing[0]] if len(crossing) else np.ones(len(clocks), dtype=bool)
        observed = raw[i, SUBSTEPS - 1 :: SUBSTEPS].mean(1)
        row = score(case, clocks, observed, raw_times, raw[i], np.array(deltas)[:, i], active, cfg)
        if isinstance(policy, AdaptiveIP):
            row.update(slope_valid_calls=int(valid_counts[i]), adaptive_gain_calls=int(applied_counts[i]))
        rows.append(
            {
                "profile": case.profile.name,
                "seed": case.seed,
                "pulse": case.pulse_sign,
                "target_N": case.target_n,
                **row,
            }
        )
    return rows


CONTACT_AXES = ("stiffness_n_deg", "curvature", "relaxation_fraction", "relaxation_s")


def evaluation_digest(cfg, response, *, include_winner=True):
    """Bind the comparison settings, scoring implementation, classical calibration and observed-input adapters."""
    files = [
        Path("examples/force_student/stage8_feedback.py"),
        Path("examples/force_student/stage8_feedback_protocol.py"),
        Path("examples/force_student/stage9a_benchmark.py"),
        Path("src/lerobot/force_student/contact_simulation.py"),
    ]
    selection = {
        k: cfg[k]
        for k in (
            "control_hz",
            "force_hz",
            "band_N",
            "dwell_s",
            "action_sign_deadband_deg",
            "classic_selection",
        )
    }
    if include_winner:
        files.extend(
            [
                Path(cfg["current_gain_file"]),
                Path(cfg["stage8_gain_file"]),
                Path(cfg["local_slope_calibration"]),
                Path("examples/force_student/stage7_contact.py"),
                Path("src/lerobot/force_student/contact_response.py"),
                Path("src/lerobot/force_student/multiscale_feedback.py"),
                Path("src/lerobot/force_student/causal.py"),
            ]
        )
    data = {
        "configuration": {k: v for k, v in cfg.items() if k != "sealed_suite"}
        if include_winner
        else selection,
        "response": response if include_winner else None,
        "source_sha256": {p.as_posix(): sha256_file(ROOT / p) for p in files},
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def tune_ip(cfg, response, output):
    """Re-rank the archived 64-pair grid on the original 60 train/development cases with measured scoring."""
    cases = scenarios("tuning")
    if any(t.profile.split not in ("train", "dev") for t in cases):
        raise ValueError("Tuning split contains a sealed profile")
    output.mkdir(parents=True, exist_ok=False)
    records, scores = [], []
    for start in range(0, len(GAINS), 4):
        chunk = GAINS[start : start + 4]
        policy = IncrementalIP(np.repeat(np.asarray(chunk), len(cases), axis=0))
        rows = simulate(cases * len(chunk), policy, cfg)
        for i, (kp, ki) in enumerate(chunk):
            group = rows[i * len(cases) : (i + 1) * len(cases)]
            g = pd.DataFrame(group)
            disturbed = g[g.pulse_attempt]
            adverse = (
                ~disturbed.pre_stable
                | disturbed.protection
                | ~disturbed.end_stable
                | (disturbed.departed & ~disturbed.recovered)
            )
            score_tuple = [
                float(g.protection.mean()),
                float((~g.pre_stable).mean()),
                float(adverse.mean()),
                float(
                    g.mae_planned_penalized_N.mean()
                    + 0.002 * g.command_travel_deg.mean()
                    + 0.035 * g.max_overshoot_N.mean()
                ),
            ]
            scores.append({"grid_index": start + i, "kp": kp, "ki": ki, "objective": score_tuple})
            records.extend({"grid_index": start + i, "kp": kp, "ki": ki, **row} for row in group)
    path = output / "trials.csv"
    pd.DataFrame(records).to_csv(path, index=False)
    winner = min(scores, key=lambda s: (s["objective"], s["grid_index"]))
    receipt = {
        "selected": winner,
        "ranked_grid": scores,
        "gain_pairs": len(scores),
        "cases_per_pair": len(cases),
        "physical_trials": 0,
        "archived_winner": read(ROOT / cfg["stage8_gain_file"])["selected"]["all"],
        "trial_table_sha256": sha256_file(path),
        "selection_definition_sha256": evaluation_digest(cfg, response, include_winner=False),
    }
    (output / "winner.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Measured train/development winner", winner)


def cases_from_file(path, cfg, response):
    suite = read(path)
    if suite["role"] not in ("development", "sealed_unknown_contact"):
        raise ValueError("Declare the evaluation split")
    profiles = [ContactProfile(**p) for p in suite["profiles"]]
    for p in profiles:
        physical = [getattr(p, k) for k in (*CONTACT_AXES, "servo_s", "max_speed_deg_s", "noise_n")]
        if (
            not np.isfinite(physical).all()
            or min(physical) < 0
            or min(p.stiffness_n_deg, p.servo_s, p.relaxation_s, p.max_speed_deg_s) <= 0
            or type(p.delay_samples) is not int
            or not 0 <= p.delay_samples <= WARM_TICKS * SUBSTEPS
        ):
            raise ValueError("Invalid contact parameters or actuator delay outside simulated prehistory")
    by_name = {p.name: p for p in profiles}
    if len(by_name) != len(profiles):
        raise ValueError("Duplicate profile identity")
    if suite["role"] == "sealed_unknown_contact":
        freeze = cfg.get("sealed_suite")
        if not freeze or sha256_file(path) != freeze["sha256"]:
            raise ValueError("Unknown-contact suite needs its independently frozen fingerprint")
        if suite.get("evaluation_definition_sha256") != evaluation_digest(cfg, response):
            raise ValueError("Controller settings or scoring differ from the frozen evaluation definition")
        used = list(PROFILES)
        seeds = set(TUNE_SEEDS + TRAIN_SEEDS + TEST_SEEDS) | {
            cfg["development_seed"],
            cfg["reference_calibration_seed"],
        }
        for record in freeze["additional_development_suites"]:
            dev_path = path.parent / record["path"]
            if sha256_file(dev_path) != record["sha256"]:
                raise ValueError("Known development suite differs from its frozen identity")
            dev = read(dev_path)
            used.extend(ContactProfile(**p) for p in dev["profiles"])
            seeds.update(t["seed"] for t in dev["trials"])
        if seeds & {t["seed"] for t in suite["trials"]}:
            raise ValueError("Previously used noise seed in the sealed suite")
        threshold = np.array([freeze["contact_separation"][k] for k in CONTACT_AXES])
        if not np.isfinite(threshold).all() or (threshold <= 0).any():
            raise ValueError("Specify development-frozen resolution for contact separation")
        for p in profiles:
            for known in used:
                distance = np.array([abs(getattr(p, k) - getattr(known, k)) for k in CONTACT_AXES])
                if p.name == known.name or (distance < threshold).all():
                    raise ValueError("Previously public or indistinguishable contact in the sealed suite")
            used.append(p)
        if not suite.get("session_id"):
            raise ValueError("Sealed suite requires an independent evaluation session")
    cases = [Trial(by_name[s["profile"]], s["target_N"], s["pulse"], s["seed"]) for s in suite["trials"]]
    identity = [
        (
            tuple(
                asdict(c.profile)[k]
                for k in (*CONTACT_AXES, "servo_s", "delay_samples", "max_speed_deg_s", "noise_n")
            ),
            c.target_n,
            c.pulse_sign,
            c.seed,
        )
        for c in cases
    ]
    if (
        not cases
        or len(set(identity)) != len(cases)
        or any(
            c.pulse_sign not in (-1, 0, 1) or c.target_n <= 0 or not np.isfinite(c.target_n) for c in cases
        )
    ):
        raise ValueError("Empty suite or duplicate full trial")
    return cases, suite["role"]


def training_receipts(weights):
    """Check the matched comparisons when the named cohorts are supplied together."""
    fingerprints = {}
    for name, saved in weights.items():
        r = saved["training"]
        ordinary, recovery = set(r["ordinary_uids"]), set(r["recovery_uids"])
        if (
            ordinary & recovery
            or not ordinary
            or len(ordinary) != len(r["ordinary_uids"])
            or len(recovery) != len(r["recovery_uids"])
            or (name == "C3") != (not recovery)
            or (name == "C5") != (r["aux_weight"] > 0)
            or not np.isfinite(r["aux_weight"])
            or r["aux_weight"] < 0
        ):
            raise ValueError(f"Invalid demonstration identity or loss for {name}")
        if not r["session_ids"] or not r["init_sha256"] or not r["bc_labels_sha256"]:
            raise ValueError(f"Missing training provenance for {name}")
        if name == "C5" and (not r["aux_uids"] or not set(r["aux_uids"]) <= ordinary | recovery):
            raise ValueError("Auxiliary supervision must use the same registered BC demonstrations")
        fingerprints[name] = r
    if len(weights) >= 2:
        baseline = next(iter(fingerprints.values()))
        for r in fingerprints.values():
            common = ("seed", "batch_size", "updates", "optimizer", "learning_rate", "init_sha256")
            if any(r[k] != baseline[k] for k in common) or (
                len(r["ordinary_uids"]) + len(r["recovery_uids"])
                != len(baseline["ordinary_uids"]) + len(baseline["recovery_uids"])
            ):
                raise ValueError("Unequal GRU training budget or initialization")
    if "C4" in weights and "C5" in weights:
        a, b = fingerprints["C4"], fingerprints["C5"]
        if (
            set(a["ordinary_uids"]) != set(b["ordinary_uids"])
            or set(a["recovery_uids"]) != set(b["recovery_uids"])
            or any(a[k] != b[k] for k in ("bc_labels_sha256", "minibatch_order_sha256"))
            or set(a["session_ids"]) != set(b["session_ids"])
        ):
            raise ValueError("C4 and C5 need identical BC data and sampling order")
    if "C3" in weights:
        ordinary = set(fingerprints["C3"]["ordinary_uids"])
        for name in ("C4", "C5"):
            if name in weights and (
                not set(fingerprints[name]["ordinary_uids"]) <= ordinary
                or set(fingerprints[name]["recovery_uids"]) & ordinary
            ):
                raise ValueError("Recovery demonstrations must replace a subset of the ordinary cohort")
    return fingerprints


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--print-definition",
        action="store_true",
        help="Print the digest to pre-register in a future sealed suite",
    )
    p.add_argument(
        "--tune-ip",
        action="store_true",
        help="Run development-only I-P selection; produces no learned weights",
    )
    p.add_argument("--config", type=Path, default=OUT / "protocol.json")
    p.add_argument("--suite", type=Path, help="Optional independently frozen suite JSON")
    p.add_argument("--weights", nargs="*", default=[], help="C3=path C4=path C5=path")
    args = p.parse_args()
    torch.set_num_threads(1)
    config = read(args.config)
    cfg = config["benchmark"]
    if args.print_definition:
        print(evaluation_digest(cfg, config["response"]))
        return
    if args.output is None:
        p.error("--output is required for a run")
    if (CONTROL_HZ, RAW_HZ, cfg["band_N"]) != (cfg["control_hz"], cfg["force_hz"], SETTINGS.band_n):
        raise ValueError("Clock or scoring configuration differs from the frozen simulator")
    if args.tune_ip:
        tune_ip(cfg, config["response"], args.output)
        return
    gains_path = ROOT / cfg["current_gain_file"]
    gain_receipt = read(gains_path)
    if gain_receipt["selection_definition_sha256"] != evaluation_digest(
        cfg, config["response"], include_winner=False
    ):
        raise ValueError("I-P winner belongs to a different development scoring or controller definition")
    tuned = gain_receipt["selected"]
    gains = np.array([tuned["kp"], tuned["ki"]])
    cal = read(ROOT / cfg["local_slope_calibration"])["calibration"]
    calibration = calibrate(cfg, gains, cal)
    cases, role = (
        cases_from_file(args.suite, cfg, config["response"])
        if args.suite
        else (
            [
                Trial(p, cfg["development_goal_N"], pulse, cfg["development_seed"])
                for p in PROFILES
                if p.split == "dev"
                for pulse in (-1, 0, 1)
            ],
            "development",
        )
    )
    n = len(cases)
    methods = {
        "C0": IncrementalIP(np.tile(cfg["uniform_kp_ki"], (n, 1))),
        "C1": IncrementalIP(np.tile(gains, (n, 1))),
        "C2": AdaptiveIP(n, gains, calibration["reference_N_per_deg"], cal, cfg),
    }
    original = read(ROOT / "b601_student_default.json")
    checkpoint = ROOT / original["checkpoint"]
    if sha256_file(checkpoint) != original["sha256"]:
        raise ValueError("Historical GRU identity mismatch")
    methods["C3_historical_anchor"] = HistoricGRU(checkpoint)
    fingerprints = {"C3_historical_anchor": original["sha256"]}
    loaded = {}
    for spec in args.weights:
        name, path = spec.split("=", 1)
        if name not in ("C3", "C4", "C5") or name in methods:
            raise ValueError("Use one checkpoint for each requested learned arm")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (
            saved["method"] != name
            or saved["schema"] != "b601.response_bc/1"
            or saved["unit"] != "delta_close_deg_per_decision"
        ):
            raise ValueError("Learned arm, contract or output unit mismatch")
        model = ContactFeedbackGRU()
        model.load_state_dict(saved["model"], strict=True)
        methods[name] = Learned(model, tuple(config["response"]["current_max_age_ms"]))
        fingerprints[name] = sha256_file(Path(path))
        loaded[name] = saved
    learning = training_receipts(loaded)
    if role == "sealed_unknown_contact":
        freeze = cfg["sealed_suite"]
        if freeze["checkpoint_sha256"] != fingerprints or set(freeze["methods"]) != set(methods):
            raise ValueError("Controllers must be frozen before opening an unknown-contact suite")
        if any(read(args.suite)["session_id"] in item["session_ids"] for item in learning.values()):
            raise ValueError("Sealed evaluation session was used for training")
    args.output.mkdir(parents=True, exist_ok=False)
    trials = []
    for method, policy in methods.items():
        rows = simulate(cases, policy, cfg)
        for row in rows:
            trials.append({"method": method, **row})
    pd.DataFrame(trials).to_csv(args.output / "trials.csv", index=False)
    receipt = {
        "role": role,
        "cases_per_method": n,
        "methods": list(methods),
        "pending_weights": [m for m in ("C3", "C4", "C5") if m not in methods],
        "checkpoint_sha256": fingerprints,
        "reference_calibration": calibration,
        "plant": asdict(SETTINGS),
        "training_provenance": learning,
        "protocol_sha256": sha256_file(args.config),
        "measured_tuning_sha256": sha256_file(gains_path),
        "evaluation_definition_sha256": evaluation_digest(cfg, config["response"]),
        "suite_sha256": sha256_file(args.suite) if args.suite else None,
        "input": "FeedbackBatch before proposal; post-step native noisy force for scoring",
        "physical_grasps": 0,
        "training_updates": 0,
    }
    (args.output / "receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(role, n, "paired scenarios per method", list(methods), "unavailable", receipt["pending_weights"])


if __name__ == "__main__":
    main()
