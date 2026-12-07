"""Preregistered hypothetical contact conditions and closed-loop score definitions."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product

import numpy as np

from lerobot.force_student.contact_simulation import DT, ContactProfile, SimSettings, Trial

PROFILES = [
    ContactProfile("train_soft1", "soft", "train", 0.14, 0.30, 0.12, 0.40, 0.036, 6, 80, 0.024),
    ContactProfile("train_soft2", "soft", "train", 0.26, 0.07, 0.04, 0.75, 0.050, 3, 100, 0.036),
    ContactProfile("train_firm1", "firm", "train", 0.47, 0.15, 0.04, 0.60, 0.035, 4, 85, 0.024),
    ContactProfile("train_firm2", "firm", "train", 0.75, 0.08, 0.09, 0.30, 0.050, 7, 100, 0.035),
    ContactProfile("dev_soft", "soft", "dev", 0.19, 0.22, 0.17, 0.55, 0.043, 5, 85, 0.030),
    ContactProfile("dev_firm", "firm", "dev", 0.61, 0.18, 0.07, 0.48, 0.043, 6, 90, 0.030),
    ContactProfile("test_soft1", "soft", "test", 0.105, 0.42, 0.18, 0.65, 0.054, 8, 75, 0.031),
    ContactProfile("test_soft2", "soft", "test", 0.30, 0.58, 0.07, 0.33, 0.033, 4, 90, 0.038),
    ContactProfile("test_firm1", "firm", "test", 0.86, 0.13, 0.03, 0.38, 0.047, 7, 95, 0.033),
    ContactProfile("test_firm2", "firm", "test", 0.53, 0.35, 0.22, 0.95, 0.060, 9, 80, 0.025),
]
SETTINGS = SimSettings()
REAL_VARIANTS = ("S0", "S1", "S2", "S3", "S4", "S5")
SYN_VARIANTS = ("S0", "S1", "S2", "S4")
SEEDS = (42, 43, 44)
TUNE_SEEDS = (111, 222)
TRAIN_SEEDS = (313, 414, 515, 616, 717, 818)
TEST_SEEDS = (1103, 1207, 1301)
TRAIN_FORCES = (3.0, 5.0)
DEV_FORCES = (4.0,)
TEST_FORCES = (3.5, 6.0)
GAINS = tuple(
    product((0.0, 0.5, 1.25, 2.0, 2.5, 3.5, 5.0, 7.0), (4.0, 8.0, 12.0, 18.0, 25.0, 36.0, 50.0, 72.0))
)
PULSES = (-1, 0, 1)


def scenarios(use):
    if use == "tuning":
        return [
            Trial(p, goal, pulse, seed)
            for p in PROFILES
            if p.split in ("train", "dev")
            for goal in (TRAIN_FORCES if p.split == "train" else DEV_FORCES)
            for pulse in PULSES
            for seed in TUNE_SEEDS
        ]
    if use == "demonstrations":
        return [
            Trial(p, goal, pulse, seed)
            for p in PROFILES
            if p.split == "train"
            for goal in TRAIN_FORCES
            for pulse in PULSES
            for seed in TRAIN_SEEDS
        ]
    if use == "evaluation":
        return [
            Trial(p, goal, pulse, seed)
            for p in PROFILES
            if p.split == "test" or p.name in ("train_soft1", "train_firm1")
            for goal in (*TRAIN_FORCES, *TEST_FORCES)
            for pulse in PULSES
            for seed in TEST_SEEDS
        ]
    raise ValueError(use)


def preregistration():
    return {
        "version": "1.0.0",
        "scope": "Hypothetical action-dependent local feedback only; no slip, object transport, material calibration or physical grasp outcome.",
        "plant": asdict(SETTINGS),
        "native_hz": 400,
        "control_hz": 50,
        "contact_profiles": [asdict(p) for p in PROFILES],
        "trial_initialization": "0.22 N relaxed equilibrium; 420 ms of stationary, noisy prehistory. Contact opening is random and independent of profile, uniformly -238..-105 motor degrees. No arm or grasp acquisition.",
        "disturbance": "The surface moves by signed 4 motor degrees from 2.0 to 2.8 s then returns; + weakens load and - compresses. Zero is a paired undisturbed control. Joint travel, not force, is held equal.",
        "target_sets": {
            "train": TRAIN_FORCES,
            "gain_development": DEV_FORCES,
            "held_out_sim": TEST_FORCES,
            "exposure": "A goal may be untrained for synthetic policy II yet previously queried or trained in real-data I. 3.5 and 6 are simulation test goals; 6 was previously probed in real project.",
        },
        "seeds": {
            "tune": TUNE_SEEDS,
            "synthetic_collection": TRAIN_SEEDS,
            "final_evaluation": TEST_SEEDS,
            "weights": SEEDS,
        },
        "trials": {name: len(scenarios(name)) for name in ("tuning", "demonstrations", "evaluation")},
        "two_supervisors": {
            "mixed_AB": "A=(2.5,12) and B=(2,25); balance trial assignment within each train profile/target/disturbance across six seeds. Both are genuine recorded I-P settings.",
            "family_selected": "Use the development-frozen best gain pair for a supplied broad soft/firm family. The learned policy is never told either the family or the gain.",
        },
        "classic_tuning": {
            "grid_kp_ki": GAINS,
            "families": ["soft", "firm"],
            "selector": "Compare preregistered tuples lexicographically: early-stop fraction, pre-disturbance settling failure, all-disturbance recovery failure, mean horizon-penalized MAE+0.002*mean absolute correction travel+0.035*mean peak overshoot. Break numeric ties by grid order. Each complete setup/paired seed weighs one. Uniform and broad-family controllers use the same search. No retuning on final held-out profiles or goals.",
        },
        "experiments": {
            "I": {
                "real_only": REAL_VARIANTS,
                "weight_seed_preselected": 42,
                "legacy": ["frozen_20261117", "round3_total_s42"],
            },
            "II": {
                "synthetic_only": SYN_VARIANTS,
                "sources": ["mixed_AB", "family_selected"],
                "training": "Three fixed seeds, each 500 AdamW updates, batch128, lr3e-4, SmoothL1, fixed last step, training-only finite-value normalization. Same architecture/input encoder for I and II. No augmenting real actions with false goals.",
            },
        },
        "diagnostic": "Real 2735 actions: fixed A, fixed B, two-parameter least squares only on 2237 training actions, oracle recorded gains, three Stage7 B2 no-gain models. Test in two development recordings. Use archived exact I-P counterfactual basis, no extra real-data acquisition or re-audit.",
        "metrics": {
            "primary": "Mean absolute target error in N over simulated true mean two-finger force; observed and fixed-horizon early-stop penalty (12 N per missing tick) are both stored.",
            "band": "+/-0.35 N, first ten consecutive in-band decisions before pulse; post-pulse first ten consecutive in-band decisions, measured from 2.80 s. Report median only among successes and failure denominator.",
            "recovery": "For all nonzero pulse trials require pre-pulse settling, a completed run and sustained post-pulse band return. A separate stricter denominator additionally requires an actual band departure during pulse; non-departures are counted separately.",
            "safety": "12 N measured single-finger software threshold stops simulated actions; count stops/rate, physical peak overshoot and peak per finger, score full planned duration for in-band fraction. No hardware safety claim.",
            "motion": "Sum of absolute submitted delta degrees, and sign reversals on successive moves larger than 0.02 degrees ignoring intermediate holds.",
        },
        "stopping": "One fixed plant and protocol, one 64-pair calibration on train/development, 24 synthetic weights, one paired final evaluation. Verify deterministic dynamics, strong reference on benign cases, model reload and independent trace recomputation. Stop after budget even if a learned variant fails.",
    }


def first_band_start(mask, n):
    if len(mask) < n:
        return None
    hits = np.flatnonzero(np.convolve(mask.astype(int), np.ones(n, dtype=int), mode="valid") == n)
    return int(hits[0]) if len(hits) else None


def trial_metrics(trial, track, i, config=SETTINGS):
    valid = track["active"][:, i]
    ticks = int(valid.sum())
    target, error = trial.target_n, track["force"][:, i] - trial.target_n
    active_band = valid & (abs(error) <= config.band_n)
    # The label for decision k is the force after its eight physical steps, at (k+1)/50 s.
    sample_s = (np.arange(config.ticks) + 1) * DT
    pre = sample_s < config.pulse_start_s - 1e-10
    pulse = (sample_s >= config.pulse_start_s - 1e-10) & (sample_s < config.pulse_end_s - 1e-10)
    post = sample_s >= config.pulse_end_s - 1e-10
    pre_start = first_band_start(active_band[pre], config.sustain_ticks)
    post_start = first_band_start(active_band[post], config.sustain_ticks)
    stopped = bool(track["stop_tick"][i] >= 0)
    departed = bool(np.any(pulse & valid & ~active_band))
    recovered = bool(
        trial.pulse_sign != 0 and pre_start is not None and post_start is not None and not stopped
    )
    observed_error = abs(error[valid])
    delta = track["delta"][:, i][valid]
    signs = np.sign(delta[abs(delta) > 0.02])
    return {
        "profile": trial.profile.name,
        "family": trial.profile.family,
        "contact_set": "novel" if trial.profile.split == "test" else trial.profile.split,
        "force_set": "novel" if target in TEST_FORCES else ("dev" if target in DEV_FORCES else "seen"),
        "target_N": target,
        "pulse": trial.pulse_sign,
        "trial_seed": trial.seed,
        "ticks_executed": ticks,
        "early_stop": stopped,
        "limit_exceeded": stopped,
        "mae_observed_N": float(observed_error.mean()),
        "mae_planned_N": float(
            (observed_error.sum() + (config.ticks - ticks) * config.finger_limit_n) / config.ticks
        ),
        "overshoot_N": max(float(np.max(track["raw_peak_mean"][:, i][valid])) - target, 0.0),
        "peak_one_finger_N": float(np.max(track["raw_peak_finger"][:, i][valid])),
        "band_fraction_planned": active_band.mean(),
        "settled_before_pulse": pre_start is not None,
        "settling_s": (pre_start + 1) * DT if pre_start is not None else np.nan,
        "departed_during_pulse": departed if trial.pulse_sign else False,
        "eligible_departure": bool(trial.pulse_sign and pre_start is not None and departed),
        "recovered": recovered if trial.pulse_sign else None,
        "recovery_after_end_s": post_start * DT if recovered else np.nan,
        "sign_reversals": int(np.sum(signs[1:] != signs[:-1])),
        "cumulative_abs_delta_deg": float(abs(delta).sum()),
        "saturated_actions": int(track["clipped"][:, i][valid].sum()),
    }
