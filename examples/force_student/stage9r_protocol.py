"""Paired 9A-style scoring and I-P development tuning for the switch-and-pulse experiment."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
from stage8_feedback import IncrementalIP
from stage8_feedback_protocol import GAINS
from stage9a_benchmark import AdaptiveIP, first_confirmed, read
from stage9r_env import (
    DEV_CONTACTS,
    HOLDOUT_CONTACTS,
    PLANT,
    SINGLE,
    TRAIN_CONTACTS,
    Case,
    ContactEnv,
    encode,
)

from lerobot.force_student.contact_simulation import CONTROL_NS

ROOT = Path(__file__).resolve().parents[2]
STAGE9A = ROOT / "outputs/b601_stage9a"
ADAPT_CONFIG = read(STAGE9A / "protocol.json")["benchmark"]
CAL_PATH = ROOT / "outputs/b601_contact_dynamics_pilot/prediction_config_decision_timing.json"
ADAPT_THRESHOLDS = read(CAL_PATH)["calibration"]
ADAPT_REFERENCE = read(STAGE9A / "development_benchmark/receipt.json")["reference_calibration"]
ACTION_DEADBAND = ADAPT_CONFIG["action_sign_deadband_deg"]
DWELL_NS = round(ADAPT_CONFIG["dwell_s"] * 1e9)
PRELOADS = (0.22, 1.60)
GOALS = ((3.0, 5.0), (5.0, 3.0))
NEW_GOALS = ((3.5, 5.75), (5.75, 3.5))
PULSES = (-1, 0, 1)


def cases(profiles, seeds, *, goals=GOALS, preloads=PRELOADS):
    return [
        Case(p, preload, first, second, pulse, seed)
        for p, preload, (first, second), pulse, seed in product(profiles, preloads, goals, PULSES, seeds)
    ]


def development_panels(phase):
    if phase == "single":
        return {"single_dev": cases(SINGLE, (22011, 22037))}
    return {"multi_dev": cases(DEV_CONTACTS, (22109, 22117))}


def frozen_panels(phase):
    if phase == "single":
        return {"single_frozen": cases(SINGLE, (42013, 42043, 42061))}
    return {
        "known_contact": cases(TRAIN_CONTACTS, (42101, 42131)),
        "new_contact": cases(HOLDOUT_CONTACTS[:2], (42307, 42331, 42337)),
        "new_contact_and_force": cases(HOLDOUT_CONTACTS[:2], (42403, 42407, 42409), goals=NEW_GOALS),
        "stress": cases(HOLDOUT_CONTACTS[2:], (42509, 42533), goals=NEW_GOALS),
    }


def classic(n, gains, adaptive=False):
    if adaptive:
        return AdaptiveIP(n, gains, ADAPT_REFERENCE["reference_N_per_deg"], ADAPT_THRESHOLDS, ADAPT_CONFIG)
    return IncrementalIP(np.tile(gains, (n, 1)))


def score(case, env, target, raw, raw_ok, delta, projected, returns, terminal):
    """Take one score per trial. After a native trip, missing ticks retain the 9A penalty."""
    settings = env.settings
    measured = raw[:, -1].mean(1)
    active = raw_ok[:, -1]
    inside = (np.abs(measured - target) <= settings.band_n) & active
    clocks = CONTROL_NS * np.arange(1, settings.ticks + 1)
    pulse_start = round(settings.pulse_start_s * 1e9)
    pulse_end = round(settings.pulse_end_s * 1e9)
    switch = env.switch_tick * CONTROL_NS
    pre = clocks < pulse_start
    pulse_ticks = (clocks >= pulse_start) & (clocks < pulse_end)
    post = (clocks >= pulse_end) & (clocks <= switch)
    changed = clocks > switch
    end = clocks >= clocks[-1] - DWELL_NS
    build_entry, build = first_confirmed(clocks, inside, pre, DWELL_NS)
    pre_stable = build is not None and bool(inside[pre & (clocks >= clocks[pre][-1] - DWELL_NS)].all())
    depart = bool(case.pulse and np.any(active & pulse_ticks & ~inside))
    eligible = pre_stable and depart
    recover_entry, recovery = first_confirmed(clocks, inside, post, DWELL_NS)
    confirmed = eligible and recovery is not None
    relapsed = bool(confirmed and np.any(post & (clocks > recovery) & ~inside))
    settled_to_switch = bool(inside[post & (clocks >= switch - DWELL_NS)].all())
    durable = confirmed and not relapsed and settled_to_switch
    step_entry, step_confirm = first_confirmed(clocks, inside, changed, DWELL_NS)
    step_relapsed = bool(step_confirm is not None and np.any(changed & (clocks > step_confirm) & ~inside))
    last_step_outside = clocks[changed & ~inside].max(initial=switch)
    sustained_entry, sustained_confirm = first_confirmed(
        clocks, inside, changed & (clocks > last_step_outside), DWELL_NS
    )
    finished_stable = bool(inside[end].all())
    planned_loss = np.where(active, np.abs(measured - target), settings.finger_limit_n)
    raw_error = raw.mean(2) - target[:, None]
    signs = np.sign(delta[np.abs(delta) > ACTION_DEADBAND])
    return {
        "case": f"{case.profile.name}/{case.initial_force_n}/{case.first_n}/{case.second_n}/{case.pulse}/{case.seed}",
        "profile": case.profile.name,
        "initial_force_N": case.initial_force_n,
        "first_N": case.first_n,
        "second_N": case.second_n,
        "pulse": case.pulse,
        "seed": case.seed,
        "protection": terminal,
        "failed": terminal
        or not pre_stable
        or not finished_stable
        or (bool(case.pulse) and not settled_to_switch)
        or (eligible and not durable),
        "pre_stable": pre_stable,
        "phase1_last_stable": settled_to_switch,
        "end_stable": finished_stable,
        "departure": depart,
        "eligible_departure": eligible,
        "durable_recovery": durable,
        "relapsed": relapsed,
        "max_overshoot_N": float(np.maximum(raw_error[raw_ok].max(initial=0), 0)),
        "max_undershoot_N": float(np.maximum(-raw_error[raw_ok].min(initial=0), 0)),
        "native_right_peak_N": float(raw[raw_ok, 1].max(initial=0)),
        "native_left_peak_N": float(raw[raw_ok, 0].max(initial=0)),
        "mae_N": float(planned_loss.mean()),
        "observed_mae_N": float(abs(measured[active] - target[active]).mean()) if active.any() else None,
        "pulse_mae_N": float(planned_loss[post].mean()) if case.pulse else None,
        "switch_mae_N": float(planned_loss[changed].mean()),
        "in_band": float(inside.mean()),
        "build_entry_s": None if build_entry is None else build_entry / 1e9,
        "build_s": None if build is None else build / 1e9,
        "recovery_entry_s": (recover_entry - pulse_end) / 1e9 if confirmed else None,
        "recovery_s": (recovery - pulse_end) / 1e9 if confirmed else None,
        "switch_entry_s": None if step_entry is None else (step_entry - switch) / 1e9,
        "switch_s": None if step_confirm is None else (step_confirm - switch) / 1e9,
        "switch_relapsed": step_relapsed,
        "switch_final_entry_s": None if sustained_entry is None else (sustained_entry - switch) / 1e9,
        "switch_final_confirm_s": None if sustained_confirm is None else (sustained_confirm - switch) / 1e9,
        "switch_out_of_band_fraction": float((~inside[changed]).mean()),
        "reversals": int((signs[1:] != signs[:-1]).sum()),
        "travel_deg": float(np.abs(delta).sum()),
        "total_variation_deg": float(np.abs(np.diff(delta)).sum()),
        "projected_ticks": int(projected.sum()),
        "reward_sum": float(returns.sum()),
        "scored_ticks": int(active.sum()),
        "physical_retention": None,
    }


def collect_group(group, make_policy, *, demonstrations=False):
    env = ContactEnv(group)
    policy = make_policy(len(group))
    targets, values, mask, commands, projections, returns, inputs = [], [], [], [], [], [], []
    gain_updates = np.zeros(len(group), dtype=int)
    gain_uses = np.zeros(len(group), dtype=int)
    for _ in range(env.settings.ticks):
        if demonstrations:
            inputs.append(encode(env.batch))
        proposal = policy(env.batch)
        if isinstance(policy, AdaptiveIP):
            gain_updates += policy.valid & env.plant.active
            gain_uses += policy.usable & env.plant.active
        move = env.step(proposal)
        targets.append(move.target_n)
        values.append(move.raw_force)
        mask.append(move.raw_mask)
        commands.append(move.submitted_deg)
        projections.append(move.projected)
        returns.append(move.reward)
    target, raw, valid, delta, projected, reward = [
        np.stack(items) for items in (targets, values, mask, commands, projections, returns)
    ]
    rows = [
        score(
            c,
            env,
            target[:, i],
            raw[:, i],
            valid[:, i],
            delta[:, i],
            projected[:, i],
            reward[:, i],
            bool(env.plant.stop_tick[i] >= 0),
        )
        for i, c in enumerate(group)
    ]
    if isinstance(policy, AdaptiveIP):
        for i, row in enumerate(rows):
            row.update(slope_updates=int(gain_updates[i]), adaptive_ticks=int(gain_uses[i]))
    if not demonstrations:
        return rows, None
    usable = valid[:, :, -1]
    return rows, (np.stack(inputs)[usable], (delta[usable] / PLANT.max_increment_deg).astype(np.float32))


def evaluate(panel, make_policy, *, demonstrations=False):
    rows, data = [], []
    for preload in sorted({case.initial_force_n for case in panel}):
        group = [case for case in panel if case.initial_force_n == preload]
        group_rows, samples = collect_group(group, make_policy, demonstrations=demonstrations)
        rows.extend(group_rows)
        if samples is not None:
            data.append(samples)
    if demonstrations:
        return rows, tuple(np.concatenate(x) for x in zip(*data, strict=True))
    return rows


def selection(rows):
    """The 9A priority order, additionally checking stable completion after a target switch."""
    disturbed = [r for r in rows if r["pulse"]]
    return (
        float(np.mean([r["protection"] for r in rows])),
        float(np.mean([not r["pre_stable"] for r in rows])),
        float(np.mean([r["failed"] for r in disturbed])),
        float(np.mean([r["failed"] for r in rows])),
        float(np.mean([r["mae_N"] + 0.002 * r["travel_deg"] + 0.035 * r["max_overshoot_N"] for r in rows])),
    )


def tuning_cases(phase):
    profiles = SINGLE if phase == "single" else (*TRAIN_CONTACTS, *DEV_CONTACTS)
    return cases(profiles, (12007, 12011))


def tune(phase):
    """Run all Stage 9A grid points independently on the new schedule, vectorized across gains."""
    panel = tuning_cases(phase)
    candidates = [[] for _ in GAINS]
    for preload in PRELOADS:
        group = [c for c in panel if c.initial_force_n == preload]
        for start in range(0, len(GAINS), 8):
            block = GAINS[start : start + 8]
            multiple = np.repeat(block, len(group), axis=0)
            rows, _ = collect_group(group * len(block), lambda _, gains=multiple: IncrementalIP(gains))
            for idx, candidate_rows in enumerate(candidates[start : start + len(block)]):
                lo = idx * len(group)
                candidate_rows.extend(rows[lo : lo + len(group)])
    rank = sorted(range(len(GAINS)), key=lambda i: (*selection(candidates[i]), i))
    selected = rank[0]
    return {
        "gains": GAINS[selected],
        "grid": [
            {
                "gains": GAINS[i],
                "selected": i == selected,
                "objective": selection(candidates[i]),
                "trials": len(candidates[i]),
            }
            for i in rank
        ],
        "cases": [asdict(c) for c in panel],
    }, [dict(row, kp=g[0], ki=g[1]) for g, rows in zip(GAINS, candidates, strict=True) for row in rows]
