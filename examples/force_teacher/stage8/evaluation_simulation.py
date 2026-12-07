"""Adapt existing A2 force-in-contact simulation traces to the common independent-trial reporting layer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from examples.force_student.stage8_feedback_analysis import check_trace

from .evaluation import compare, summarize

ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "outputs/b601_stage8_algorithm/closed_loop"
OUTPUT = ROOT / "outputs/b601_stage8_engineering/evaluation/algorithm_simulation.json"
HISTORY = {
    "IP_unified": "current measured force and previous successful feedback step; single gain pair",
    "IP_family": "same feedback as IP_unified; supplied soft/firm family selects one of two gain pairs",
    "S0": "no tactile; common position/command history",
    "S1": "current bilateral force",
    "S2": "current bilateral force and short trend",
    "S3": "ordered 200 ms force history",
    "S4": "dual-scale short trend plus long histories",
    "S5": "original 100 ms B2 history",
    "GRU_frozen": "archived causal GRU 20 decision history",
    "GRU_total_s42": "archived total-action GRU 20 decision history",
}


def sha(path):
    """Hash the actual frozen input bytes without loading new model code or weights."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_case_keys(cases):
    """A simulation block is one profile, numeric target, pulse and noise seed."""
    keys = ["profile", "target_N", "pulse", "seed"]
    if cases.duplicated(keys).any() or list(cases.trial_index) != list(range(len(cases))):
        raise ValueError("The scenario registry contains a duplicate or unordered scenario")


def label(regime, variant, seed):
    return f"{regime}/{variant}/s{int(seed)}"


def projected_trial(row, *, protocol, dwell_ticks, tactile_history=None):
    """Project a scored simulation attempt to the common comparison layer without synthesizing finger readings."""
    key = label(row.regime, row.variant, row.fit_seed)
    block = f"A2:{row.profile}:{row.target_N:g}N:p{row.pulse:+d}:rng{row.trial_seed}"
    stopped = bool(row.early_stop)
    history = HISTORY[row.variant] if tactile_history is None else tactile_history
    goal = float(row.target_N)
    pulse = int(row.pulse)
    end = round(protocol["plant"]["pulse_end_s"] * 1e9)
    hz = protocol["control_hz"]
    recovered = bool(row.recovered) if pulse else False
    event = []
    if pulse:
        start = round(protocol["plant"]["pulse_start_s"] * 1e9)
        confirmed = (
            end + round((float(row.recovery_after_end_s) + (dwell_ticks - 1) / hz) * 1e9)
            if recovered
            else None
        )
        event.append(
            {
                "event_id": "programmed_surface_pulse",
                "marker_ns": start,
                "end_ns": end,
                "source": "programmed simulation surface displacement",
                "confirmed_ns": confirmed,
                "eligible": bool(row.eligible_departure),
                "returned_to_band": recovered,
                "effective_recovery": recovered and bool(row.eligible_departure) and not stopped,
            }
        )
    return {
        "trial_id": f"{key}/{block}",
        "independent_id": block,
        "comparison_block": block,
        "session_id": "A2-fixed-simulation-protocol",
        "evidence": "simulation",
        "method": {
            "name": key,
            "backbone": "no VLA; simulator supplies numeric setpoint",
            "feedback": row.variant,
            "tactile_history": history,
        },
        "instruction": None,
        "target_schedule_origin_ns": 0,
        "match": {
            "object_instance": row.profile,
            "grasp_point": "not represented by the plant",
            "contact_condition": row.profile,
            "perturbation_protocol": f"{pulse:+d} x 4 degree surface pulse; RNG {row.trial_seed}",
            "arm_motion_id": "no arm degrees of freedom in the plant",
            "handover_id": "starts after established contact; no transfer of control",
            "control_hz": hz,
            "safety_profile": "A2 measured-finger threshold 12 N",
            "instruction_case": f"direct numeric setpoint {goal:g} N",
        },
        "segments": [
            {
                "binding": f"{row.profile}/{goal:g}N",
                "source": {
                    "at_ns": 0,
                    "language_N": None,
                    "predicted_N": None,
                    "effective_N": goal,
                    "effective_source": "simulator setpoint",
                },
            }
        ],
        "arm_motion": None,
        "trial_force_mae_N": float(row.mae_observed_N),
        "force_source": "simulated true bilateral mean normal force on executed steps",
        "native_peak_N": {"left": None, "right": None},
        "archived_max_over_either_finger_N": float(row.peak_one_finger_N),
        "outcomes": {
            "correct_object": None,
            "held_through_transport": None,
            "placed_correctly": None,
            "released_correctly": None,
            "dropped": None,
            "human_takeover": None,
            "protective_stop": stopped,
        },
        "regrasp_verified": False,
        "manipulation_success": False if stopped else None,
        "force_task_success": False if stopped else None,
        "recovery_events": event,
    }


def condition_summary(rows):
    """Count disturbances, actual departures and censored trials on distinct denominators."""
    disturbed = rows.loc[rows.pulse.ne(0)]
    eligible = disturbed.loc[disturbed.eligible_departure]
    returned = disturbed.recovered.astype(bool)
    strict = eligible.recovered.astype(bool)
    times = disturbed.loc[returned, "recovery_after_end_s"]
    return {
        "controller_scenario_results": len(rows),
        "distinct_scenario_keys": int(rows.trial_index.nunique()),
        "planned_ticks": int(len(rows) * 250),
        "total_executed_ticks": int(rows.ticks_executed.sum()),
        "stop_count": int(rows.early_stop.sum()),
        "never_settled_count": int((~rows.settled_before_pulse).sum()),
        "positive_or_negative_pulses": len(disturbed),
        "sham_pulses": int(rows.pulse.eq(0).sum()),
        "broad_returns": int(returned.sum()),
        "broad_nonreturns": int((~returned).sum()),
        "actual_departure_after_pre_settle": len(eligible),
        "actual_departure_returns": int(strict.sum()),
        "actual_departure_nonreturns": int((~strict).sum()),
        "broad_returns_without_eligible_departure": int((returned & ~disturbed.eligible_departure).sum()),
        "mean_observed_true_force_MAE_N": float(rows.mae_observed_N.mean()),
        "mean_penalized_planned_MAE_N": float(rows.mae_planned_N.mean()),
        "mean_planned_band_fraction": float(rows.band_fraction_planned.mean()),
        "mean_trial_peak_overshoot_N": float(rows.overshoot_N.mean()),
        "max_over_trials_and_either_finger_true_N": float(rows.peak_one_finger_N.max()),
        "median_return_entry_after_pulse_end_s_among_broad_returns": None
        if not len(times)
        else float(times.median()),
    }


def build(input_dir=INPUT):
    """Check all original numerical packets and compare only exact scenario-matched methods."""
    registry = json.loads((input_dir / "evaluation_registry.json").read_bytes())
    protocol = json.loads((input_dir / "protocol.json").read_bytes())
    cases = pd.read_csv(input_dir / "evaluation_trials.csv")
    results = pd.read_csv(input_dir / "closed_loop_trials.csv")
    gains = json.loads((input_dir / "tuned_gains.json").read_bytes())
    validate_case_keys(cases)
    plant = protocol["plant"]
    assert (plant["ticks"], protocol["control_hz"], protocol["native_hz"]) == (250, 50, 400)
    assert (plant["band_n"], plant["sustain_ticks"], plant["finger_limit_n"]) == (0.35, 10, 12)
    assert not results.duplicated(["regime", "variant", "fit_seed", "trial_index"]).any()
    records = []
    summaries = {}
    examples = {}
    validation_max = {}
    for spec in registry:
        regime, variant, seed = spec["regime"], spec["variant"], int(spec["fit_seed"])
        group = (
            results.loc[results.regime.eq(regime) & results.variant.eq(variant) & results.fit_seed.eq(seed)]
            .sort_values("trial_index")
            .reset_index(drop=True)
        )
        for a, b in (
            ("trial_index", "trial_index"),
            ("profile", "profile"),
            ("target_N", "target_N"),
            ("pulse", "pulse"),
            ("trial_seed", "seed"),
            ("family", "family"),
        ):
            np.testing.assert_array_equal(group[a], cases[b])
        trace_path = input_dir / spec["trace"]
        if sha(trace_path) != spec["trace_sha256"]:
            raise ValueError("Stored trajectory hash differs from the A2 registry")
        with np.load(trace_path, allow_pickle=False) as trace:
            maxima, _ = check_trace(trace, group, plant, plant["pulse_start_s"], plant["pulse_end_s"])
            assert set(trace.files) == {
                "active",
                "force",
                "measured",
                "raw_peak_mean",
                "raw_peak_finger",
                "q",
                "reference",
                "delta",
                "clipped",
                "stop_tick",
            }
            # Measured force is a distinct noisy bilateral mean at the final native sample of the tick.
            measured_mae = (
                np.where(
                    trace["active"], np.abs(trace["measured"] - group.target_N.to_numpy()[None, :]), 0
                ).sum(0)
                / group.ticks_executed.to_numpy()
            )
            assert np.isfinite(measured_mae).all()
        for name, val in maxima.items():
            validation_max[name] = max(validation_max.get(name, 0.0), val)
        assert np.array_equal(group.early_stop, group.limit_exceeded)
        key = label(regime, variant, seed)
        if key in summaries:
            raise ValueError("Duplicate classifier/weight identity")
        summaries[key] = {
            **condition_summary(group),
            "mean_observed_noisy_sensor_mean_MAE_N": float(measured_mae.mean()),
            "trace_sha256": spec["trace_sha256"],
            "checkpoint_sha256": spec["checkpoint_sha256"],
        }
        if spec["checkpoint_sha256"] is not None:
            assert sha(spec["checkpoint"]) == spec["checkpoint_sha256"]
        for row in group.itertuples():
            attempt = projected_trial(row, protocol=protocol, dwell_ticks=plant["sustain_ticks"])
            records.append(attempt)
            if attempt["outcomes"]["protective_stop"]:
                examples.setdefault("guard_stop", attempt)
            elif not row.pulse:
                examples.setdefault("sham", attempt)
            elif row.eligible_departure and row.recovered:
                examples.setdefault("returned_after_departure", attempt)
    if len(records) != len(results) or len(records) != len(cases) * len(registry):
        raise ValueError("A registered method or one of its scenario results is missing")
    common = summarize(records)
    baseline = {r["independent_id"]: r for r in records if r["method"]["feedback"] == "IP_unified"}
    paired_count = 0
    for r in records:
        ref = baseline[r["independent_id"]]
        if r is ref:
            continue
        pair = compare(ref, r)
        assert (
            pair["matched_protocol"]
            and pair["matched_effective_target_schedule"] is True
            and pair["matched_measured_motion"] is None
            and not pair["eligible_for_matched_feedback_contrast"]
        )
        paired_count += 1
    for x in common:
        own = summaries[x["method"]["name"]]
        assert x["unique_units"] == own["distinct_scenario_keys"] and x["attempts"] == len(cases)
        assert x["effective_recoveries"] == own["actual_departure_returns"]
        assert np.isclose(x["force_mae_trial_mean_N"], own["mean_observed_true_force_MAE_N"])
    heldout = results[results.contact_set.eq("novel") & results.force_set.eq("novel")]
    return {
        "source": "A2 post-contact action-dependent simulated trajectories, read-only audit; zero new simulations, updates or hardware trials",
        "input_sha256": {
            name: sha(input_dir / name)
            for name in (
                "closed_loop_trials.csv",
                "evaluation_trials.csv",
                "evaluation_registry.json",
                "protocol.json",
                "tuned_gains.json",
            )
        },
        "force_definition": {
            "effective": "direct setpoint in newtons; no language, predicted semantic head or binding to evaluate",
            "force": "the model's true bilateral normal-force mean at the end of the eight native substeps; primary A2 error",
            "measured": "noisy sensor bilateral mean at the final native substep; measured-mean MAE is separate",
            "raw_peak_mean": "maximum true bilateral mean within a control period",
            "raw_peak_finger": "maximum true load over fingers and substeps; original finger identity not archived",
            "left_peak_N": None,
            "right_peak_N": None,
            "individual_400Hz_samples": None,
            "threshold": "separate unarchived noisy per-finger values above 12 N trigger the archived stop flag",
        },
        "denominators": {
            "model_instances": len(registry),
            "controller_scenario_results": len(records),
            "paired_scenarios": len(cases),
            "contact_profiles": sorted(cases.profile.unique().tolist()),
            "setpoints_N": sorted(cases.target_N.unique().tolist()),
            "pulse_signs": sorted(cases.pulse.unique().tolist()),
            "scenario_noise_seeds": sorted(cases.seed.unique().tolist()),
            "simultaneously_held_contact_and_force_scenarios": int(heldout.trial_index.nunique()),
            "fit_seed_rule": "a new fitted checkpoint repeats the same 216 scenario keys; 3 fitted weights do not create 648 independent scenarios",
            "independence": "six model parameter profiles crossed with four setpoints, three pulse signs and three shared seeds; seeds supply common noise across methods and conditions; zero independent physical regrasp units",
        },
        "comparability": {
            "matched_pairs_vs_unified_IP": paired_count,
            "matched_protocol": paired_count,
            "measured_six_axis_trajectory_available_pairs": 0,
            "formal_matched_arm_comparisons_eligible": 0,
            "arm_and_handover": "no arm model or approach/handoff; all policies start in force mode at 0.22 N with 420 ms stationary prehistory",
            "intervention": "same seed-indexed noise and signed 4 degree surface displacement at 2.0–2.8 s; identical displacement does not imply identical delivered force across policies or materials",
            "control_rate_Hz": protocol["control_hz"],
            "modeled_native_rate_Hz": protocol["native_hz"],
            "regrasp_verified": False,
            "eligible_for_closed_loop_model_only_contrast": True,
        },
        "failure_policy": {
            "stops_retained": int(results.early_stop.sum()),
            "observed_MAE": "mean over executed simulated decisions only",
            "planned_MAE": "A2 charges 12 N absolute error for each missing decision through 250; separate from observed MAE",
            "planned_band_fraction": "decision count within +/-0.35 N divided by 250; missing ticks count outside",
            "recovery": "all nonzero pulses vs previously settled, observed band departures; 10 consecutive end-of-tick samples count, return time uses entry relative to pulse end; confirmation is 9 sample periods later",
            "unknown_outcomes": [
                "held through transport",
                "drop",
                "release",
                "placement",
                "correct object",
                "operator takeover",
                "arm trajectory",
                "brain/local inference latency in these traces",
            ],
        },
        "controller_inputs": {
            "IP_tuning_selection": gains,
            "history_variants": HISTORY,
            "fit_regimes": {
                "real_frozen": "frozen demonstration-trained controllers tested in this hypothetical plant",
                "mixed_AB": "synthetic demonstrations using two supervision gains",
                "family_selected": "synthetic demonstrations with development-frozen soft/firm family-selected gains",
            },
        },
        "per_model_instance": summaries,
        "common_independent_trial_summary": common,
        "example_scored_attempts": examples,
        "recomputed_max_abs_differences_vs_stored_metrics": validation_max,
        "scope_exclusions": "per-profile strong-oracle and shifted-seed addendum, training and gain-tuning sets are separate inputs; no physical or full-task success inferred",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = build(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(report["denominators"], report["failure_policy"]["stops_retained"])
