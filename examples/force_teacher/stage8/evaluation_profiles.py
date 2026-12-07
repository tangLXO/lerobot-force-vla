"""Score the frozen A2 post-hoc per-contact I-P comparison from CSV and NPZ files."""

from __future__ import annotations

import argparse
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

from examples.force_student.stage8_feedback_analysis import check_trace

from .evaluation import compare, summarize
from .evaluation_simulation import (
    INPUT,
    OUTPUT as PRIMARY,
    condition_summary,
    projected_trial,
    sha,
    validate_case_keys,
)

OUTPUT = PRIMARY.with_name("profile_reference.json")
CASE = ["profile", "target_N", "pulse", "trial_seed"]
TIMING = ["amplitude_deg", "onset_s", "end_s"]
PROFILE_INPUT = "current measured force and previous feedback step; gain selected using privileged nominal contact information"


def check_cases(group, expected):
    """Enforce CSV-to-packet column order and identities, including targets, before rescoring."""
    keys = ["trial_index", *CASE]
    if group.duplicated(CASE).any() or not group[keys].reset_index(drop=True).equals(
        expected[keys].reset_index(drop=True)
    ):
        raise ValueError("Scenario identity, target, order or unique trial index differs from the registry")


def score_packet(path, group, plant, onset, end):
    with np.load(path, allow_pickle=False) as trace:
        differences, _ = check_trace(trace, group, plant, onset, end)
        active = trace["active"]
        if active.shape != (plant["ticks"], len(group)):
            raise ValueError("Trace dimensions disagree with the frozen horizon or scenario count")
        measured_error = abs(trace["measured"] - group.target_N.to_numpy())
        noisy_mae = np.where(active, measured_error, 0).sum(axis=0) / active.sum(axis=0)
        if not np.isfinite(noisy_mae).all() or not np.array_equal(group.early_stop, group.limit_exceeded):
            raise ValueError("Invalid noisy-force trace or inconsistent safety stop flag")
    return group.assign(noisy_sensor_mae_N=noisy_mae), differences


def project(row, protocol, *, shifted=False):
    plant = protocol["plant"]
    history = PROFILE_INPUT if row.variant == "IP_profile" else None
    if shifted:
        plant = {**plant, "pulse_start_s": row.onset_s, "pulse_end_s": row.end_s}
    attempt = projected_trial(
        row,
        protocol={**protocol, "plant": plant},
        dwell_ticks=plant["sustain_ticks"],
        tactile_history=history,
    )
    if shifted:
        suffix = f":{row.amplitude_deg:g}deg:{row.onset_s:g}-{row.end_s:g}s"
        for key in ("independent_id", "comparison_block", "trial_id"):
            attempt[key] += suffix
        attempt["session_id"] = "A2-shifted-known-simulation-protocol"
        attempt["match"]["perturbation_protocol"] = (
            f"{row.pulse:+d} x {row.amplitude_deg:g} degree surface pulse at "
            f"{row.onset_s:g}-{row.end_s:g} s; RNG {row.trial_seed}"
        )
    return attempt


def paired_summary(rows, protocol, *, shifted=False):
    records = [project(r, protocol, shifted=shifted) for r in rows.itertuples()]
    groups = summarize(records)
    indexed = {}
    metrics = {}
    for variant, frame in rows.groupby("variant"):
        indexed[variant] = {r["comparison_block"]: r for r in records if r["method"]["feedback"] == variant}
        metrics[variant] = condition_summary(frame)
        if "noisy_sensor_mae_N" in frame and frame.noisy_sensor_mae_N.notna().all():
            metrics[variant]["mean_observed_noisy_sensor_mean_MAE_N"] = float(frame.noisy_sensor_mae_N.mean())
    for group in groups:
        m = metrics[group["method"]["feedback"]]
        if (group["attempts"], group["unique_units"], group["effective_recoveries"]) != (
            m["controller_scenario_results"],
            m["distinct_scenario_keys"],
            m["actual_departure_returns"],
        ) or not np.isclose(group["force_mae_trial_mean_N"], m["mean_observed_true_force_MAE_N"]):
            raise ValueError("Common trial summary disagrees with the A2 force or recovery denominator")
    pairs = {}
    for a, b in combinations(indexed, 2):
        if indexed[a].keys() != indexed[b].keys():
            raise ValueError("Paired methods have different scenario identities")
        for key, first in indexed[a].items():
            result = compare(first, indexed[b][key])
            if not (
                result["matched_protocol"]
                and result["matched_effective_target_schedule"] is True
                and result["matched_measured_motion"] is None
                and not result["eligible_for_matched_feedback_contrast"]
            ):
                raise ValueError("Protocol, before/after target schedule, or simulated motion scope mismatch")
        pairs[f"{a} vs {b}"] = len(indexed[a])
    return {
        "per_reference": metrics,
        "common_trial_summary": groups,
        "pairs_matching_protocol_and_effective_target_schedule": pairs,
        "pairs_with_measured_six_axis_motion": 0,
    }


def selection_provenance(tuning, grid, selected, profiles, test_cases):
    known = sorted(selected["selected"])
    cases = tuning[CASE].drop_duplicates()
    gains = tuning[["kp", "ki"]].drop_duplicates()
    if len(gains) != 64 or len(cases) != 60 or len(tuning) != len(gains) * len(cases):
        raise ValueError("Frozen gain grid does not have 64 gain pairs per 60 calibration cases")
    if tuning.duplicated(["kp", "ki", *CASE]).any() or set(cases.profile) != set(known):
        raise ValueError("Gain grid contains unexpected or duplicate calibration assignments")
    if not cases.merge(test_cases[CASE].drop_duplicates(), on=CASE).empty:
        raise ValueError("Calibration scenarios overlap the reported test sample")
    criteria = ["early_stop", "failed_settle", "failed_recovery", "cost"]
    descriptors = {
        p["name"]: np.array([np.log(p["stiffness_n_deg"]), np.log(p["servo_s"]), p["delay_samples"]])
        for p in profiles
    }
    if set(known) != {p["name"] for p in profiles if p["split"] in ("train", "dev")}:
        raise ValueError("Gain selection uses a held-out profile")
    scale = np.ptp([descriptors[p] for p in known], axis=0)
    np.testing.assert_allclose(scale, selected["descriptor_scale_from_known"])
    if set(selected["lookup"]) != set(descriptors) or set(grid.profile) != set(known):
        raise ValueError("Descriptor lookup or gain registry omits a contact condition")
    for name, group in grid.groupby("profile"):
        chosen = selected["selected"][name]
        n = int(cases.profile.eq(name).sum())
        if (
            set(map(tuple, group[["kp", "ki"]].to_numpy())) != set(map(tuple, gains.to_numpy()))
            or len(group) != 64
        ):
            raise ValueError("Incomplete per-profile gain grid")
        if chosen["tuning_cases"] != n or not group.n.eq(n).all():
            raise ValueError("Incorrect calibration-case denominator")
        first = group.sort_values([*criteria, "kp", "ki"]).iloc[0]
        np.testing.assert_allclose(first[criteria].to_numpy(float), chosen["objective"])
        np.testing.assert_allclose([first.kp, first.ki], [chosen["kp"], chosen["ki"]])
    for name, location in selected["lookup"].items():
        distance, nearest = min(
            (np.linalg.norm((descriptors[name] - descriptors[p]) / scale), p) for p in known
        )
        if location["calibrated_profile"] != nearest:
            raise ValueError("Incorrect nearest calibration profile")
        chosen = selected["selected"][nearest]
        np.testing.assert_allclose(
            [distance, chosen["kp"], chosen["ki"]], [location["distance"], location["kp"], location["ki"]]
        )
    return {
        "calibration_profiles": known,
        "calibration_case_keys_excluded": len(cases),
        "gain_pairs_per_case": len(gains),
        "calibration_rows_excluded": len(tuning),
        "calibration_noise_seeds": sorted(cases.trial_seed.unique().tolist()),
        "test_case_keys_overlapping_calibration": 0,
        "frozen_selection": selected,
        "scope": "Exact calibrated identity on six modeled contacts. Four new modeled contacts receive privileged nominal stiffness, servo time and delay; nearest of the six by normalized descriptors. No physical object runs.",
    }


def build(input_dir=INPUT, primary_receipt=PRIMARY):
    base = Path(input_dir)
    supplement = base / "profile_reference"
    primary = json.loads(primary_receipt.read_bytes())
    names = list(primary["input_sha256"]) + ["tuning_trials.csv"]
    names += [
        f"profile_reference/{p}"
        for p in (
            "protocol.json",
            "selected.json",
            "per_profile_gain_grid.csv",
            "original_grid_trials.csv",
            "new_known_profile_trials.csv",
            "known_profile_scores.csv",
            "IP_profile_original_grid.npz",
        )
    ]
    extra = json.loads((supplement / "protocol.json").read_bytes())
    specification = extra["new_known_profile_check"]
    policies = specification["policies"]
    if set(policies) != {"IP_unified", "IP_family", "IP_profile"} or len(policies) != 3:
        raise ValueError("Unexpected shifted reference registry")
    names += [
        f"profile_reference/{variant}_shift{int(amp)}.npz"
        for variant in policies
        for amp, _, _ in specification["pulse_amplitude_on_off"]
    ]

    def snapshot():
        return {
            **{name: sha(base / name) for name in names},
            "B5/algorithm_simulation.json": sha(primary_receipt),
        }

    before = snapshot()
    for name, expected_hash in primary["input_sha256"].items():
        if before[name] != expected_hash:
            raise ValueError(f"Frozen primary input changed: {name}")
    protocol = json.loads((base / "protocol.json").read_bytes())
    plant = protocol["plant"]
    if (plant["ticks"], protocol["control_hz"], protocol["native_hz"]) != (250, 50, 400):
        raise ValueError("Unexpected A2 time base")
    registry = pd.read_csv(base / "evaluation_trials.csv")
    validate_case_keys(registry)
    registry = registry.rename(columns={"seed": "trial_seed"})
    results = pd.read_csv(base / "closed_loop_trials.csv")
    den = primary["denominators"]
    if (len(results), len(registry), den["model_instances"], extra["original_paired"]) != (
        7344,
        216,
        34,
        216,
    ):
        raise ValueError("Unexpected original primary table size")
    old = results.loc[results.variant.isin(("IP_family", "IP_unified")) & results.regime.eq("reference")]
    original = pd.read_csv(supplement / "original_grid_trials.csv")
    if set(original.variant) != {"IP_profile"} or set(old.variant) != {"IP_family", "IP_unified"}:
        raise ValueError("Original comparator identity differs from its registry")
    check_cases(original, registry)
    for _, group in old.groupby("variant"):
        check_cases(group, registry)
        if (
            not group[["family", "contact_set", "force_set"]]
            .reset_index(drop=True)
            .equals(original[["family", "contact_set", "force_set"]])
        ):
            raise ValueError("Original holdout classifications differ across methods")
    trace_diffs = {}
    original, trace_diffs["IP_profile_original_grid"] = score_packet(
        supplement / "IP_profile_original_grid.npz",
        original,
        plant,
        plant["pulse_start_s"],
        plant["pulse_end_s"],
    )
    shifted = pd.read_csv(supplement / "new_known_profile_trials.csv")
    if set(shifted.variant) != set(policies):
        raise ValueError("Shifted CSV controller registry mismatch")
    conditions = [tuple(v) for v in specification["pulse_amplitude_on_off"]]
    if set(map(tuple, shifted[TIMING].to_numpy())) != set(conditions):
        raise ValueError("Shifted timing/amplitude differs from the protocol")
    scenario = (
        pd.DataFrame(
            product(
                specification["profiles"],
                [float(specification["target_N"])],
                specification["directions"],
                specification["seeds"],
            ),
            columns=CASE,
        )
        .rename_axis("trial_index")
        .reset_index()
    )
    if (
        len(scenario) * len(conditions) != specification["cases_per_policy"]
        or specification["cases_per_policy"] != 72
    ):
        raise ValueError("Shifted registry size differs from the frozen denominator")
    packets = []
    for bank, (amp, onset, end) in enumerate(conditions):
        for variant in policies:
            group = shifted.loc[shifted.variant.eq(variant) & shifted.amplitude_deg.eq(amp)]
            check_cases(group, scenario)
            name = f"{variant}_shift{int(amp)}"
            group, trace_diffs[name] = score_packet(supplement / f"{name}.npz", group, plant, onset, end)
            packets.append(group.assign(trial_index=group.trial_index + bank * len(scenario)))
    known = pd.concat(packets, ignore_index=True).assign(regime="reference", fit_seed=-1)
    scores = (
        pd.read_csv(supplement / "known_profile_scores.csv").set_index(["variant", "profile"]).sort_index()
    )
    means = known.groupby(["variant", "profile"])[scores.columns].mean().sort_index()
    if not means.index.equals(scores.index):
        raise ValueError("Unexpected profile-score rows")
    np.testing.assert_allclose(means.to_numpy(), scores.to_numpy(), atol=1e-10)
    original_all = pd.concat([old, original.assign(regime="reference", fit_seed=-1)], ignore_index=True)
    joint_holdout = original_all.loc[
        original_all.contact_set.eq("novel") & original_all.force_set.eq("novel")
    ]
    provenance = selection_provenance(
        pd.read_csv(base / "tuning_trials.csv"),
        pd.read_csv(supplement / "per_profile_gain_grid.csv"),
        json.loads((supplement / "selected.json").read_bytes()),
        protocol["contact_profiles"],
        pd.concat([original, known], ignore_index=True),
    )
    report = {
        "scope": "Retrospective scoring of frozen hypothetical post-contact trajectories. Supplemental reference selected after the primary experiment. Zero new rollouts, training updates or hardware trials in B5.",
        "denominators": {
            "main_model_instances_unchanged": den["model_instances"],
            "main_results_unchanged": len(results),
            "original_scenarios_reused": len(registry),
            "additional_original_IP_profile_results": len(original),
            "original_joint_contact_and_force_holdout_scenarios": int(joint_holdout.trial_index.nunique()),
            "additional_shifted_scenarios": int(known.trial_index.nunique()),
            "additional_shifted_reference_results": len(known),
            "additional_total_controller_results": len(known) + len(original),
            "independent_physical_regrasps": 0,
        },
        "force_definition": primary["force_definition"],
        "failure_policy": {k: v for k, v in primary["failure_policy"].items() if k != "stops_retained"},
        "selection_and_exposure": provenance,
        "shifted_protocol": specification,
        "original_216": paired_summary(original_all, protocol),
        "original_joint_holdout_72": paired_summary(joint_holdout, protocol),
        "known_shifted_72": paired_summary(known, protocol, shifted=True),
        "trace_max_abs_differences_vs_csv": trace_diffs,
        "input_sha256": before,
    }
    if before != snapshot():
        raise ValueError("Source or primary receipt changed during read-only scoring")
    report["input_and_primary_bytes_unchanged"] = True
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--primary-receipt", type=Path, default=PRIMARY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if (
        args.output.resolve().is_relative_to(args.input.resolve())
        or args.output.resolve() == args.primary_receipt.resolve()
    ):
        parser.error("Write the supplement outside the source tree and separately from the primary receipt")
    receipt = build(args.input, args.primary_receipt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(receipt["denominators"])
