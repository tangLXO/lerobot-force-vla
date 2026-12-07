"""Supplement the original closed loop with a gain table for each specific calibration profile."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from stage8_feedback import DEFAULT_OUT, IncrementalIP, rollout, selected_gains, write_json
from stage8_feedback_protocol import PROFILES, SETTINGS, Trial, scenarios, trial_metrics


def profile_reference(out):
    extra = out / "profile_reference"
    extra.mkdir(exist_ok=True)
    known = [p for p in PROFILES if p.split != "test"]
    grid = pd.read_csv(out / "tuning_trials.csv")
    assert set(grid.profile) == {p.name for p in known} and len(grid) == 64 * 60
    protocol = {
        "status": "Additional comparator requested after original results. No learned model or prior reference retuned.",
        "selection": "Select one of the original 64 pairs per exact calibration profile on its original tuning-only rows, using the original lexicographic criterion.",
        "known": "Exact lookup by calibrated profile identity. No new tuning data.",
        "novel": "Nearest of six known profiles by Euclidean distance on [log nominal stiffness, log servo time, delay_samples]; normalize each by its range among the six known profiles. Tie by profile name. No held-out force response used. This comparator is given privileged nominal physical descriptors.",
        "original_paired": 216,
        "new_known_profile_check": {
            "target_N": 4,
            "profiles": [p.name for p in known],
            "seeds": [1709, 1801, 1907],
            "directions": [-1, 1],
            "pulse_amplitude_on_off": [[3.0, 1.6, 2.4], [5.0, 2.2, 3.1]],
            "cases_per_policy": 72,
            "policies": ["IP_unified", "IP_family", "IP_profile"],
        },
    }
    protocol_path = extra / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_bytes()) != protocol:
        raise ValueError("Supplemental reference protocol already frozen")
    if not protocol_path.exists():
        write_json(protocol_path, protocol)
    selected = {}
    all_scores = []
    for name, g in grid.groupby("profile"):
        choices = []
        for (kp, ki), block in g.groupby(["kp", "ki"]):
            score = (
                block.early_stop.mean(),
                1 - block.settled_before_pulse.mean(),
                1 - block.loc[block.pulse.ne(0), "recovered"].astype(float).mean(),
                block.mae_planned_N.mean()
                + 0.002 * block.cumulative_abs_delta_deg.mean()
                + 0.035 * block.overshoot_N.mean(),
            )
            choices.append((score, kp, ki))
            all_scores.append(
                {
                    "profile": name,
                    "kp": kp,
                    "ki": ki,
                    "n": len(block),
                    "early_stop": score[0],
                    "failed_settle": score[1],
                    "failed_recovery": score[2],
                    "cost": score[3],
                }
            )
        cost, kp, ki = min(choices)
        selected[name] = {"kp": kp, "ki": ki, "objective": list(cost), "tuning_cases": int(len(g) // 64)}
    pd.DataFrame(all_scores).to_csv(extra / "per_profile_gain_grid.csv", index=False)

    def descriptor(p):
        return np.asarray([np.log(p.stiffness_n_deg), np.log(p.servo_s), p.delay_samples])

    scale = np.ptp(np.stack([descriptor(p) for p in known]), axis=0)
    lookup = {}
    for p in PROFILES:
        distance, nearest = min(
            (float(np.linalg.norm((descriptor(p) - descriptor(c)) / scale)), c.name) for c in known
        )
        lookup[p.name] = {
            "calibrated_profile": nearest,
            "distance": distance,
            "kp": selected[nearest]["kp"],
            "ki": selected[nearest]["ki"],
        }
    write_json(
        extra / "selected.json",
        {
            "fit_on": "original train/dev tuning traces only",
            "selected": selected,
            "lookup": lookup,
            "descriptor_scale_from_known": scale.tolist(),
        },
    )

    def gain(trials):
        return [[lookup[t.profile.name]["kp"], lookup[t.profile.name]["ki"]] for t in trials]

    paired = scenarios("evaluation")
    trace, _ = rollout(paired, IncrementalIP(gain(paired)))
    np.savez_compressed(extra / "IP_profile_original_grid.npz", **trace)
    pd.DataFrame(
        [
            {"trial_index": i, "variant": "IP_profile", **trial_metrics(t, trace, i)}
            for i, t in enumerate(paired)
        ]
    ).to_csv(extra / "original_grid_trials.csv", index=False)
    rows = []
    for amplitude, start, end in protocol["new_known_profile_check"]["pulse_amplitude_on_off"]:
        cfg = replace(SETTINGS, surface_displacement_deg=amplitude, pulse_start_s=start, pulse_end_s=end)
        cases = [Trial(p, 4.0, sign, seed) for p in known for sign in (-1, 1) for seed in (1709, 1801, 1907)]
        for name, gains in (
            ("IP_unified", selected_gains(out, cases, False)),
            ("IP_family", selected_gains(out, cases, True)),
            ("IP_profile", gain(cases)),
        ):
            trace, _ = rollout(cases, IncrementalIP(gains), settings=cfg)
            np.savez_compressed(extra / f"{name}_shift{int(amplitude)}.npz", **trace)
            rows.extend(
                {
                    "variant": name,
                    "trial_index": i,
                    "amplitude_deg": amplitude,
                    "onset_s": start,
                    "end_s": end,
                    **trial_metrics(t, trace, i, config=cfg),
                }
                for i, t in enumerate(cases)
            )
    known_df = pd.DataFrame(rows)
    known_df.to_csv(extra / "new_known_profile_trials.csv", index=False)
    print(
        known_df.groupby("variant")[
            ["mae_planned_N", "early_stop", "band_fraction_planned", "recovery_after_end_s"]
        ].mean()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    profile_reference(parser.parse_args().out)
