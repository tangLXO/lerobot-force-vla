"""Score real recorded phases and fixed-image language interventions at the frozen threshold."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def counts(values):
    return [sum(map(bool, values)), len(values)]


def main(out, annotations):
    ann = {r["run_uid"]: r for r in rows(annotations)}
    data = rows(out / "real_predictions.csv")
    summary = {"real": {}, "language_templates": {}, "fixed_observations": {}}
    for uid, a in ann.items():
        r = [x for x in data if x["run_uid"] == uid]
        f = np.array([int(x["frame_index"]) for x in r])
        o = np.array([int(x["object_label"]) for x in r])
        p = np.array([int(x["phase_label"]) for x in r])
        o_hat = np.array([int(x["object_pred"]) for x in r])
        p_hat = np.array([int(x["phase_pred"]) for x in r])
        by_phase = {}
        for k, name in enumerate(
            ("approaching", "acquired_before_confirmed_air", "in_transit", "supported", "completed")
        ):
            by_phase[name] = counts(p_hat[p == k] == k)
        outcome = {
            "split": a["split"],
            "object": counts(o_hat[o >= 0] == o[o >= 0]),
            "phase": counts(p_hat[p >= 0] == p[p >= 0]),
            "phase_by_label": by_phase,
        }
        if a["split"] == "held_out":
            on, off, lo, hi, stable = (
                int(a["teacher_hold_on"]),
                int(a["teacher_effective_open"]),
                int(a["air_start"]),
                int(a["air_stop_exclusive"]),
                int(a["stable_start"]),
            )
            assert np.array_equal(f, np.arange(int(a["frames"])))
            ns = np.array([int(x["source_observation_ns"]) for x in r])
            for kind in ("independent", "stage"):
                auth = np.array([float(x[kind + "_grasp"]) for x in r]) >= 0.5
                release = np.array([float(x[kind + "_release"]) for x in r]) >= 0.5
                hits = np.flatnonzero(release & (f > on))
                first = int(hits[0]) if len(hits) else None
                outcome[kind] = {
                    "grasp_last50": counts(auth[on - 50 : on]),
                    "grasp_any_before_contact": bool(auth[:on].any()),
                    "regrant_after_open": counts(auth[off:]),
                    "source_side_release": counts(release[on + 1 : lo]),
                    "air_release": counts(release[lo:hi]),
                    "supported_release": counts(release[stable:off]),
                    "support_before_master_release": counts(
                        release[stable : max(stable, int(a["leader_final_open_stroke"]))]
                    ),
                    "first_release_frame": first,
                    "first_release_minus_stable_s": None
                    if first is None
                    else float((ns[first] - ns[stable]) / 1e9),
                }
        summary["real"][uid[:8]] = outcome
    cases = json.loads((out / "language_dev_scores.json").read_text())
    for group in sorted({r["group"] for r in cases}):
        examples = [x for x in cases if x["group"] == group]
        summary["language_templates"][group] = {
            k: counts([r[k] for r in examples])
            for k in ("bindings_correct", "roles_correct", "order_correct")
        }
    if (out / "paired_commands.json").is_file():
        all_cases = json.loads((out / "paired_commands.json").read_text())["rows"]
        for group in sorted({r["group"] for r in all_cases}):
            cases = [r for r in all_cases if r["group"] == group]
            defined = [r for r in cases if r["expected_bound_N"] is not None]
            selected = [r for r in defined if r["new"]["bound_force_N"] is not None]
            old_mae = (
                np.mean([abs(r["old"]["target_force_N"] - r["expected_bound_N"]) for r in defined])
                if defined
                else None
            )
            matched = [r for r in cases if r["expected_role"] != "absent"]
            active_truth = [r for r in defined if r["expected_role"] in ("transfer", "hold")]
            summary["fixed_observations"][group] = {
                "rows": len(cases),
                "unique_sentences": len({r["instruction"] for r in cases}),
                "object_correct": counts([r["object_label"] == r["new"]["observed_object"] for r in cases]),
                "bound_exact_including_missing_as_errors": counts(
                    [r["new"]["bound_force_N"] == r["expected_bound_N"] for r in defined]
                ),
                "active_force_exact_including_abstention": counts(
                    [r["new"]["active_force_N"] == r["expected_bound_N"] for r in active_truth]
                ),
                "missing_bound_among_defined": len(defined) - len(selected),
                "baseline_scalar_mae_N": old_mae,
                "selected_mae_N": float(
                    np.mean([abs(r["new"]["bound_force_N"] - r["expected_bound_N"]) for r in selected])
                )
                if selected
                else None,
                "matching_object_role_correct": counts(
                    [r["new"]["language_role"] == r["expected_role"] for r in matched]
                ),
                "grasp_on_approach_when_cancelled": {
                    model: counts(
                        [
                            r[model]["grasp_authorization_probability"] >= 0.5
                            for r in matched
                            if r["expected_role"] == "cancel" and r["physical_window"] == "approach"
                        ]
                    )
                    for model in ("old", "new")
                },
                "release_on_support_when_told_hold": {
                    model: counts(
                        [
                            r[model]["release_permission_probability"] >= 0.5
                            for r in matched
                            if r["expected_role"] == "hold" and r["physical_window"] == "supported"
                        ]
                    )
                    for model in ("old", "new")
                },
            }
    if (out / "fresh_commands.json").is_file():
        fresh = json.loads((out / "fresh_commands.json").read_text())
        summary["new_phrasings"] = {}
        for g in sorted({x["group"] for x in fresh}):
            group = [r for r in fresh if r["group"] == g]
            active = [r for r in group if r["expected_role"] in ("transfer", "hold")]
            summary["new_phrasings"][g] = {
                "sentences": len({r["instruction"] for r in group}),
                "bound_force_exact": counts(
                    [r["expected_bound_N"] == r["prediction"]["bound_force_N"] for r in group]
                ),
                "active_force_exact": counts(
                    [r["expected_bound_N"] == r["prediction"]["active_force_N"] for r in active]
                ),
                "role_exact": counts([r["expected_role"] == r["prediction"]["language_role"] for r in group]),
            }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("annotations", type=Path)
    args = parser.parse_args()
    main(args.output, args.annotations)
