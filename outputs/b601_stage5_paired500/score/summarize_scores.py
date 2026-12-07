"""Summarize matched checkpoints without pooling the two development recordings."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from score_study import FROZEN_SHA, PAIR, write_csv

METRICS = (
    "six_mae_deg",
    "fk_mean_mm",
    "fk_mean_orientation_deg",
    "proximal_amplitude_ratio",
    "proximal_shape_error_vs_static",
    "within_direction_accuracy",
)
BOTTLE = "7816e7b8"
PLUSH = "9d6d8602"


def main(directory):
    """Preserve physical units, per-run averaging, pair identities and unobserved motion support."""
    receipt = json.loads((directory / "score_receipt.json").read_text(encoding="utf-8"))
    assert receipt["protocol_sha256"] == FROZEN_SHA and receipt["prior_held_metric_rows_verified"] == 8
    with (directory / "arm_metrics.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in rows:
        partition = (
            "train_equal_run"
            if row["split"] == "train"
            else {BOTTLE: "dev_bottle", PLUSH: "dev_plush"}[row["uid"][:8]]
        )
        groups[row["condition"], int(row["updates"]), int(row["denoise"]), partition, row["subset"]].append(
            row
        )
    summaries = {}
    for key, items in groups.items():
        cond, up, denoise, part, subset = key
        assert len(items) == len({r["uid"] for r in items})
        record = {
            "condition": cond,
            "updates": up,
            "denoise": denoise,
            "partition": part,
            "subset": subset,
            "runs": len(items),
            "slots": sum(int(r["slots"]) for r in items),
            "origins": sum(int(r["origins"]) for r in items),
        }
        for metric in METRICS:
            values = [float(r[metric]) for r in items if r[metric] != ""]
            record[metric] = float(np.mean(values)) if values else None
        summaries[key] = record
    write_csv(directory / "checkpoint_summary.csv", list(summaries.values()))
    differences = []

    def record_delta(relation, lhs, rhs):
        if lhs not in summaries or rhs not in summaries:
            return
        p, q = summaries[lhs], summaries[rhs]
        assert p["slots"] == q["slots"] and p["runs"] == q["runs"]
        row = {
            "comparison": relation,
            "left_condition": lhs[0],
            "left_updates": lhs[1],
            "left_denoise": lhs[2],
            "right_condition": rhs[0],
            "right_updates": rhs[1],
            "right_denoise": rhs[2],
            "partition": lhs[3],
            "subset": lhs[4],
            "runs": p["runs"],
            "slots": p["slots"],
        }
        for m in METRICS:
            row["delta_" + m] = p[m] - q[m] if p[m] is not None and q[m] is not None else None
        differences.append(row)

    for key in summaries:
        cond, up, denoise, part, subset = key
        if cond not in ("A6", "A7"):
            continue
        if cond == "A7":
            record_delta("A7_minus_A6", key, ("A6", up, denoise, part, subset))
        if up == 500:
            record_delta("500_minus_300", key, (cond, 300, denoise, part, subset))
        if denoise == 10:
            record_delta("10_minus_2_steps", key, (cond, up, 2, part, subset))
        record_delta("native_minus_old_history", key, ("old_force_vla", 0, denoise, part, subset))
        record_delta("native_minus_source_hold", key, ("source_hold", 0, 0, part, subset))
        record_delta("native_minus_static_first_target", key, ("teacher_first_static", 0, 0, part, subset))
    write_csv(directory / "paired_changes.csv", differences)
    print(
        f"Summarized {len(summaries)} condition/partition/phase rows and {len(differences)} matched contrasts."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=PAIR / "score/results")
    main(parser.parse_args().results)
