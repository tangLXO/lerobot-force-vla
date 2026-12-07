"""Can the six original demonstrations identify I-P's two measured feedback terms?

Offline diagnostic. Fits submitted speed labels and reads no I-P gains. Predictions
use only the target, the force at the current and preceding successful decisions,
and the current control interval. Does not create a policy or modify any dataset.
"""
import csv
import json
from pathlib import Path

import numpy as np

from evaluate import BASE, FOLDERS, OUT, TRACE_ROOT, verified_rows
from lerobot.force_rl.data import _submitted_speed
from lerobot.force_student.prepare import _episode_inputs


def feedback_features(row, previous):
    assert row["decision_anchor_ns"] > previous["decision_anchor_ns"]
    assert row["force_arrival_timestamp_ns"] <= row["decision_anchor_ns"]
    assert previous["force_arrival_timestamp_ns"] <= previous["decision_anchor_ns"]
    force = row["force_mean_N"]
    return (row["force_target_effective_N"] - force,
            (force - previous["force_mean_N"]) / row["dt_control_s"])


def training_rows():
    selected = {}
    with (BASE / "predictions.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "train" and r["supervised"] == "1":
                selected[r["episode_uid"], int(r["tick_id"])] = float(r["submitted_speed_deg_s"])
    observations, speeds = [], []
    episodes = json.loads((BASE / "data_report.json").read_bytes())["episodes"]
    for ep in episodes:
        _, rows, _ = _episode_inputs(Path(ep["root"]), ep["episode_uid"])
        lookup = {row["tick_id"]: row for row in rows}
        for row in rows:
            key = ep["episode_uid"], row["tick_id"]
            if key not in selected:
                continue
            previous = lookup[row["prev_successful_tick_id"]]
            assert np.isclose(selected[key], _submitted_speed(row))
            observations.append(feedback_features(row, previous))
            speeds.append(selected[key])
    assert len(observations) == len(selected) == 9584
    return np.asarray(observations), np.asarray(speeds)


def compare(rows, coefficients):
    x, y, times = [], [], []
    lookup = {r["tick_id"]: r for r in rows}
    inferred = {}
    for before, first in zip(rows, rows[1:]):
        target = first.get("force_target_effective_N")
        prior = before.get("force_target_effective_N")
        if target is None or prior is None or target == prior:
            continue
        x.clear(); y.clear(); times.clear()
        for tick_id in range(first["tick_id"], rows[-1]["tick_id"] + 1):
            row = lookup[tick_id]
            if row["force_target_effective_N"] != target or row["phase"] != "FORCE_TRACK":
                break
            submitted = _submitted_speed(row)
            assert submitted is not None and row["gripper_action_source"] == "teacher"
            x.append(feedback_features(row, lookup[row["prev_successful_tick_id"]]))
            y.append(submitted)
            times.append((row["decision_anchor_ns"] - first["decision_anchor_ns"]) / 1e9)
        predictions = np.asarray(x) @ coefficients
        errors = predictions - y
        time = np.asarray(times)
        inferred[f"{prior:g}->{target:g}"] = {
            "switch_ip_speed_deg_s": y[0], "switch_pred_deg_s": float(predictions[0]),
            "mae_first_second_deg_s": float(np.abs(errors[time < 1]).mean()),
            "mae_last_second_deg_s": float(np.abs(errors[time > time[-1] - 1]).mean()),
        }
    return inferred


def main():
    matrix, labels = training_rows()
    gains, _, rank, _ = np.linalg.lstsq(matrix, labels, rcond=None)
    assert rank == 2
    report = {"scope": "Diagnostics using a known two-term I-P structure. Coefficients fitted only on the original training labels, no deadband or bounds in the offline fit.",
              "train_labels": len(labels), "features": ["force_error_N", "force_change_per_control_interval_N_s"],
              "gains": gains.tolist(), "train_mae_deg_s": float(np.abs(matrix @ gains - labels).mean()), "runs": {}}
    for folder in FOLDERS:
        stream = TRACE_ROOT / folder / "run/stream"
        manifest = json.loads((stream / "manifest.json").read_bytes())
        rows = verified_rows(stream, manifest, "control.jsonl")
        report["runs"][manifest["run_uid"]] = compare(rows, gains)
    (OUT / "teacher_identifiability.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
