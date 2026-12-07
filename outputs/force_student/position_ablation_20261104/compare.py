"""Offline comparison on the same recorded observation windows and wire references."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from lerobot.force_student.inference import StudentInference

OUTPUT = Path(__file__).resolve().parent
PROJECT = OUTPUT.parents[2]
SESSIONS = {
    "bottle_shadow": ("5dbb6930e7cb4e4cb134bff3d163c3d8", 7281),
    "bottle_retest": ("42a361940a604828b28c1d1292e41622", 27157),
    "empty": ("336a76a2163a4c14bd5900b4f0b4dc85", 1437),
}
ORIGINAL = PROJECT / "outputs/force_student/deployment_training_20261104_105010/gru/last.pt"
RELATIVE = OUTPUT / "gru_relative/last.pt"


def compare(path, last_tick, original, relative):
    """Match logged history boundaries, including short-history takeover ticks."""
    replayed = []
    max_error = 0.0
    original.reset("session")
    relative.reset("session")
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["tick_id"] > last_tick:
                break
            logged = row.get("student_prediction")
            if logged is None:
                original.reset("outside_recorded_predictions")
                relative.reset("outside_recorded_predictions")
                continue
            if logged["history_reset"]:
                original.reset(logged["history_reset"])
                relative.reset(logged["history_reset"])
            first, second = original.step(row), relative.step(row)
            if (
                first["history_count"] != logged["history_count"]
                or first["history_count"] != second["history_count"]
            ):
                raise ValueError(f"History differs at tick {row['tick_id']}")
            max_error = max(max_error, abs(first["rate_deg_s"] - logged["rate_deg_s"]))
            if max_error > 0.001:
                raise ValueError(f"Baseline does not reproduce tick {row['tick_id']}: {max_error} deg/s")
            replayed.append(
                {
                    "tick": row["tick_id"],
                    "anchor_ns": row["decision_anchor_ns"],
                    "dt_s": row["dt_control_s"],
                    "mode": row["student_mode"],
                    "history": logged["history_count"],
                    "force_N": row["force_mean_N"],
                    "target_N": row["force_target_effective_N"],
                    "measured_deg": row["q_measured_deg"],
                    "prev_sent_deg": row["q_prev_sent_deg"],
                    "actual_sent_deg": row["q_sent_deg"],
                    "original_rate_deg_s": first["rate_deg_s"],
                    "relative_rate_deg_s": second["rate_deg_s"],
                    "relative_candidate_deg": second["candidate_deg"],
                }
            )
    return replayed, max_error


def stats(rows):
    """Report both pointwise rates and net candidate increments on the recorded path."""
    summary = {"frames": len(rows)}
    if not rows:
        return summary
    summary["force_median_N"] = float(np.median([row["force_N"] for row in rows]))
    dt = np.asarray([row["dt_s"] for row in rows])
    for kind in ("original", "relative"):
        rate = np.asarray([row[f"{kind}_rate_deg_s"] for row in rows])
        summary[kind] = {
            "first_deg_s": float(rate[0]),
            "median_deg_s": float(np.median(rate)),
            "p05_deg_s": float(np.percentile(rate, 5)),
            "p95_deg_s": float(np.percentile(rate, 95)),
            "close_fraction": float(np.mean(rate > 0.01)),
            "first_increment_deg": float(rate[0] * dt[0]),
            "sum_increment_on_recorded_path_deg": float(rate @ dt),
        }
    return summary


def plot(path, windows, candidate_label):
    """Plot the recorded force and two action suggestions with a common time origin per case."""
    figure = Figure(figsize=(12, 7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, len(windows), squeeze=False)
    for col, (name, rows) in enumerate(windows.items()):
        t = [(row["anchor_ns"] - rows[0]["anchor_ns"]) / 1e9 for row in rows]
        force, action = axes[:, col]
        force.set_title(name)
        force.plot(t, [row["force_N"] for row in rows], label="Recorded")
        force.plot(t, [row["target_N"] for row in rows], "--", label="Target")
        force.set_ylabel("Force (N)")
        for kind, label in (("original", "Original"), ("relative", candidate_label)):
            action.plot(t, [row[f"{kind}_rate_deg_s"] for row in rows], label=label)
        action.axhline(0, color="gray", linewidth=0.8)
        action.set_ylabel("Closing velocity (deg/s)")
        action.set_xlabel("Time (s)")
        for ax in (force, action):
            ax.grid(alpha=0.2)
            ax.legend()
    figure.savefig(path, dpi=130)


def main():
    """Write matched per-tick CSVs and a compact comparison report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=RELATIVE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--candidate-label", default="Relative-only")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    original, relative = StudentInference(ORIGINAL), StudentInference(args.candidate)
    rows_by_run, max_error = {}, {}
    for name, (session, last_tick) in SESSIONS.items():
        path = PROJECT / "outputs/force_teacher_tuning" / session / "run/stream/control.jsonl"
        rows, max_error[name] = compare(path, last_tick, original, relative)
        rows_by_run[name] = rows
        with (args.output / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows), "matched", flush=True)

    def select(name, first, last):
        return [row for row in rows_by_run[name] if first <= row["tick"] <= last]

    windows = {
        "bottle_5N_shadow": select("bottle_shadow", 4120, 4376),
        "bottle_takeover_first_20": select("bottle_shadow", 4377, 4396),
        "bottle_takeover_repeat_first_20": select("bottle_retest", 19132, 19151),
        "bottle_low_force_last_250": select("bottle_retest", 26906, 27155),
        "empty_first_20": select("empty", 599, 618),
        "empty_second_first_20": select("empty", 1092, 1111),
        "empty_low_force_full_history": [
            row for row in select("empty", 618, 789) if row["history"] == 20 and row["force_N"] < 0.1
        ],
    }
    summary = {
        "original": original.identity,
        "relative": relative.identity,
        "baseline_max_replay_error_deg_s": max_error,
        "sections": {name: stats(rows) for name, rows in windows.items()},
    }
    (args.output / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(
        args.output / "comparison.png",
        {
            "Bottle at 5 N (Shadow)": windows["bottle_5N_shadow"],
            "Bottle takeover": windows["bottle_takeover_first_20"],
            "Empty-grasp contact": windows["empty_first_20"],
        },
        args.candidate_label,
    )


if __name__ == "__main__":
    main()
