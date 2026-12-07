"""Replay the deployed inference against recorded decision inputs without touching hardware."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .cache import reserve_output, write_json
from .data import encode_episode, holding_decision
from .deployment_report import timing_summary
from .evaluate import _export_plot, _metrics
from .inference import StudentInference
from .prepare import _episode_inputs


def replay_episode(student, rows, frames, output, uid, *, reproduce=False):
    """Retain every row, including ineligible decisions and missing supervision."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    episode, exclusions = encode_episode(rows, frames)
    prediction = np.full(len(rows), np.nan)
    reproduction = np.full(len(rows), np.nan)
    student.reset("episode_start")
    model_times, inference_times, control_times = [], [], []
    reproduction_errors = []
    columns = (
        "time_s",
        "tick_id",
        "phase",
        "event",
        "gripper_action_source",
        "close_sign",
        "dt_control_s",
        "target_N",
        "measured_N",
        "q_prev_sent_deg",
        "q_candidate_deg",
        "q_after_safety_deg",
        "q_sent_deg",
        "recorded_action_deg_s",
        "prediction_deg_s",
        "logged_prediction_deg_s",
        "reproduction_error_deg_s",
        "predicted_candidate_deg",
        "features",
        "history_count",
        "history_reset",
        "contact_event",
        "model_ms",
        "inference_ms",
        "recorded_control_ms",
        "failure_reason",
        "supervised",
    )
    with (output / f"{uid}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        for i, row in enumerate(rows):
            values = {key: row.get(key) for key in columns}
            values.update(
                time_s=episode["time_s"][i],
                target_N=row.get("force_target_effective_N"),
                measured_N=row.get("force_mean_N"),
                recorded_action_deg_s=row.get("u_label_deg_s"),
                supervised=bool(episode["supervised"][i]),
            )
            control = row.get("loop_elapsed_s")
            if control is not None:
                values["recorded_control_ms"] = control * 1000
                control_times.append(control * 1000)
            logged = row.get("student_prediction") if reproduce else None
            if logged is not None or (not reproduce and episode["observable"][i]):
                if logged and logged["history_reset"]:
                    student.reset(logged["history_reset"])
                suggestion = student.step(row)
                prediction[i] = suggestion["rate_deg_s"]
                model_times.append(suggestion["model_ms"])
                inference_times.append(suggestion["inference_ms"])
                values.update(
                    {
                        key: suggestion[key]
                        for key in (
                            "history_count",
                            "history_reset",
                            "contact_event",
                            "model_ms",
                            "inference_ms",
                        )
                    },
                    features=json.dumps(suggestion["features"]),
                    prediction_deg_s=suggestion["rate_deg_s"],
                    predicted_candidate_deg=suggestion["candidate_deg"],
                )
                if logged:
                    difference = suggestion["rate_deg_s"] - logged["rate_deg_s"]
                    reproduction[i] = difference
                    reproduction_errors.append(abs(difference))
                    values.update(
                        logged_prediction_deg_s=logged["rate_deg_s"], reproduction_error_deg_s=difference
                    )
            else:
                student.reset("outside_force_track" if not holding_decision(row) else "invalid_input")
            writer.writerow(values)
    mask = episode["supervised"]
    error = np.where(mask, prediction - episode["label"], np.nan)
    figure = Figure(figsize=(11, 8), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(f"{student.identity['model'].upper()} · replay · {uid}")
    _export_plot(
        output / f"{uid}.png",
        episode,
        prediction,
        reproduction if reproduce else error,
        figure,
        recorded_label="Recorded action",
        error_label="Replay − logged suggestion" if reproduce else "Student − recorded action",
    )
    figure.clear()
    return {
        "metrics": _metrics(
            episode["label"][mask],
            prediction[mask],
            episode["features"][mask, 4],
            episode["segment"][mask],
            student.identity["config"].get("near_zero_epsilon_deg_s", 0.01),
        ),
        "exclusions": exclusions,
        "model_ms": timing_summary(model_times),
        "inference_ms": timing_summary(inference_times),
        "recorded_control_ms": timing_summary(control_times),
        "reproduced_predictions": len(reproduction_errors),
        "max_reproduction_error_deg_s": max(reproduction_errors, default=None),
    }


def main():
    """Replay the selected split using its original verified Teacher evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prepared", type=Path)
    source.add_argument("--control", type=Path, help="Completed deployment control.jsonl")
    parser.add_argument("--split", choices=("auto", "train", "val"), default="auto")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    student = StudentInference(args.checkpoint)
    if args.control is not None:
        rows = [json.loads(line) for line in args.control.read_text(encoding="utf-8").splitlines()]
        manifest = json.loads(args.control.with_name("manifest.json").read_text(encoding="utf-8"))
        logged = manifest.get("metadata", {}).get("student_checkpoint", {})
        reproduce = logged.get("sha256") == student.identity["sha256"]
        reserve_output(args.output, args.control.parent, {"episodes": [], "excluded_episodes": []})
        predictions = args.output / "predictions"
        predictions.mkdir()
        result = replay_episode(student, rows, {}, predictions, "control", reproduce=reproduce)
        write_json(
            args.output / "metrics.json",
            {
                "checkpoint": student.identity,
                "split": "trace",
                "source": str(args.control.resolve()),
                "episodes": {"control": result},
            },
        )
        return
    manifest = json.loads((args.prepared / "manifest.json").read_text(encoding="utf-8"))
    split = args.split
    if split == "auto":
        split = "val" if any(entry["split"] == "val" for entry in manifest["episodes"]) else "train"
    entries = [entry for entry in manifest["episodes"] if entry["split"] == split]
    if not entries:
        raise ValueError(f"No episodes for split {split}")
    reserve_output(args.output, args.prepared, manifest)
    predictions = args.output / "predictions"
    predictions.mkdir()
    episodes = {}
    for entry in entries:
        uid = entry["episode_uid"]
        metadata, rows, frames = _episode_inputs(Path(entry["root"]), uid)
        if metadata["files"] != entry["input_evidence"]:
            raise ValueError(f"Original evidence differs from the prepared episode: {uid}")
        episodes[uid] = replay_episode(student, rows, frames, predictions, uid)
        print(f"Replayed {uid}", flush=True)
    write_json(
        args.output / "metrics.json", {"checkpoint": student.identity, "split": split, "episodes": episodes}
    )


if __name__ == "__main__":
    main()
