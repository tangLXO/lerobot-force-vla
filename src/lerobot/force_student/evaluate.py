"""Export full Teacher-sequence predictions and offline force-control metrics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from lerobot.utils.import_utils import require_package

from .cache import read_prepared, reserve_output, write_json
from .data import FEATURES, RECOVERY_EVENTS, windows
from .inference import load_checkpoint
from .model import resolve_device

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _fraction(mask):
    return float(mask.mean()) if len(mask) else None


def _score(label, prediction, force_error, epsilon):
    if not len(label):
        return {"samples": 0, "coverage": "uncovered"}
    difference = prediction - label
    nonzero = np.abs(label) > epsilon
    low, high = force_error > 0, force_error < 0
    return {
        "samples": len(label),
        "coverage": "covered",
        "mae_deg_s": float(np.abs(difference).mean()),
        "rmse_deg_s": float(np.sqrt(np.mean(difference**2))),
        "zero_baseline_mae_deg_s": float(np.abs(label).mean()),
        "zero_baseline_rmse_deg_s": float(np.sqrt(np.mean(label**2))),
        "direction_agreement": _fraction(
            (np.sign(prediction[nonzero]) == np.sign(label[nonzero]))
            & (np.abs(prediction[nonzero]) > epsilon)
        ),
        "under_force_samples": int(low.sum()),
        "over_force_samples": int(high.sum()),
        "prediction_under_force_close_rate": _fraction(prediction[low] > epsilon),
        "teacher_under_force_close_rate": _fraction(label[low] > epsilon),
        "prediction_over_force_open_rate": _fraction(prediction[high] < -epsilon),
        "teacher_over_force_open_rate": _fraction(label[high] < -epsilon),
        "prediction_near_zero_rate": _fraction(np.abs(prediction) <= epsilon),
        "teacher_positive_rate": _fraction(label > epsilon),
        "teacher_negative_rate": _fraction(label < -epsilon),
        "teacher_near_zero_rate": _fraction(np.abs(label) <= epsilon),
    }


def _metrics(label, prediction, force_error, segments, epsilon):
    overall = _score(label, prediction, force_error, epsilon)
    overall["segments"] = {}
    for event in ("stable_hold", *RECOVERY_EVENTS):
        mask = segments == event
        overall["segments"][event] = _score(label[mask], prediction[mask], force_error[mask], epsilon)
    return overall


@torch.inference_mode()
def predict(model, episode, normalization, history, device, batch_size):
    """Predict on every observable force tick, retaining gaps in the timeline."""
    result = np.full(len(episode["tick"]), np.nan)
    indices = np.flatnonzero(episode["observable"])
    for batch in range(0, len(indices), batch_size):
        selected = indices[batch : batch + batch_size]
        inputs = torch.from_numpy(windows(episode, selected, history, normalization, model.features)).to(
            device
        )
        prediction = model(inputs).cpu().numpy().astype(np.float64)
        result[selected] = (
            prediction * normalization["action_scale_deg_s"] + normalization["action_mean_deg_s"]
        )
    if not np.isfinite(result[indices]).all():
        raise ValueError("Model produced a nonfinite action")
    return result


def _export_csv(path, episode, prediction, error):
    columns = {
        "time_s": episode["time_s"],
        "tick_id": episode["tick"],
        "frame_index": episode["frame_index"],
        "phase": episode["phase"],
        "event": episode["event"],
        "segment": episode["segment"],
        "observation_valid": episode["observable"],
        "supervised": episode["supervised"],
        "exclusion": episode["exclusion"],
        "dt_control_s": episode["features"][:, FEATURES.index("dt_control_s")],
        "target_N": episode["force_target"],
        "teacher_measured_N": episode["force_measured"],
        "teacher_action_deg_s": episode["label"],
        "prediction_deg_s": prediction,
        "error_deg_s": error,
    }
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in zip(*columns.values(), strict=True):
            writer.writerow(
                "" if isinstance(value, float) and not np.isfinite(value) else value for value in row
            )


def _export_plot(
    path,
    episode,
    prediction,
    error,
    figure: Figure,
    *,
    recorded_label="Teacher",
    error_label="Student − Teacher",
):
    time = episode["time_s"]
    axes = figure.subplots(3, 1, sharex=True)
    axes[0].step(time, episode["force_target"], where="post", label="Target")
    axes[0].plot(time, episode["force_measured"], label="Recorded mean")
    axes[0].set_ylabel("Force (N)")
    axes[1].plot(time, episode["label"], label=recorded_label)
    axes[1].plot(time, prediction, label="Student")
    axes[1].set_ylabel("Action (deg/s)")
    axes[2].plot(time, error, marker=".", markersize=1.5, label=error_label)
    axes[2].set_ylabel("Error (deg/s)")
    axes[2].set_xlabel("Time since first control tick (s)")
    colors = {
        "low_force_recovery": "tab:blue",
        "high_force_recovery": "tab:red",
        "contact_change_recovery": "tab:green",
    }
    seen = set()
    for i in np.flatnonzero(np.isin(episode["event"], RECOVERY_EVENTS)):
        event = episode["event"][i]
        axes[0].axvline(
            time[i],
            color=colors[event],
            alpha=0.55,
            label=event.replace("_", " ") if event not in seen else None,
        )
        seen.add(event)
    invalid = np.flatnonzero(np.diff(np.r_[False, ~episode["supervised"], False]))
    edges = np.r_[time[0], (time[:-1] + time[1:]) / 2, time[-1]]
    for ax in axes:
        for j, (start, end) in enumerate(invalid.reshape(-1, 2)):
            ax.axvspan(
                edges[start],
                edges[end],
                color="0.75",
                alpha=0.3,
                label="Outside loss mask" if j == 0 and ax is axes[1] else None,
            )
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right")
    figure.savefig(path, dpi=140)


def export_evaluation(model, episodes, normalization, history, device, batch_size, output, split, epsilon):
    """Write aligned full-length plots and split-specific metrics."""
    require_package("matplotlib", extra="matplotlib-dep")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    folder = output / "predictions"
    folder.mkdir()
    per_episode, observations = {}, []
    model.eval()
    for entry, episode in episodes:
        uid = entry["episode_uid"]
        prediction = predict(model, episode, normalization, history, device, batch_size)
        mask = episode["supervised"]
        error = np.where(mask, prediction - episode["label"], np.nan)
        fields = (
            episode["label"][mask],
            prediction[mask],
            episode["features"][mask, 4],
            episode["segment"][mask],
        )
        observations.append(fields)
        per_episode[uid] = _metrics(*fields, epsilon)
        _export_csv(folder / f"{uid}.csv", episode, prediction, error)
        figure = Figure(figsize=(11, 8), layout="constrained")
        FigureCanvasAgg(figure)
        figure.suptitle(f"{model.model_type.upper()} · {split} · {uid}")
        _export_plot(folder / f"{uid}.png", episode, prediction, error, figure)
        figure.clear()
    combined = [np.concatenate(column) for column in zip(*observations, strict=True)]
    report = {
        "split": split,
        "near_zero_epsilon_deg_s": epsilon,
        "episode_count": len(episodes),
        "overall": _metrics(*combined, epsilon),
        "episodes": per_episode,
    }
    write_json(output / "metrics.json", report)
    return report


def main():
    """Reload a trained checkpoint and export a selected prepared split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    manifest, episodes = read_prepared(args.prepared)
    episodes = [(entry, episode) for entry, episode in episodes if entry["split"] == args.split]
    if not episodes:
        raise ValueError(f"No prepared episodes for split {args.split}")
    device = resolve_device(args.device)
    model, checkpoint, _ = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    reserve_output(args.output, args.prepared, manifest)
    report = export_evaluation(
        model,
        episodes,
        checkpoint["normalization"],
        config["history"],
        device,
        config["batch_size"],
        args.output,
        args.split,
        config["near_zero_epsilon_deg_s"],
    )
    print(report["overall"])


if __name__ == "__main__":
    main()
