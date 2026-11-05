"""Compare Teacher and student force tracking using the same recorded measurements."""

import json
import math
from pathlib import Path

import numpy as np


def timing_summary(values):
    """Summarize measured times in milliseconds."""
    if not values:
        return {}
    quantiles = np.percentile(values, [50, 95, 99, 100])
    return dict(zip(("p50", "p95", "p99", "max"), map(float, quantiles), strict=True))


def summarize_deployment(path):
    """Summarize complete log rows, keeping failures and contact events individually."""
    timings, trials, events = {}, [], []
    trial = None
    previous_mode = None
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            mode = row.get("student_mode", "teacher")
            source = row.get("gripper_action_source")
            tick = row["tick_id"]
            suggestion = row.get("student_prediction") or {}
            mode_timings = timings.setdefault(mode, {"model_ms": [], "inference_ms": [], "control_ms": []})
            for key in ("model_ms", "inference_ms"):
                if key in suggestion:
                    mode_timings[key].append(suggestion[key])
            if not row.get("communication_only") and row.get("loop_elapsed_s") is not None:
                mode_timings["control_ms"].append(row["loop_elapsed_s"] * 1000)
            for event in (
                row.get("failure_reason"),
                row.get("student_error"),
                row.get("contact_event") or suggestion.get("contact_event"),
                "teacher_takeover" if previous_mode == "student" and mode != "student" else None,
            ):
                if event:
                    events.append({"tick_id": tick, "mode": mode, "source": source, "event": event})
            previous_mode = mode
            target, force = row.get("force_target_effective_N"), row.get("force_mean_N")
            if (
                row.get("phase") != "FORCE_TRACK"
                or source not in ("teacher", "student")
                or row.get("send_status") != "submitted"
                or target is None
                or force is None
            ):
                trial = None
                continue
            anchor = row["decision_anchor_ns"]
            if trial is None or (mode, source, target) != (trial["mode"], trial["source"], trial["target_N"]):
                trial = {
                    "mode": mode,
                    "source": source,
                    "target_N": target,
                    "first_tick": tick,
                    "start_ns": anchor,
                    "errors_N": [],
                }
                trials.append(trial)
            trial["last_tick"] = tick
            trial["duration_s"] = (anchor - trial["start_ns"]) / 1e9
            trial["errors_N"].append(force - target)
    for trial in trials:
        errors = np.asarray(trial.pop("errors_N"))
        trial.update(
            samples=len(errors),
            force_mae_N=float(np.abs(errors).mean()),
            force_rmse_N=math.sqrt(float(np.mean(errors**2))),
            force_max_error_N=float(np.abs(errors).max()),
        )
    return {
        "timing_ms": {
            mode: {key: timing_summary(values) for key, values in group.items()}
            for mode, group in timings.items()
        },
        "force_tracking": trials,
        "events": events,
    }
