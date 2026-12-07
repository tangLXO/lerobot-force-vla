"""Summarize the actual X518 feedback, preserving contiguous same-target plateaus."""

import hashlib
import json
import statistics
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "hardware_full_steps_20261109_114700"))
from compare_trace import force_stats, read_stream, summarize


def merge_plateaus(indexed, plan):
    points = []
    index = 0
    for target, duration in plan["plateaus"]:
        chunks = round(duration / plan["hold_s"])
        block = [row for i in range(index, index + chunks) for row in indexed.get(i, [])]
        if not block:
            break
        assert all(row["force_target_effective_N"] == target for row in block)
        anchor = block[0]["rl"]["target_segment_ns"]
        merged = [{**r, "rl": {**r["rl"], "target_segment_ns": anchor}} for r in block]
        result = summarize(merged)
        force = [row["force_mean_N"] for row in merged]
        times = [(r["decision_anchor_ns"] - anchor) * 1e-9 for r in merged]
        result["whole"] = force_stats(force, target)
        result["expected_duration_s"] = duration
        result["window_start_ns"] = anchor
        result["window_last_ns"] = merged[-1]["decision_anchor_ns"]
        if target == 5:
            result["drift_slope_N_per_min_after_10s"] = 60 * statistics.linear_regression(
                [t for t in times if t >= 10.0],
                [f for t, f in zip(times, force, strict=True) if t >= 10.0],
            ).slope if times[-1] >= 10.1 else None
            result["last30"] = force_stats([f for t, f in zip(times, force, strict=True)
                                            if t >= times[-1] - 30], target)
        if target == 1:
            result["low_first5_N"] = min((f for t, f in zip(times, force, strict=True) if t < 5), default=None)
            result["low_after5_N"] = min((f for t, f in zip(times, force, strict=True) if t >= 5), default=None)
            late = [f for t, f in zip(times, force, strict=True) if t >= 5]
            result["after5"] = force_stats(late, target) if late else None
        points.append(result)
        index += chunks
    return points


def measure(arm):
    output = OUT / arm
    plan = json.loads((output / "validation_plan.json").read_bytes())
    [run] = output.glob("*/run")
    manifest = json.loads((run / "stream/manifest.json").read_bytes())
    result = json.loads((run / "result.json").read_bytes())
    stages = {arm: {}}
    if plan["ip_baseline"]:
        stages["I-P"] = {}
    for row in read_stream(run):
        rl = row.get("rl", {})
        name = {"evaluate_ip": "I-P", "evaluate_sac": arm}.get(rl.get("stage"))
        if name is None or row["send_status"] != "submitted" or row["phase"] != "FORCE_TRACK":
            continue
        if not (row["force_valid"] and row["feedback_valid"]):
            continue
        assert rl["model"] == (None if name == "I-P" else plan["model"])
        assert not rl["learner"].get("actor_updates") and not rl["actor_updates_enabled"]
        stages[name].setdefault(rl["evaluation_index"], []).append(row)
    metrics = {name: merge_plateaus(indices, plan) for name, indices in stages.items()}
    raw = manifest["files"]["raw_force.jsonl"]
    with (run / "stream/raw_force.jsonl").open("rb") as file:
        raw_verified = hashlib.file_digest(file, "sha256").hexdigest() == raw["sha256"]
    assert raw_verified
    shutdown = result["shutdown_evidence"]
    exit_ok = shutdown["transport_closed"] and shutdown["fault_disposition"]["disabled_feedback_observed"]
    complete = all(len(segments) == len(plan["plateaus"])
                   and all(p["duration_s"] >= p["expected_duration_s"] - .2 for p in segments)
                   for segments in metrics.values())
    return {"complete": complete, "plan": plan, "stream_complete": manifest["complete"],
            "shutdown": shutdown, "exit_ok": exit_ok, "errors": result["errors"],
            "raw_rows": raw["rows"], "raw_sha256_verified": raw_verified, "stages": metrics}


if __name__ == "__main__":
    arms = sys.argv[1:] or ("B", "A", "C")
    reports = {arm: measure(arm) for arm in arms}
    destination = OUT / "hardware_metrics.json"
    destination.write_text(json.dumps(reports, indent=2, allow_nan=False), encoding="utf-8")
    print(destination)
