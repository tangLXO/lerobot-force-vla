"""Measure matched frozen SAC and I-P force steps from the finalized trace."""
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

TARGETS = (1, 3, 5, 7, 10, 1, 10, 7, 5, 3, 1)
METHOD = {
    "force": "Causal mean of both X518 normal-force channels, consecutive valid submitted FORCE_TRACK ticks.",
    "time_zero": "Control anchor at effective target activation.",
    "first_entry": "First measurement within 0.10 N of target.",
    "dwell": "Start of first uninterrupted 0.50 s within 0.10 N of target.",
    "final_entry": "Start of last uninterrupted band interval that lasts through segment end and spans at least 0.50 s.",
    "hold": "Last five seconds per plateau. Drift is last five-second mean minus mean from seconds 5 to 10.",
}


def read_stream(run):
    stream = run / "stream"
    manifest = json.loads((stream / "manifest.json").read_bytes())
    expected = manifest["files"]["control.jsonl"]
    digest = hashlib.sha256()
    n, size = 0, 0
    with (stream / "control.jsonl").open("rb") as source:
        for line in source:
            digest.update(line)
            size += len(line)
            n += 1
            row = json.loads(line)
            assert row["run_uid"] == manifest["run_uid"]
            yield row
    assert (digest.hexdigest(), n, size) == (expected["sha256"], expected["rows"], expected["size_bytes"])


def force_stats(points, target):
    return {"n": len(points), "mean_N": statistics.mean(points),
            "mae_N": statistics.mean(abs(force - target) for force in points),
            "sd_N": statistics.pstdev(points), "range_N": [min(points), max(points)],
            "band_fraction": statistics.mean(abs(force - target) <= .10 for force in points)}


def summarize(rows):
    first, last = rows[0], rows[-1]
    target = first["force_target_effective_N"]
    ns = first["rl"]["target_segment_ns"]
    points = [(r["tick_id"], (r["decision_anchor_ns"] - ns) * 1e-9, r["force_mean_N"]) for r in rows]
    entry = stable = band_since = None
    before = None
    band_runs = 0
    for tick, t, force in points:
        if before is not None and (tick != before[0] + 1 or t - before[1] > .04):
            band_since = None
        if abs(force - target) <= .1:
            if entry is None:
                entry = t
            if band_since is None:
                band_since = t
                band_runs += 1
            if stable is None and t - band_since >= .5:
                stable = band_since
        else:
            band_since = None
        before = tick, t
    end_t = points[-1][1]
    late = force_stats([v for _, t, v in points if t >= end_t - 5.], target)
    early = [v for _, t, v in points if 5. <= t < 10.]
    speeds = [r["u_label_deg_s"] for r in rows if r["u_label_deg_s"] is not None]
    start_f = points[0][2]
    fraction90 = next((t for _, t, v in points if
                       (start_f - target) * (v - target - .1 * (start_f - target)) <= 0.), None)
    return {
        "target_N": target, "index": first["rl"]["evaluation_index"],
        "first_force_N": start_f, "duration_s": end_t, "first_90_percent_s": fraction90,
        "first_entry_s": entry, "first_dwell_s": stable,
        "final_entry_s": band_since if band_since is not None and end_t - band_since >= .5 else None,
        "band_runs": band_runs, "final_band_hold_s": end_t - band_since if band_since is not None else 0.,
        "low_N": min(v for _, _, v in points), "peak_N": max(v for _, _, v in points),
        "tail5": late, "drift_vs_5to10_s_N": late["mean_N"] - statistics.mean(early) if early else None,
        "peak_abs_submitted_speed_deg_s": max(map(abs, speeds), default=None),
        "first_tick": first["tick_id"], "last_tick": last["tick_id"],
        "models": sorted(set(str(r["rl"]["model"]) for r in rows)),
        "actor_update_counts": sorted({r["rl"]["learner"].get("actor_updates") for r in rows
                                       if r["rl"]["learner"].get("actor_updates") is not None}),
        "clip_flags": dict(Counter(f for r in rows for f in r["clip_flags"])),
        "deadline_misses": sum(bool(r["deadline_miss"]) for r in rows),
    }


def main(run):
    metrics = {"train": {}, "evaluate_sac": {}, "evaluate_ip": {}}
    for row in read_stream(run):
        rl = row.get("rl", {})
        stage = rl.get("stage")
        if (stage in metrics and row["send_status"] == "submitted" and row["phase"] == "FORCE_TRACK"
                and row["force_valid"] and row["feedback_valid"]):
            key = (rl["evaluation_index"], rl["target_segment_ns"])
            fields = ("force_target_effective_N", "decision_anchor_ns", "tick_id", "force_mean_N",
                      "u_label_deg_s", "clip_flags", "deadline_miss")
            point = {field: row[field] for field in fields}
            point["rl"] = {
                "evaluation_index": rl["evaluation_index"],
                "target_segment_ns": rl["target_segment_ns"],
                "model": rl["model"],
                "learner": {"actor_updates": rl["learner"].get("actor_updates")},
            }
            metrics[stage].setdefault(key, []).append(point)
    report = {"method": METHOD, "phases": {}}
    for stage, groups in metrics.items():
        previous = None
        segments = []
        for rows in groups.values():
            result = summarize(rows)
            result["previous_target_N"] = previous
            previous = result["target_N"]
            segments.append(result)
        report["phases"][stage] = segments
    runtime = json.loads((run / "result.json").read_bytes())
    manifest = json.loads((run / "stream/manifest.json").read_bytes())
    saved = runtime.get("rl_final", {}).get("rl", {}).get("saved") or {}
    stop = runtime.get("shutdown_evidence") or {}
    report.update(trace_complete=manifest["complete"], errors=runtime["errors"],
                  shutdown={"transport_closed": stop.get("transport_closed"),
                            "disabled_feedback_observed": (stop.get("fault_disposition") or {}).get("disabled_feedback_observed")},
                  checkpoint={key: saved.get(key) for key in ("path", "updates", "actor_updates", "deployment_path")},
                  sidecar=(manifest.get("metadata") or {}).get("rl_sidecar"),
                  runtime_stats=runtime.get("statistics"))
    phases = report["phases"]
    for phase in ("evaluate_sac", "evaluate_ip"):
        values = phases[phase]
        report[phase + "_complete"] = tuple(v["target_N"] for v in values) == TARGETS and all(
            v["duration_s"] >= 29.8 for v in values)
    models = {model for seg in phases["evaluate_sac"] for model in seg["models"]}
    if len(models) == 1:
        frozen = models.pop()
        report["frozen_model"] = frozen
        if frozen.startswith("sac:"):
            file = run / "rl" / f"actor_{int(frozen[4:]):08d}.pt"
            if file.exists():
                report["frozen_checkpoint"] = str(file.resolve())
                report["frozen_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    (run / "full_step_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "completion": [report[k] for k in ("evaluate_sac_complete", "evaluate_ip_complete")],
        "frozen": report.get("frozen_model"),
        "train_targets": [v["target_N"] for v in phases["train"]],
        "checkpoint": report["checkpoint"],
        "shutdown": report["shutdown"], "errors": report["errors"],
        "report": str((run / "full_step_comparison.json").resolve()),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
