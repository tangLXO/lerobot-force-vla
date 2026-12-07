"""Analyze the 2026-11-04 hardware Shadow and student attempts without modifying the logs."""

import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "force_teacher_tuning"
FAULT = "86b81591570a483d87d10b05b133166d"
LIVE = "3aedcf71bcce4532ba68901555226b14"
BAND = 0.2
TRIM_S = 2.0


def stream(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def first_dwell(t, in_band, after_s=0.0):
    in_band = in_band & (t >= after_s)
    starts = np.flatnonzero(in_band & ~np.r_[False, in_band[:-1]])
    ends = np.flatnonzero(in_band & ~np.r_[in_band[1:], False])
    return next((float(t[i]) for i, j in zip(starts, ends, strict=True) if t[j] - t[i] >= 1.0), None)


def metrics(t, force, target):
    error = force - target
    ok = np.abs(error) <= BAND
    i, j = np.argmin(force), np.argmax(force)
    tail = error[t >= TRIM_S]
    return {
        "force_mean_N": float(force.mean()),
        "mae_N": float(np.abs(error).mean()),
        "fraction_within_band": float(ok.mean()),
        "min_N": float(force[i]),
        "min_at_s": float(t[i]),
        "max_N": float(force[j]),
        "max_at_s": float(t[j]),
        "first_1s_in_band_start_s": first_dwell(t, ok),
        "first_1s_in_band_after_min_start_s": first_dwell(t, ok, t[i]),
        "after_2s": {
            "samples": len(tail),
            "force_mean_N": float(tail.mean() + target),
            "bias_N": float(tail.mean()),
            "mae_N": float(np.abs(tail).mean()),
            "std_N": float(tail.std()),
            "force_p05_p95_N": [float(x + target) for x in np.percentile(tail, [5, 95])],
            "fraction_within_band": float(np.mean(np.abs(tail) <= BAND)),
        } if len(tail) else None,
    }


def main():
    live_dir, fault_dir = [RUNS / uid / "run" for uid in (LIVE, FAULT)]
    result = json.loads((live_dir / "result.json").read_text(encoding="utf-8"))
    earlier = json.loads((fault_dir / "result.json").read_text(encoding="utf-8"))
    manifest = json.loads((live_dir / "stream/manifest.json").read_text(encoding="utf-8"))
    earlier_manifest = json.loads((fault_dir / "stream/manifest.json").read_text(encoding="utf-8"))
    checkpoint = manifest["metadata"]["student_checkpoint"]["sha256"]
    assert checkpoint == earlier_manifest["metadata"]["student_checkpoint"]["sha256"]
    rows = {row["tick_id"]: row for row in stream(live_dir / "stream/control.jsonl")}
    trials = result["deployment"]["force_tracking"]
    series = []
    for trial in trials:
        group = [rows[tick] for tick in range(trial["first_tick"], trial["last_tick"] + 1)]
        assert all(row["gripper_action_source"] == trial["source"] for row in group)
        t = np.array([row["decision_anchor_ns"] - group[0]["decision_anchor_ns"] for row in group]) / 1e9
        force = np.array([row["force_mean_N"] for row in group])
        series.append((t, force))
        trial["analysis"] = metrics(t, force, trial["target_N"])
    all_students = [row for row in rows.values() if row.get("gripper_action_source") == "student"]
    assert all(row["send_status"] == "submitted" for row in all_students)
    assert all(list(row["action_sources"].values()).count("teleop") == 6 for row in all_students)
    first = all_students[0]
    decision_ns = first["decision_anchor_ns"]
    earlier_force = max(
        (row for row in stream(fault_dir / "stream/raw_force.jsonl") if row["is_valid"]),
        key=lambda row: row["values"]["left.normal_force"],
    )
    report = {
        "runs": {"student": LIVE, "failed_shadow": FAULT},
        "checkpoint_sha256": checkpoint,
        "band_N": BAND,
        "steady_trim_s": TRIM_S,
        "student_submitted_count": len(all_students),
        "student_elapsed_s": (all_students[-1]["decision_anchor_ns"] - decision_ns) / 1e9,
        "first_student": {
            "tick": first["tick_id"],
            "force_N": first["force_mean_N"],
            "history_count": first["student_prediction"]["history_count"],
            "history_reset": first["student_prediction"]["history_reset"],
            "suggested_rate_deg_s": first["student_prediction"]["rate_deg_s"],
            "submitted_closing_increment_deg": (first["q_sent_deg"] - first["q_prev_sent_deg"]) * first["close_sign"],
        },
        "force_tracking": trials,
        "timing_ms": result["deployment"]["timing_ms"],
        "events": result["deployment"]["events"],
        "previous_shadow": {
            "errors": earlier["errors"],
            "events": earlier["deployment"]["events"],
            "left_peak_raw_N": earlier_force["values"]["left.normal_force"],
            "right_at_left_peak_raw_N": earlier_force["values"]["right.normal_force"],
            "peak_sequence": earlier_force["sequence"],
        },
    }
    (HERE / "live_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    figure = Figure(figsize=(12, 7.2), layout="constrained")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(2, 3)
    main_ax = figure.add_subplot(grid[0, :])
    takeover_ax = figure.add_subplot(grid[1, 0])
    recovery_ax = figure.add_subplot(grid[1, 1])
    low_ax = figure.add_subplot(grid[1, 2])
    start = trials[0]["start_ns"]
    for idx, (trial, (t, force)) in enumerate(zip(trials, series, strict=True)):
        elapsed = t + (trial["start_ns"] - start) / 1e9
        target = trial["target_N"]
        main_ax.plot(elapsed, force, color="tab:orange" if idx == 0 else "tab:blue", linewidth=1.0,
                     label={0: "Teacher (Shadow)", 1: "Student"}.get(idx))
        main_ax.hlines(target, elapsed[0], elapsed[-1], colors="0.3", linestyles="--",
                       label="Commanded target" if idx == 0 else None)
        if idx == 1:
            main_ax.axvline(elapsed[0], color="0.5", linestyle=":")
        if idx in (1, 2, 4):
            ax = {1: takeover_ax, 2: recovery_ax, 4: low_ax}[idx]
            mask = {1: t <= 2.2, 2: (t >= 71.5) & (t <= 76.5), 4: t <= t[-1]}[idx]
            ax.plot(t[mask], force[mask], color="tab:blue", linewidth=1.1)
            ax.axhline(target, color="0.3", linestyle="--")
            ax.axhspan(target - BAND, target + BAND, color="tab:green", alpha=0.15)
    main_ax.set(title="Hardware force tracking", xlabel="Time since first hold (s)", ylabel="Mean force (N)")
    main_ax.legend(loc="upper center", ncol=3)
    takeover_ax.set(title="Teacher to student at 5 N", xlabel="Time since takeover (s)", ylabel="Mean force (N)")
    recovery_ax.set(title="Recovery during the 3 N hold", xlabel="Time since target change (s)", ylabel="Mean force (N)")
    low_ax.set(title="Step from 6 N to 2 N", xlabel="Time since target change (s)", ylabel="Mean force (N)")
    for ax in (main_ax, takeover_ax, recovery_ax, low_ax):
        ax.grid(alpha=0.2)
    figure.savefig(HERE / "live_force_tracking.png", dpi=155)


if __name__ == "__main__":
    main()
