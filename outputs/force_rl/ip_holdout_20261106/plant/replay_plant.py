"""Replay two independent I-P command streams through the unmodified identified bottle model."""

import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[3]
MODEL_FILE = REPO / "outputs/force_rl/closure_resolution_20261105/plant_identification.json"
MODEL = json.loads(MODEL_FILE.read_bytes())
IDS = ("8ce87919219949629fecb832db45b555", "19f3b239389d43bfa671bce6e2aaca83")
DECAY_PER_SECOND = np.log1p(-MODEL["alpha_20ms"]) / 0.02


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def force(q):
    return np.maximum(
        0.0, np.polynomial.polynomial.polyval(q - MODEL["reference_q_deg"], MODEL["force_polynomial"])
    )


def simulate(times_ns, first_ns, first_q, first_ref, switch_ns, references):
    # Compute exact continuous-time response under logged held commands for arbitrary observation times.
    ns = np.r_[first_ns, switch_ns]
    commands = np.r_[first_ref, references]
    assert np.all(np.diff(ns) > 0) and min(times_ns) >= first_ns
    q0 = np.empty(len(ns))
    q0[0] = first_q
    for k, dt_ns in enumerate(np.diff(ns)):
        q0[k + 1] = commands[k] + (q0[k] - commands[k]) * np.exp(DECAY_PER_SECOND * (dt_ns * 1e-9))
    ix = np.searchsorted(ns, times_ns, side="right") - 1
    return commands[ix] + (q0[ix] - commands[ix]) * np.exp(DECAY_PER_SECOND * ((times_ns - ns[ix]) * 1e-9))


def summarize(actual, dynamic, static, q, simulated_q, angle_offset_deg=0.0):
    def values(f):
        return {
            "mean_N": float(f.mean()),
            "min_N": float(f.min()),
            "max_N": float(f.max()),
            "mae_vs_raw_N": float(np.abs(f - actual).mean()),
        }

    lo, hi = MODEL["q_range_train"]
    curve_q = simulated_q + angle_offset_deg
    return {
        "n_raw": len(actual),
        "real": values(actual),
        "command_replay": values(dynamic),
        "physical_angle_in_static_curve": values(static),
        "q_measured_mean_deg": float(q.mean()),
        "q_simulated_mean_deg": float(simulated_q.mean()),
        "dynamic_q_mae_deg": float(np.abs(q - simulated_q).mean()),
        "measured_q_fraction_outside_training": float(np.mean((q < lo) | (q > hi))),
        "command_replay_curve_q_range_deg": [float(curve_q.min()), float(curve_q.max())],
        "command_replay_curve_q_fraction_outside_training": float(np.mean((curve_q < lo) | (curve_q > hi))),
    }


def longest_low(t, f):
    low = f < 0.1
    starts = np.flatnonzero(low & ~np.r_[False, low[:-1]])
    ends = np.flatnonzero(low & ~np.r_[low[1:], False])
    return max((float(t[j] - t[i]) for i, j in zip(starts, ends, strict=True)), default=0.0)


def run(uid, angle_offset_deg=0.0):
    stream = REPO / "outputs/force_teacher_tuning" / uid / "run/stream"
    control_file, raw_file = stream / "control.jsonl", stream / "raw_force.jsonl"
    all_rows = [json.loads(line) for line in control_file.open(encoding="utf-8")]
    sent = [r for r in all_rows if r.get("send_status") == "submitted"]
    assert all(r["gripper_action_source"] == "teacher" and r["close_sign"] == 1 for r in sent)
    qtime = np.array([r["feedback_received_ns"] for r in sent])
    assert np.all(np.diff(qtime) > 0)
    q = np.array([r["q_measured_deg"] for r in sent])
    command = np.array([r["q_sent_deg"] for r in sent])
    previous = np.array([r["q_prev_sent_deg"] for r in sent])
    dt = np.array([r["dt_control_s"] for r in sent])
    speed = np.array([r["u_label_deg_s"] for r in sent], dtype=float)
    anchor = np.array([r["decision_anchor_ns"] for r in sent])
    end = np.array([r["send_end_ns"] for r in sent])
    start = np.array([r["send_start_ns"] for r in sent])
    assert all(np.all(np.diff(t) > 0) for t in (end, start, anchor))
    assert all(r["q_sent_deg"] == r["submitted_action"]["gripper.pos"] for r in sent)
    raw = [json.loads(line) for line in raw_file.open(encoding="utf-8")]
    raw = [r for r in raw if r["is_valid"] and qtime[0] <= r["timestamp_ns"] <= qtime[-1]]
    t = np.array([r["timestamp_ns"] for r in raw])
    assert np.all(np.diff(t) > 0)
    actual = np.array(
        [(r["values"]["left.normal_force"] + r["values"]["right.normal_force"]) / 2 for r in raw]
    )
    simulated_q = simulate(t, qtime[0], q[0], previous[0], end, command)
    simulated_start = simulate(t, qtime[0], q[0], previous[0], start, command)
    measured_q = np.interp(t - qtime[0], qtime - qtime[0], q)
    dynamic, static = force(simulated_q + angle_offset_deg), force(measured_q + angle_offset_deg)
    # Match the simulator's discrete control-tick contact-loss diagnostic in addition to native minima.
    tick_force = force(simulate(anchor, qtime[0], q[0], previous[0], end, command) + angle_offset_deg)
    targets = np.array([r["force_target_effective_N"] for r in sent])
    breaks = np.flatnonzero(targets[1:] != targets[:-1]) + 1
    segments = {}
    for i, j in zip(breaks, [*breaks[1:], len(sent)], strict=True):
        relative_s = (t - anchor[i]) * 1e-9
        duration = (anchor[j] if j < len(sent) else qtime[-1]) - anchor[i]
        duration_s = duration * 1e-9
        whole = (relative_s >= 0) & (relative_s < duration_s)
        fields = dict(
            previous_1s=(relative_s >= -1) & (relative_s < 0),
            first_1s=(relative_s >= 0) & (relative_s < 1),
            last_1s=whole & (relative_s >= duration_s - 1),
            segment=whole,
        )
        parts = {
            name: summarize(actual[m], dynamic[m], static[m], measured_q[m], simulated_q[m], angle_offset_deg)
            for name, m in fields.items()
        }
        parts["duration_s"] = duration_s
        parts["min_at_s"] = {
            name: float(relative_s[whole][np.argmin(y[whole])])
            for name, y in [("real", actual), ("command_replay", dynamic), ("static_measured_q", static)]
        }
        parts["continuous_below_0p1_N_s"] = {
            name: longest_low(relative_s[whole], y[whole])
            for name, y in [("real", actual), ("command_replay", dynamic), ("static_measured_q", static)]
        }
        parts["send_start_vs_end_force_max_diff_N"] = float(
            np.abs(dynamic[whole] - force(simulated_start[whole] + angle_offset_deg)).max()
        )
        tick_low = tick_force[i:j] < 0.1
        first_fault = np.flatnonzero(
            np.convolve(tick_low.astype(int), np.ones(8, dtype=int), mode="valid") == 8
        )
        parts["first_8_consecutive_control_ticks_below_0p1_N_s"] = (
            float((anchor[i + first_fault[0] + 7] - anchor[i]) * 1e-9) if len(first_fault) else None
        )
        segments[f"{targets[i - 1]:g}to{targets[i]:g}"] = parts
    return {
        "control_sha256": sha(control_file),
        "raw_sha256": sha(raw_file),
        "n_submitted": len(sent),
        "n_raw_valid_in_span": len(t),
        "initial_q_deg": q[0],
        "initial_q_ref_deg": previous[0],
        "close_sign": 1,
        "max_q_reference_discontinuity_deg": float(np.max(np.abs(previous[1:] - command[:-1]))),
        "max_speed_reconstruction_error_deg_s": float(np.nanmax(np.abs((command - previous) / dt - speed))),
        "force_target_changes": segments,
    }


if __name__ == "__main__":
    output = {
        "model_path": str(MODEL_FILE),
        "model_sha256": sha(MODEL_FILE),
        "model": MODEL,
        "method": "Unchanged model. Initialize once per log from first feedback q and q_prev_sent. Hold each q_sent from send_end to next; compare start-time alternative. Native valid mean force at original timestamps. Static diagnostic interpolates actual encoder q to native force time. Previous/first/final windows are one second. Four hundred Hz low intervals and the model's eight-tick contact loss are evaluated separately.",
        "sessions": {uid: run(uid) for uid in IDS},
    }
    (OUT / "plant_holdout.json").write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
