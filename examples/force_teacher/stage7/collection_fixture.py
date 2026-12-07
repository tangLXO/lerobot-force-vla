"""Deterministic disk-free QC fixture. Signals, camera reviews and events are all synthetic."""

from .collection_qc import recovery_evidence


def signals():
    start_ns, tick_ns = 1_000_000_000, 20_000_000
    rows, frames = [], []
    times, arrived, means = [], [], []
    rules = {"band_N": 0.5, "baseline_s": 0.2, "return_dwell_s": 0.2, "horizon_s": 2.0, "max_gap_s": 0.045}
    labels = {"session_id": "synthetic-session", "trial_id": "synthetic-trial", "events": [], "recovery": []}
    identity = {"object": "fixture", "grasp_id": "one-grasp", "task_version": 2}
    for i in range(100):
        t = start_ns + i * tick_ns
        force, action = (4.0, 1.0) if 18 <= i < 24 else (6.0, -1.0) if 60 <= i < 65 else (5.0, 0.0)
        frames.append({"decision_anchor_ns": t})
        rows.append(
            {
                "decision_anchor_ns": t,
                "epoch": 0,
                "tick_id": i,
                "prev_successful_tick_id": i - 1,
                "feedback_valid": True,
                "force_valid": True,
                "gripper_action_source": "teacher",
                "label_valid": True,
                "action_label_valid": True,
                "send_status": "submitted",
                "safety_override": False,
                "failure_reason": None,
                "force_target_effective_N": 5.0,
                "force_mean_N": force,
                "u_label_deg_s": action,
            }
        )
        for k in range(8):
            sample = t + k * 2_500_000
            times.append(sample)
            arrived.append(sample)
            means.append(force)
    markers = []
    for first, stop, name, sign in ((18, 45, "u", "under"), (60, 92, "o", "over")):
        markers.append(
            {
                **identity,
                "event_id": name,
                "event": "disturbance",
                "session_id": labels["session_id"],
                "trial_id": labels["trial_id"],
                "clock": "capture_host_perf_counter_ns",
                "host": "fixture-host",
                "marker_ns": frames[first]["decision_anchor_ns"],
                "cause": "synthetic load change",
                "direction": sign,
            }
        )
        labels["recovery"].append(
            {
                **identity,
                "event_id": name,
                "start": first,
                "stop": stop,
                "value": sign,
                "outcome": "recovered",
                "source": "dual_camera_review",
                "evidence": "generated test annotation",
            }
        )
    labels["events"].append(
        {
            **identity,
            "type": "drop",
            "frame": 80,
            "source": "dual_camera_review",
            "evidence": "synthetic drop despite force returning to band",
        }
    )
    return frames, rows, labels, markers, rules, "fixture-host", (times, arrived, means)


def run():
    args = signals()
    events = recovery_evidence(*args)
    expected = [(True, True, True), (True, True, False)]
    measured = [(e["eligible"], e["returned_to_band"], e["effective_recovery"]) for e in events]
    if measured != expected:
        raise ValueError("synthetic recovery scores differ from the constructed events")
    return {
        "source": "synthetic fixture, no hardware",
        "sensor_pairs": len(args[-1][0]),
        "action_frames": len(args[0]),
        "independent_grasps": 1,
        "events": events,
    }
