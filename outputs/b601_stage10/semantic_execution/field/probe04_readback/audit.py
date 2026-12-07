"""Independently recompute nine source-time labels and physical extrema before the first restore write."""

import numpy as np
import pandas as pd

MS = 1_000_000
FORCE = ["force_left_N", "force_right_N"]
DELTA = ["delta_left_N", "delta_right_N", "delta_measured_close_deg"]


def stats(table):
    """Sample spread in the specified window, with both peak-to-peak and sample SD."""
    return {
        c: {
            "n": len(table),
            "min": float(table[c].min()),
            "max": float(table[c].max()),
            "median": float(table[c].median()),
            "span": float(table[c].max() - table[c].min()),
            "sample_sd": float(table[c].std()),
        }
        for c in table.columns
    }


def nearest(table, column, ns):
    """Nearest source sample; sorted rows choose the earlier source on a tie."""
    return table.iloc[np.abs(table[column].to_numpy(dtype="int64") - ns).argmin()]


def audit_hold(a, ticks, force, angle, fb, qb, profile, data):
    """Verify each official label from its per-source clock and retain all observed pre-restore ranges."""
    t = int(a.decision_ns)
    original = ticks[ticks.tick_id == a.tick_id].iloc[0]
    restore = ticks[(ticks.tick_id > a.tick_id) & (ticks.probe_stage == "restore")].iloc[0]
    stop = int(restore.grip_send_start_ns)
    exposure = ticks[(ticks.tick_id >= a.tick_id) & (ticks.tick_id < restore.tick_id)]
    assert (
        (exposure.probe_stage == "hold").all()
        and exposure.submission_complete.all()
        and not exposure.safety_override.any()
    )
    assert (exposure.q_sent_deg - a.q_target_deg).abs().max() <= profile["receipt_tolerance_deg"]
    assert original.contact and original.force_valid and original.feedback_valid
    last_force = force[(force.timestamp_ns <= t) & (force.arrival_timestamp_ns <= t)].iloc[-1]
    last_angle = angle[(angle.grip_rx_ns <= t) & (angle.decision_anchor_ns <= t)].iloc[-1]
    origin = np.array([*(last_force[FORCE].to_numpy(float)), last_angle.q_measured_deg])
    official = pd.read_csv(data / "responses.csv", float_precision="round_trip")
    alignment = pd.read_csv(data / "time_alignment.csv", float_precision="round_trip")
    labels = {}
    for h in [20, 100, 200]:
        f = nearest(force, "timestamp_ns", t + h * MS)
        q = nearest(angle, "grip_rx_ns", t + h * MS)
        numbers = np.array([*(f[FORCE].to_numpy(float)), q.q_measured_deg]) - origin
        row = official[(official.request_id == a.request_id) & (official.horizon_ms == h)].squeeze()
        clock = alignment[(alignment.request_id == a.request_id) & (alignment.horizon_ms == h)].squeeze()
        assert row.matched and row.no_resolved_movement and clock.status == "valid"
        assert [f.timestamp_ns, q.grip_rx_ns, f.arrival_timestamp_ns, q.decision_anchor_ns] == [
            clock.force_source_ns,
            clock.position_source_ns,
            clock.force_arrival_ns,
            clock.position_observed_ns,
        ]
        assert int(original.grip_send_end_ns) < min(int(f.timestamp_ns), int(q.grip_rx_ns))
        assert max(t + h * MS, int(f.timestamp_ns), int(q.grip_rx_ns)) <= a.hold_until_ns < stop
        assert abs(f.timestamp_ns - t - h * MS) <= profile["force_label_tolerance_ms"] * MS
        assert abs(q.grip_rx_ns - t - h * MS) <= profile["position_label_tolerance_ms"] * MS
        np.testing.assert_allclose(numbers, row[DELTA].to_numpy(float), atol=1e-10, rtol=0)
        labels[str(h)] = {
            "delta_L_R_angle": numbers.tolist(),
            "force_source_ms": (int(f.timestamp_ns) - t) / MS,
            "angle_rx_ms": (int(q.grip_rx_ns) - t) / MS,
            "force_arrival_ms": (int(f.arrival_timestamp_ns) - t) / MS,
            "angle_available_ms": (int(q.decision_anchor_ns) - t) / MS,
        }
    active_q = angle[(angle.grip_rx_ns >= a.write_completed_ns) & (angle.grip_rx_ns < stop)]
    active_f = force[(force.timestamp_ns >= a.write_completed_ns) & (force.timestamp_ns < stop)]
    qdelta = active_q.q_measured_deg - origin[-1]
    resolution = profile["angle_resolution_deg"]
    codes = (qdelta / resolution).round().astype(int)
    np.testing.assert_allclose(codes * resolution, qdelta, atol=1e-7, rtol=0)
    changed = active_q[codes != 0]
    first_idx = None if changed.empty else changed.index[0]
    first = (
        None
        if first_idx is None
        else {
            "receive_ns": int(active_q.loc[first_idx].grip_rx_ns),
            "decision_relative_ms": (int(active_q.loc[first_idx].grip_rx_ns) - t) / MS,
            "write_relative_ms": (int(active_q.loc[first_idx].grip_rx_ns) - a.write_completed_ns) / MS,
            "code_change": int(codes.loc[first_idx]),
            "angle_deg": float(active_q.loc[first_idx].q_measured_deg),
        }
    )
    peak = qdelta.abs().idxmax()
    sample = active_q.loc[peak]
    baseline = fb[FORCE].median()
    last = active_f.iloc[-1]
    return {
        "matched_labels": labels,
        "registered_start_L_R_angle": origin.tolist(),
        "angle_first_changed": first,
        "angle_max_abs_signed_deg": float(qdelta.loc[peak]),
        "angle_max_abs_signed_codes": int(codes.loc[peak]),
        "angle_min_max_deg": [float(active_q.q_measured_deg.min()), float(active_q.q_measured_deg.max())],
        "angle_peak_first_decision_ms": (int(sample.grip_rx_ns) - t) / MS,
        "restore_send_start_ms": (stop - t) / MS,
        "restore_write_completed_ms": (int(restore.grip_write_completed_ns) - t) / MS,
        "registered_hold_until_ms": (a.hold_until_ns - t) / MS,
        "written_reference_count": len(exposure),
        "baseline_force": stats(fb[FORCE]),
        "baseline_angle": stats(qb[["q_measured_deg"]]),
        "fixed_force": stats(active_f[FORCE]),
        "fixed_angle": stats(active_q[["q_measured_deg"]]),
        "final_force_source_ms": (int(last.timestamp_ns) - t) / MS,
        "final_force_L_R": last[FORCE].to_numpy(float).tolist(),
        "final_minus_local_median_L_R": (last[FORCE].astype(float) - baseline).tolist(),
        "last_50ms_median_minus_local_median_L_R": (
            active_f[active_f.timestamp_ns >= stop - 50 * MS][FORCE].median() - baseline
        ).tolist(),
    }


def contrasts(points, data):
    """Recompute each action-minus-hold baseline-subtracted contrast and compare the independent values."""
    reported = pd.read_csv(data / "paired_responses.csv", float_precision="round_trip")
    result = []
    assert len(reported) == 6
    for r in reported.itertuples():
        assert r.complete_triplet_grasps == 1
        action = r.contrast.split("_minus_hold")[0]
        h = str(r.horizon_ms)
        diff = (
            np.array(points[action]["matched_labels"][h]["delta_L_R_angle"])
            - points["hold"]["matched_labels"][h]["delta_L_R_angle"]
        )
        np.testing.assert_allclose(diff, [getattr(r, c) for c in DELTA], atol=1e-10, rtol=0)
        result.append({"contrast": r.contrast, "horizon_ms": r.horizon_ms, "delta_L_R_angle": diff.tolist()})
    return result
