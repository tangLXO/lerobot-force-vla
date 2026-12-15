"""Verify complete single-object attempts, then query all three frozen policies at unchanged inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fv04_data import load_cache
from fv04_limits import replay_inputs
from fv04_observed import read
from fv04_station_model import MODERATE, PILOT, PROFILES, SYNTHETIC, station_model
from fv04_station_study import summarize
from fv04_transfer import events

from lerobot.force_student.fv04_scoring import Window
from lerobot.force_student.pilot_data import sha256_file

# Only used for same-input diagnosis. The actual decisions are in the independently checked Owner traces.
ROLE = {PILOT: (2.5, 12.0), SYNTHETIC: (2.0, 50.0), MODERATE: (2.0, 25.0)}


def ip_at_observations(f, dt, previous, target, kp, ki):
    delta = np.diff(f, prepend=previous)
    error = target - f
    return ki * dt * np.where(np.abs(error) > 0.03, error, 0.0) - kp * delta


def changes(sent):
    signs = np.sign(sent[sent != 0])
    return int(np.count_nonzero(np.diff(signs)))


def speed(fb):
    actual = fb.drop_duplicates("joint_receive_timestamp_ns", keep="first")
    if len(actual) < 2:
        return None
    dt = np.diff(actual.joint_receive_timestamp_ns.to_numpy(dtype=np.int64)) * 1e-9
    if np.any(dt <= 0):
        raise ValueError("Out-of-order angle receipt")
    return float(np.max(np.diff(actual.q_measured_deg) / dt))


def diagnose(directory, inputs, medians):
    v = read(directory / "execution.json")
    rows, raw, _ = events(directory / "trace")
    s = v["score"]
    score = s["primary"]
    zero = score["start_ns"]
    target = v["controller"]["score"]["target_n"]
    timeline = summarize(raw, zero, Window(**v["controller"]["score"]))
    if timeline["band"] != score["in_band"] or timeline["coverage"] != score["coverage"]:
        raise ValueError("Cannot reproduce full interval score")
    table = pd.DataFrame(rows)
    fb = table[table.gripper_action_source.eq("student") & table.send_status.eq("submitted")].copy()
    if (
        len(fb) != s["accepted"]
        or fb.teacher_active.any()
        or not fb.force_target_effective_N.eq(target).all()
        or not fb.close_sign.eq(1).all()
    ):
        raise ValueError("Unexpected controller or count")
    (reset,) = (r for r in rows if r.get("feedback_stage") == "reset" and r["send_status"] == "submitted")
    np.testing.assert_array_equal(
        fb.q_prev_sent_deg.to_numpy(), np.r_[reset["q_sent_deg"], fb.q_sent_deg.to_numpy()[:-1]]
    )
    active = v["identity"]["training_source"]
    x = replay_inputs(rows, raw)
    force = fb.force_mean_N.to_numpy()
    np.testing.assert_allclose(force, x[:, :2].astype(float).mean(1), atol=1e-6)
    unit = fb.dt_control_s.to_numpy()
    sent = (fb.q_sent_deg - fb.q_prev_sent_deg).to_numpy()
    lead = (fb.q_sent_deg - fb.q_measured_deg).to_numpy()
    instant = (fb.decision_anchor_ns.to_numpy() - zero) * 1e-6
    at_first = instant < 600
    initial = [(t, (left + right) / 2) for _, t, a, left, right in raw if zero < t <= a <= score["end_ns"]]
    peak = int(np.argmax([v for t, v in initial]))
    is_early = [v for t, v in initial[peak + 1 :] if t <= zero + 600_000_000]
    valley = min(initial[peak + 1 :], key=lambda pair: pair[1], default=(None, None))
    before = reset["force_mean_N"]
    actual = ip_at_observations(force, unit, before, target, *ROLE[active])
    timing = [r["student_prediction"]["inference_ms"] for r in rows if r.get("student_prediction")]
    metadata = {
        "attempt": directory.parent.name,
        "active": active,
        "weight": v["identity"]["sha256"],
        "success": v["force_pass"],
        "receipt": sha256_file(directory / "execution.json"),
        "n": len(sent),
        "peak_ms": (initial[peak][0] - zero) * 1e-6,
        "after_peak_min_through_600ms": min(is_early, default=None),
        "post_peak_valley_N": valley[1],
        "post_peak_valley_ms": (valley[0] - zero) * 1e-6 if valley[0] is not None else None,
        "measured_path_deg": abs(np.diff(fb.q_measured_deg)).sum(),
        "at_first_feedback_N": force[0],
        "reset_q_deg": reset["q_measured_deg"],
        "first_rx_speed_deg_s": (float(fb.q_measured_deg.iloc[0]) - reset["q_measured_deg"])
        * 1e9
        / (int(fb.joint_receive_timestamp_ns.iloc[0]) - reset["joint_receive_timestamp_ns"])
        if int(fb.joint_receive_timestamp_ns.iloc[0]) > reset["joint_receive_timestamp_ns"]
        else None,
        "first_submit_ms": (s["first_submit_ns"] - zero) * 1e-6,
        "first_angle_ms": (s["first_angle_ns"] - zero) * 1e-6,
        "first_force_ms": (s["diagnostic"]["first_force_ns"] - zero) * 1e-6,
        "diagnostic_mae_N": s["diagnostic"]["observed_mae_N"],
        "diagnostic_band": s["diagnostic"]["in_band"],
        "peak_delta_deg": abs(sent).max(),
        "max_lead_deg": lead.max(),
        "total_travel_deg": abs(sent).sum(),
        "reversals": changes(sent),
        "net_first_six_deg": sent[:6].sum(),
        "first_six_ip_deg": actual[:6].sum(),
        "early_net_deg": sent[at_first].sum(),
        "early_ip_deg": actual[at_first].sum(),
        "sent_vs_ip_mae_deg": abs(sent - actual).mean(),
        "sent_vs_ip_opposite": int((sent * actual < 0).sum()),
        "clipped": int(sum(bool(r) for r in fb.clip_flags)),
        "max_observed_speed_deg_s": speed(fb),
        "max_latency_ms": max(timing),
        "median_latency_ms": np.median(timing),
        "last_commit_margin_ms": (score["end_ns"] - int(fb.commit_check_ns.iloc[-1])) * 1e-6,
        **timeline,
    }
    diagnostics = []
    for name, (digest, network) in inputs.items():
        same = ip_at_observations(force, unit, before, target, *ROLE[name])
        # Use the deployment batch size. Larger GEMM blocking can cause small floating point differences.
        proposed = np.asarray([network.net.predict(row[None])[0] for row in x], dtype=float)
        if name == active:
            np.testing.assert_allclose(proposed, fb.delta_student_deg, atol=1e-7, rtol=0)
            if metadata["weight"] != digest:
                raise ValueError("Unverified policy origin")
        other = x.copy()
        other[:, 4:8] = medians[name]
        alt = np.asarray([network.net.predict(row[None])[0] for row in other], dtype=float)
        for label, mask in [
            ("all", np.ones(len(instant), dtype=bool)),
            ("first_six", np.arange(len(instant)) < 6),
            ("early_600ms", instant < 600),
            ("hold_after_1s", instant >= 1000),
            ("under", force < target - 0.25),
            ("over", force > target + 0.25),
        ]:
            if not mask.any():
                continue
            proposal = proposed[mask]
            ref = same[mask]
            diagnostics.append(
                {
                    "attempt": metadata["attempt"],
                    "active": active,
                    "query": name,
                    "query_sha256": digest,
                    "phase": label,
                    "n": len(proposal),
                    "wire_deg": sent[mask].sum(),
                    "query_deg": proposal.sum(),
                    "ref_deg": ref.sum(),
                    "query_peak_deg": abs(proposal).max(),
                    "proposal_mae_deg": abs(proposal - ref).mean(),
                    "proposal_opposite": int((proposal * ref < 0).sum()),
                    "clock_median_query_diff_deg": abs(proposal - alt[mask]).mean(),
                }
            )
    return metadata, diagnostics


def export(root, out, writer):
    inputs = {}
    medians = {}
    for key in PROFILES:
        _, checksum, net = station_model(root, key)
        inputs[key] = (checksum, net)
        home = root if key == PILOT else root / "aligned_clock"
        x, _, t, _ = load_cache(home / "data" / key)
        medians[key] = np.median(x[t.split.eq("train").to_numpy(), 4:8], axis=0)
    records = []
    comparisons = []
    inspected = 0
    for directory in sorted((root / "field").glob("*/physical-01")):
        v = read(directory / "execution.json")
        inspected += 1
        if not v["window_pass"]:
            continue
        record, groups = diagnose(directory, inputs, medians)
        records.append(record)
        comparisons.extend(groups)
    writer(pd.DataFrame(records), out / "field_scored.csv")
    writer(pd.DataFrame(comparisons), out / "field_action_queries.csv")
    return {"considered": inspected, "complete": len(records), "comparisons": len(comparisons)}
