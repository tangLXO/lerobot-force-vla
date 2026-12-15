"""Read-only timing and control analysis. Retain the original attempts and independent field scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_bench import ROOT, revision, save_json
from fv04_observed import audit, read
from fv04_station_audit import station_audit
from fv04_transfer import events

from lerobot.force_student.fv04_scoring import Window, _integrate
from lerobot.force_student.pilot_data import sha256_file


def summarize(raw, zero, window):
    """Reproduce the steady interval accounting and partition the full 3 s, including unobserved time."""
    stop = zero + window.duration_ns
    tab = pd.DataFrame(raw, columns=["seq", "source", "arrival", "left", "right"])
    legal = tab[(tab.source > zero) & (tab.source <= tab.arrival) & (tab.arrival <= stop)].copy()
    legal["mean"] = (legal.left + legal.right) / 2
    predicted = _integrate(raw, zero, stop, stop, window)
    gap = legal.source.diff().shift(-1).fillna(0)
    gap = gap.where((gap > 0) & (gap <= window.max_gap_ns), 0)
    error = legal["mean"] - window.target_n
    low = error < -window.band_n
    high = error > window.band_n
    inside = ~(low | high)
    times = legal.source - zero
    assert abs(gap[inside].sum() / window.duration_ns - predicted["in_band"]) < 1e-10
    first = next((int(x) for x in times[inside]), None)
    return {
        "at_600ms_N": float(legal.loc[times <= 600_000_000, "mean"].iloc[-1]),
        "peak_first_600ms_N": float(legal.loc[times <= 600_000_000, "mean"].max()),
        "first_entry_ms": first * 1e-6 if first else None,
        "settled_ms": (predicted["settled_ns"] - zero) * 1e-6 if predicted["settled_ns"] else None,
        "observed_pairs": len(legal),
        "missing_ms": (window.duration_ns - gap.sum()) * 1e-6,
        "low_ms": gap[low].sum() * 1e-6,
        "high_ms": gap[high].sum() * 1e-6,
        "inside_ms": gap[inside].sum() * 1e-6,
        "band": predicted["in_band"],
        "coverage": predicted["coverage"],
        "bracketed_mae_N": predicted["observed_mae_N"],
        "gap_ms": predicted["longest_gap_ns"] * 1e-6,
        "excursions": predicted["excursions"],
        "confirmed_recoveries": predicted["recoveries"],
        "peak_mean_N": float(legal["mean"].max()),
        "peak_left_N": predicted["peak_left_N"],
        "peak_right_N": predicted["peak_right_N"],
        "either_ge_6N": bool((legal[["left", "right"]] >= 6).any().any()),
        "last_1s_bias_N": float(np.average(error[times > 2e9], weights=gap[times > 2e9]))
        if gap[times > 2e9].sum()
        else None,
    }


def teacher_proposal(rows, reset):
    """Seed measurement P from the successfully submitted pure reference reset."""
    previous = reset["force_mean_N"]
    proposed = []
    for row in rows:
        force = row["force_mean_N"]
        error = row["force_target_effective_N"] - force
        delta_i = 12 * row["dt_control_s"] * error if abs(error) > 0.03 else 0.0
        proposed.append(delta_i - 2.5 * (force - previous))
        previous = force
    return np.asarray(proposed)


def historical(desktop, window):
    records = []
    for group, selector in (
        ("bottle_contact_ip_timing_20261117", "*next_tick"),
        ("bottle_contact_ip_timing_5s_20261117", "*next_tick"),
        ("student_closed_loop_20261117", "*teacher*"),
    ):
        for folder in sorted((desktop / "outputs" / group).glob(selector + "/run/stream")):
            controls, raw, m = events(folder)
            cfg = m["metadata"]["config"]
            fb = [
                r
                for r in controls
                if r.get("feedback_stage") == "force_feedback" and r["send_status"] == "submitted"
            ]
            (reset,) = [r for r in controls if r.get("feedback_stage") == "reset"]
            if (
                not m["complete"]
                or not fb
                or not all(
                    r["teacher_active"]
                    and r["gripper_action_source"] == "teacher"
                    and r["force_target_effective_N"] == 5
                    and not r["safety_override"]
                    for r in fb
                )
                or reset["send_status"] != "submitted"
                or reset["teacher_active"]
                or reset["gripper_action_source"] != "transition"
                or cfg["teacher"]["kp_deg_per_N"] != 2.5
                or cfg["teacher"]["ki_deg_per_N_s"] != 12
                or cfg["teacher"]["gripper_follow_speed_deg_s"] != 100
            ):
                raise ValueError("Unexpected historical Teacher")
            correction = teacher_proposal(fb, reset)
            np.testing.assert_allclose(correction, [r["delta_raw_deg"] for r in fb], atol=1e-10, rtol=0)
            onset = min(a for _, _, a, left, right in raw if (left + right) / 2 >= 0.10)
            full = fb[-1]["send_end_ns"] >= onset + window.duration_ns
            record = {
                "group": group,
                "run": folder.parents[1].name,
                "feedback": len(fb),
                "pure_reset_deg": reset["q_sent_deg"] - reset["q_prev_sent_deg"],
                "peak_delta_deg": max(abs(r["q_sent_deg"] - r["q_prev_sent_deg"]) for r in fb),
                "peak_lead_deg": max(abs(r["q_sent_deg"] - r["q_measured_deg"]) for r in fb),
                "feedback_through_end": full,
                "available_s": (fb[-1]["send_end_ns"] - onset) * 1e-9,
                "control_sha256": m["files"]["control.jsonl"]["sha256"],
                "raw_sha256": m["files"]["raw_force.jsonl"]["sha256"],
            }
            if full:
                record.update(summarize(raw, onset, window))
            records.append(record)
    df = pd.DataFrame(records)
    if len(df) != 7 or df.feedback.sum() != 1369 or df.feedback_through_end.sum() != 5:
        raise ValueError("Historical reference denominator changed")
    return df


def drop_history(desktop):
    folder = desktop / "outputs/teacher_bottle_transfer_20261119/teacher/0ac3c9de-f15f-4f0c-8520-23629c73c002"
    path = folder / "control.jsonl"
    rows = [json.loads(q) for q in path.read_bytes().splitlines()]
    before, after = [r for r in rows if r["tick_id"] in (902, 903)]
    if any(
        r["send_status"] != "submitted"
        or r["force_target_effective_N"] != 5
        or not r["teacher_active"]
        or r["feedback_stage"] != "force_feedback"
        for r in (before, after)
    ):
        raise ValueError("Missing nearby training decisions")
    if before["q_sent_deg"] != after["q_prev_sent_deg"]:
        raise ValueError("Missing predecessor")
    return {
        "origin": "pilot_train_5N_bottle_seven_axis",
        "control_sha256": sha256_file(path),
        "ticks": [902, 903],
        "force_N": [before["force_mean_N"], after["force_mean_N"]],
        "angle_deg": [before["q_measured_deg"], after["q_measured_deg"]],
        "ip_deg": [after["delta_i_deg"], after["delta_p_deg"]],
        "submitted_delta_deg": after["q_sent_deg"] - before["q_sent_deg"],
    }


def study(root, desktop, out):
    docs = station_audit(root, out)
    folder = root / "field/20261215-bottle-body-04"
    e = read(folder / "physical-01/execution.json")
    rawcheck = audit(root, folder)
    frozen = read(folder / "audited.json")
    if rawcheck != {**frozen, "audit": revision()}:
        raise ValueError("Changed field receipt")
    controls, raw, m = events(folder / "physical-01/trace")
    window = Window(**e["controller"]["score"])
    w = e["score"]["primary"]
    zero = w["start_ns"]
    timeline = summarize(raw, zero, window)
    if (
        not e["window_pass"]
        or e["force_pass"]
        or timeline["band"] != w["in_band"]
        or timeline["coverage"] != w["coverage"]
    ):
        raise ValueError("Changed field score")
    fb = pd.DataFrame(
        [
            r
            for r in controls
            if r.get("feedback_stage") == "force_feedback" and r["send_status"] == "submitted"
        ]
    )
    if (
        not fb.gripper_action_source.eq("student").all()
        or fb.teacher_active.any()
        or len(fb) != 149
        or any(fb.clip_flags)
    ):
        raise ValueError("Owner roles changed")
    fb["time_s"] = (fb.decision_anchor_ns - zero) * 1e-9
    fb["sent"] = fb.q_sent_deg - fb.q_prev_sent_deg
    fb["error"] = 5 - fb.force_mean_N
    # Counterfactual one-tick application of the historical Teacher at unchanged observations.
    (reset,) = (r for r in controls if r.get("feedback_stage") == "reset")
    fb["ip"] = teacher_proposal(fb.to_dict("records"), reset)
    fb["bias"] = fb.sent - fb.ip
    fb["age_ms"] = (fb.decision_anchor_ns - fb.feedback_received_ns) * 1e-6
    fb["lead_deg"] = fb.q_sent_deg - fb.q_measured_deg
    fb["phase"] = pd.cut(fb.time_s, [0, 0.6, 1, 2, 3], labels=["0-0.6", "0.6-1", "1-2", "2-3"])
    diag = fb.groupby("phase", observed=True).agg(
        n=("time_s", "size"),
        mean_N=("force_mean_N", "mean"),
        peak_N=("force_mean_N", "max"),
        mean_sent_deg=("sent", "mean"),
        mean_reference_ip_deg=("ip", "mean"),
        mean_difference_deg=("bias", "mean"),
        reference_sum_deg=("sent", "sum"),
        age_ms=("age_ms", "median"),
        lead_deg=("lead_deg", "mean"),
    )
    diag.to_csv(out / "field04_phase.csv", lineterminator="\n")
    hist = historical(desktop, window)
    hist.to_csv(out / "historical_teacher.csv", index=False, lineterminator="\n")
    watch = next(r["fv04_terminal_watch"] for r in controls if r.get("fv04_terminal_watch"))
    high = fb[fb.force_mean_N > 5]
    above = high[high.force_mean_N > 5.25]
    docs.update(
        {
            "higher_force_decisions": len(high),
            "more_closing_than_ip": int((high.bias > 0).sum()),
            "mean_higher_force_bias_deg": float(high.bias.mean()),
            "over_band_decisions": len(above),
            "over_band_opens": int((above.sent < 0).sum()),
            "over_band_net_deg": float(above.sent.sum()),
            "higher_force_opposing_sign": int((high.sent * high.ip < 0).sum()),
            "first_600ms_sent_deg": float(fb.loc[fb.time_s < 0.6, "sent"].sum()),
            "first_600ms_same_input_ip_deg": float(fb.loc[fb.time_s < 0.6, "ip"].sum()),
            "attempt": folder.name,
            "code": e["code"],
            "score": timeline,
            "earliest_qualifying_ms": (e["score"]["first_submit_ns"] - zero) / 1e6,
            "later_force_ms": (e["score"]["diagnostic"]["first_force_ns"] - zero) / 1e6,
            "later_read_ms": (e["score"]["first_angle_ns"] - zero) / 1e6,
            "submit_replay_equal": e["replay_equal"],
            "peak_student_delta_deg": float(abs(fb.sent).max()),
            "age_median_ms": float(fb.age_ms.median()),
            "peak_sent_lead_deg": float(fb.lead_deg.max()),
            "watch_next_tick_after_end_ms": (watch["scheduled_ns"] - watch["end_ns"]) / 1e6,
            "watch_start_before_end_ms": (watch["end_ns"] - watch["examined_ns"]) / 1e6,
            "end_reason": controls[-1]["fv04_first_stop_cause"],
            "historic_bottle_drop": drop_history(desktop),
            "historical_full_windows": int(hist.feedback_through_end.sum()),
        }
    )
    save_json(out / "field04.json", docs)
    return docs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    parser.add_argument("--desktop", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=False)
    print(study(options.root, options.desktop, options.out))
