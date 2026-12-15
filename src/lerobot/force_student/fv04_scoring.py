"""Receipt-based scoring for a supported, single-target FV04 attempt. Works with irregular clocks."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .fv04 import CONTRACT, INPUT, NORMALIZATION, SHARED, UNIT
from .fv04_online import successful_write


@dataclass(frozen=True)
class Window:
    """No hardware defaults. The caller must choose and record the limits before measuring."""

    target_n: float
    duration_ns: int
    dwell_ns: int
    band_n: float
    max_gap_ns: int
    min_effect_n: float

    def __post_init__(self):
        """Reject nonpositive or unobservable time intervals."""
        if (
            any(type(x) is not int or x <= 0 for x in (self.duration_ns, self.dwell_ns, self.max_gap_ns))
            or self.dwell_ns > self.duration_ns
            or not all(math.isfinite(v) and v > 0 for v in (self.target_n, self.band_n, self.min_effect_n))
        ):
            raise ValueError("Invalid scoring contract")


def _eligible(row, method, sha, target):
    g = row.get("fv04") or {}
    decision = row["decision_anchor_ns"]
    return (
        g.get("method") == method
        and g.get("sha256") == sha
        and g.get("target_N") == target == row.get("force_target_effective_N")
        and row.get("epoch") == g["attempt"]["owner_epoch"]
        and row.get("object_id") == g["attempt"]["object_id"]
        and g["target_effective_ns"] <= decision < g["target_expiry_ns"]
        and g["grant_source_ns"] <= g["grant_ns"] <= decision
        and row.get("force_valid") is True
        and row.get("feedback_valid") is True
        and 0 <= row["force_timestamp_ns"] <= row["force_arrival_timestamp_ns"] <= decision
        and 0 <= decision - row["force_timestamp_ns"] <= row["force_max_age_ms"] * 1e6
        and 0 <= decision - row["feedback_received_ns"] <= row["joint_feedback_max_age_ms"] * 1e6
        and all(math.isfinite(row[k]) for k in ("force_left_N", "force_right_N", "q_measured_deg"))
    )


def qualified(row, method, sha, window, alignment):
    """Require physical-clock freshness, source, output convention and a real per-axis receipt."""
    if (
        not _eligible(row, method, sha, window.target_n)
        or row.get("phase") != "FORCE_TRACK"
        or row.get("feedback_stage") != "force_feedback"
        or row["fv04"]["shadow"]
        or not alignment
        or row["fv04"].get("alignment_ns") != alignment
        or row["decision_anchor_ns"] <= alignment
        or row.get("teacher_active")
        or successful_write(row) is None
    ):
        return False
    source = method if method in ("fixed_ip", "adaptive_ip") else "student"
    if (
        row.get("gripper_action_source") != source
        or row["fv04"].get("source") != source
        or row.get("action_sources", {}).get("gripper.pos") != source
        or row.get("submitted_action", {}).get("gripper.pos") != row["q_sent_deg"]
        or row["send_end_ns"] >= row["fv04"]["expires_ns"]
    ):
        return False
    if source != "student":
        return row.get("controller_algorithm") == source and (source == "fixed_ip" or "adaptive_ip" in row)
    p = row.get("student_prediction") or {}
    return (
        p.get("sha256") == sha
        and p.get("method") == method
        and p.get("contract") == CONTRACT
        and p.get("unit") == UNIT
        and p.get("input") == INPUT
        and p.get("normalization") in (NORMALIZATION, SHARED)
        and p.get("target_N") == window.target_n
        and p.get("decision_ns") == row["decision_anchor_ns"]
        and p.get("candidate_deg") == row["q_candidate_deg"]
        and p.get("delta_close_deg") == row["delta_student_deg"]
        and all(row[k] == 0 for k in ("delta_i_deg", "delta_p_deg", "delta_setpoint_deg"))
        and math.isclose(
            row["q_prev_sent_deg"] + row["close_sign"] * p["delta_close_deg"],
            row["q_candidate_deg"],
            abs_tol=1e-9,
            rel_tol=0,
        )
    )


def _integrate(samples, start, end, stop, window):
    """Integrate measured force on the fixed clock; no credit for gaps or unobserved tails."""
    summary = {
        "start_ns": start,
        "end_ns": end,
        "coverage": 0.0,
        "in_band": 0.0,
        "observed_mae_N": None,
        "peak_left_N": None,
        "peak_right_N": None,
        "overshoot_N": None,
        "settled_ns": None,
        "entry_ns": None,
        "first_force_ns": None,
        "first_arrival_ns": None,
        "longest_gap_ns": None,
        "excursions": 0,
        "recoveries": 0,
        "recovery_ms": [],
    }
    if start is None or end is None or start >= end:
        return summary
    horizon = end - start
    previous = start
    support = band = weighted = 0
    gap = 0
    stable = departed = None
    peaks = [-math.inf] * 3
    # Require a subsequent independent receipt. Do not count the decision's input as its outcome.
    valid = [
        (t, a, left, r)
        for _, t, a, left, r in samples
        if start < t <= min(end, stop)
        and t <= a <= min(end, stop)
        and math.isfinite(left)
        and math.isfinite(r)
    ]
    for i, (t, a, left, r) in enumerate(valid):
        if i == 0:
            summary.update(first_force_ns=t, first_arrival_ns=a)
        gap = max(gap, t - previous)
        if t - previous > window.max_gap_ns:
            stable = None
        mean = (left + r) / 2
        peaks = [max(old, new) for old, new in zip(peaks, (left, r, mean), strict=True)]
        error = abs(mean - window.target_n)
        # Do not infer through gaps: only integrate an actually bracketed interval.
        following = valid[i + 1][0] if i + 1 < len(valid) else t
        dt = following - t if 0 <= following - t <= window.max_gap_ns else 0
        support += dt
        weighted += dt * error
        if error <= window.band_n:
            band += dt
            stable = t if stable is None else stable
            if t - stable >= window.dwell_ns:
                if summary["settled_ns"] is None:
                    summary.update(settled_ns=t, entry_ns=stable)
                if departed is not None:
                    summary["recoveries"] += 1
                    summary["recovery_ms"].append((t - departed) * 1e-6)
                    departed = None
        else:
            if summary["settled_ns"] is not None and departed is None:
                departed = t
                summary["excursions"] += 1
            stable = None
        previous = t
    if valid:
        summary.update(
            peak_left_N=peaks[0], peak_right_N=peaks[1], overshoot_N=max(0.0, peaks[2] - window.target_n)
        )
    summary.update(
        coverage=support / horizon,
        in_band=band / horizon,
        observed_mae_N=weighted / support if support else None,
        longest_gap_ns=max(gap, end - previous),
    )
    return summary


def score_attempt(rows, raw, window, identity, *, events=None):
    """Keep the whole attempt and the post-submission diagnosis on the same fixed deadline."""
    method, sha = identity["method"], identity["sha256"]
    events = events or {}
    raw = sorted(raw, key=lambda x: (x[1], x[0]))
    if len({s[0] for s in raw}) != len(raw) or any(
        b["tick_id"] <= a["tick_id"] for a, b in zip(rows, rows[1:], strict=False)
    ):
        raise ValueError("Mixed or duplicated evidence")
    initial = align = first = q_after = until = None
    failures = []
    for row in rows:
        t = row["decision_anchor_ns"]
        fault = row.get("phase") == "FAULT"
        if fault:
            failures.append(row.get("failure_reason") or "fault")
        if (
            initial is None
            and (row.get("fv04") or {}).get("joint_start_ns") == t
            and (
                _eligible(row, method, sha, window.target_n)
                and row["fv04"]["grant_ns"] < row["force_timestamp_ns"]
                and t < row["fv04"]["grant_until_ns"]
                and row["contact_estimate_valid"]
                and row["contact_estimate"] == "contact"
                and row.get("feedback_stage") == "reset"
            )
        ):
            initial = row
            until = t + window.duration_ns
            if (
                successful_write(row) is not None
                and row["gripper_action_source"] == "transition"
                and not row.get("teacher_active")
                and row["fv04"].get("reset_submitted_ns") == row["send_end_ns"]
            ):
                align = row["send_end_ns"]
        if initial is None or t > until:
            continue
        if row["run_uid"] != initial["run_uid"] or (
            row.get("fv04") and row["fv04"]["attempt"] != initial["fv04"]["attempt"]
        ):
            raise ValueError("Multiple attempts in one scoring window")
        if first is None and qualified(row, method, sha, window, align) and row["send_end_ns"] < until:
            first = row
        if (
            first is not None
            and q_after is None
            and row.get("feedback_valid")
            and row["feedback_sequence"] > first["feedback_sequence"]
            and first["send_end_ns"] < row["feedback_received_ns"] <= t <= until
            and math.isfinite(row["q_measured_deg"])
        ):
            q_after = row
        if fault:
            break
    start = initial["decision_anchor_ns"] if initial else None
    origin = first["send_end_ns"] if first else None
    stop = next(
        (r["decision_anchor_ns"] for r in rows if r["phase"] == "FAULT"),
        rows[-1]["decision_anchor_ns"] if rows else 0,
    )
    primary = _integrate(raw, start, until, stop, window)
    diagnostic = _integrate(raw, origin, until, stop, window)
    later = [r for r in rows if start is not None and start < r["decision_anchor_ns"] < until]
    accepted = [r for r in later if qualified(r, method, sha, window, align)]
    intervention = bool(
        events.get("intervention")
        or any(
            r.get("teacher_active") or (r.get("send_status") == "submitted" and r not in accepted)
            for r in later
        )
    )
    complete = bool(
        first
        and q_after
        and stop >= until
        and diagnostic["first_force_ns"] is not None
        and primary["longest_gap_ns"] <= window.max_gap_ns
        and diagnostic["longest_gap_ns"] <= window.max_gap_ns
        and not intervention
        and not failures
        and len(accepted) == len(later)
    )
    status = (
        "not_started"
        if not initial
        else "reset_failed"
        if not align
        else "no_accepted_action"
        if not first
        else "incomplete"
        if not complete
        else "complete"
    )
    return {
        "method": method,
        "sha256": sha,
        "window": asdict(window),
        "status": status,
        "complete": complete,
        "contact_ns": initial["force_timestamp_ns"] if initial else None,
        "target_effective_ns": initial["fv04"]["target_effective_ns"] if initial else None,
        "authorized_ns": initial["fv04"]["grant_ns"] if initial else None,
        "reset_ns": align,
        "control_granted_ns": align if first else None,
        "first_submit_ns": origin,
        "first_tick": first["tick_id"] if first else None,
        "first_angle_ns": q_after["feedback_received_ns"] if q_after else None,
        "first_read_deg": q_after["q_measured_deg"] if q_after else None,
        "first_read_seq": q_after["feedback_sequence"] if q_after else None,
        "first_source": first["gripper_action_source"] if first else None,
        "accepted": len(accepted),
        "clips": sum(bool(r["clip_flags"]) for r in accepted),
        "primary": primary,
        "diagnostic": diagnostic,
        "failures": failures,
        "intervention": intervention,
        "build_ms": (primary["settled_ns"] - start) / 1e6 if primary["settled_ns"] else None,
        "events": events,
        "dropped": events.get("dropped"),
        "task_success": None,
    }
