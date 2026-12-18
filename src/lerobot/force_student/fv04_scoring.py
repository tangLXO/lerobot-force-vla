"""Receipt-based scoring for a supported, single-target FV04 attempt. Works with irregular clocks."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

from lerobot.force_rl.fv05_continuous import RANDOM, RandomCycle

from .fv04 import CONTRACT, INPUT, NORMALIZATION, RELATIVE, SHARED, UNIT
from .fv04_online import successful_write, valid_observation
from .fv05_cycle import HOLD_NS, NS, VERSION, Cycle


@dataclass(frozen=True)
class Window:
    """No hardware defaults. The caller must choose and record the limits before measuring."""

    target_n: float
    duration_ns: int
    dwell_ns: int
    band_n: float
    max_gap_ns: int
    min_effect_n: float
    max_control_gap_ns: int

    def __post_init__(self):
        """Reject nonpositive or unobservable time intervals."""
        if (
            any(
                type(x) is not int or x <= 0
                for x in (self.duration_ns, self.dwell_ns, self.max_gap_ns, self.max_control_gap_ns)
            )
            or self.dwell_ns > self.duration_ns
            or not all(math.isfinite(v) and v > 0 for v in (self.target_n, self.band_n, self.min_effect_n))
        ):
            raise ValueError("Invalid scoring contract")


@dataclass(frozen=True)
class CycleScore(Window):
    """Keep the original single-target score contract byte-compatible."""

    program: str = VERSION

    def __post_init__(self):
        """Check the complete three-plateau clock and the registered force pair."""
        super().__post_init__()
        if self.program != VERSION or self.duration_ns != HOLD_NS or self.target_n not in (2.0, 3.0):
            raise ValueError("Wrong scoring program")


@dataclass(frozen=True)
class RandomCycleScore(Window):
    """A complete schedule, including every requested decimal value and nominal duration."""

    cycle: RandomCycle
    program: str = RANDOM

    def __post_init__(self):
        """A scoring window cannot reinterpret a registered legacy staircase."""
        super().__post_init__()
        if (
            self.program != RANDOM
            or not isinstance(self.cycle, RandomCycle)
            or self.duration_ns != self.cycle.duration_ns
            or self.target_n != self.cycle.initial
        ):
            raise ValueError("Invalid random force scoring window")


@dataclass(frozen=True)
class CaptureSequence:
    """Contact-relative, equal-duration I-P setpoints for a single 01-A grasp."""

    goals: tuple[float, ...]
    hold_ns: int

    def __post_init__(self):
        """Keep the scheduled references immutable during control and replay."""
        object.__setattr__(self, "goals", tuple(self.goals))
        if (
            type(self.hold_ns) is not int
            or self.hold_ns <= 0
            or len(self.goals) < 2
            or any(not math.isfinite(g) or g <= 0 for g in self.goals)
        ):
            raise ValueError("Invalid 01-A target sequence")

    @property
    def deadlines_ns(self):
        """End times of individual segments measured from contact."""
        return tuple(self.hold_ns * i for i in range(1, len(self.goals) + 1))

    def stage(self, elapsed_ns):
        """Select the target on the first decision at or after each boundary."""
        if not 0 <= elapsed_ns < self.hold_ns * len(self.goals):
            raise ValueError("Outside 01-A hold")
        return elapsed_ns // self.hold_ns

    def at(self, stage):
        """Return the registered setpoint for one version."""
        return self.goals[stage]


@dataclass(frozen=True)
class CaptureScore(Window):
    """Use the existing per-segment score without a training or probe program."""

    cycle: CaptureSequence
    program: str = "01-A"

    def __post_init__(self):
        """Bind the first target and the entire contact clock."""
        super().__post_init__()
        if (
            self.program != "01-A"
            or self.target_n != self.cycle.at(0)
            or self.duration_ns != self.cycle.deadlines_ns[-1]
            or self.cycle.hold_ns < self.dwell_ns
        ):
            raise ValueError("Inconsistent 01-A target schedule")


def force_passed(primary, threshold):
    """Require sustained success and the prescribed band time separately on every target."""
    if "segments" in primary and (
        not primary["segments"] or len(primary["segments"]) != primary.get("expected_segments", 3)
    ):
        return False
    return all(
        bool(part["settled_ns"] and part["in_band"] >= threshold)
        for part in primary.get("segments", [primary])
    )


def read_window(data):
    """Decode a registered score without upgrading a historical three-second attempt."""
    if data.get("program") == "01-A":
        return CaptureScore(**{**data, "cycle": CaptureSequence(**data["cycle"])})
    if data.get("program") == RANDOM:
        if not isinstance(data.get("cycle"), dict) or data["cycle"].get("protocol") != RANDOM:
            raise ValueError("Missing random scoring target sequence")
        return RandomCycleScore(**{**data, "cycle": RandomCycle(**data["cycle"])})
    return (CycleScore if "program" in data else Window)(**data)


def _goal(window, row):
    if isinstance(window, (RandomCycleScore, CaptureScore)):
        version = row.get("target_version")
        if type(version) is not int or not 0 <= version < len(window.cycle.goals):
            return None
        return window.cycle.at(version)
    if isinstance(window, CycleScore):
        version = row.get("target_version")
        if version not in (0, 1, 2):
            return None
        return 5.0 - window.target_n if version == 1 else window.target_n
    return window.target_n


def bind_evidence(rows, samples, window, *, native_guard=None):
    """Bind clocks, decisions and all native readings at collection, before any downstream rescore."""

    def encode(obj):
        return hashlib.sha256(
            json.dumps(
                obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
            ).encode("utf8")
        ).hexdigest()

    return {
        "run_uid": rows[0]["run_uid"] if rows else None,
        "control": encode(rows),
        "samples": encode(
            [[int(i), int(t), int(a), float(left), float(right)] for i, t, a, left, right in samples]
        ),
        "scoring": encode(asdict(window)),
        **({"native_guard": encode(native_guard)} if native_guard is not None else {}),
    }


def _arm_matches(row, g):
    if len(g.get("axes", ())) == 1:
        return g["axes"] == ["gripper"]
    m = row.get("arm_intent_metadata") or {}
    return (
        len(g.get("axes", ())) == 7
        and m.get("source") == "policy"
        and m.get("attempt") == g.get("attempt")
        and m.get("target_N") == g.get("target_N")
        and m.get("object_id") == row["object_id"]
    )


def _eligible(row, method, sha, target):
    g = row.get("fv04") or {}
    decision = row["decision_anchor_ns"]
    return (
        valid_observation(row)
        and _arm_matches(row, g)
        and g.get("method") == method
        and g.get("sha256") == sha
        and g.get("target_N")
        == target
        == row.get("force_target_effective_N")
        == row.get("force_target_requested_N")
        and row.get("epoch") == g["attempt"]["owner_epoch"]
        and row.get("object_id") == g["attempt"]["object_id"]
        and g["target_source_ns"] <= g["target_effective_ns"] <= decision < g["target_expiry_ns"]
        and g["grant_source_ns"] <= g["grant_ns"] <= decision
        and row.get("force_valid") is True
        and row.get("feedback_valid") is True
        and 0 <= row["force_timestamp_ns"] <= row["force_arrival_timestamp_ns"] <= decision
        and 0 <= decision - row["force_timestamp_ns"] <= row["force_max_age_ms"] * 1e6
        and 0 <= decision - row["feedback_received_ns"] <= row["joint_feedback_max_age_ms"] * 1e6
        and all(math.isfinite(row[k]) for k in ("force_left_N", "force_right_N", "q_measured_deg"))
    )


# Recognize only normalization contracts that can be decoded by load_policy.
ACCEPTED_SCALES = (NORMALIZATION, SHARED, RELATIVE)


def qualified(row, method, sha, window, alignment):
    """Require physical-clock freshness, source, output convention and a real per-axis receipt."""
    if (
        not _eligible(row, method, sha, _goal(window, row))
        or row.get("phase") != "FORCE_TRACK"
        or row.get("feedback_stage") != "force_feedback"
        or row["fv04"]["shadow"]
        or not alignment
        or not alignment < (row["fv04"].get("control_granted_ns") or 0) <= row["decision_anchor_ns"]
        or row["fv04"].get("alignment_ns") != alignment
        or row["decision_anchor_ns"] <= alignment
        or row.get("teacher_active")
        or row.get("student_mode") != ("teacher" if method in ("fixed_ip", "adaptive_ip") else "student")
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
        and p.get("normalization") in ACCEPTED_SCALES
        and p.get("normalization") == row["fv04"].get("normalization")
        and p.get("target_N") == _goal(window, row)
        and p.get("decision_ns") == row["decision_anchor_ns"]
        and p.get("candidate_deg") == row["q_candidate_deg"]
        and p.get("delta_close_deg") == row["delta_student_deg"] == row["delta_raw_deg"]
        and row["controller_algorithm"] == "student"
        and row["candidate_source"] == "force_student"
        and all(row[k] == 0 for k in ("delta_i_deg", "delta_p_deg", "delta_setpoint_deg"))
        and math.isclose(
            row["q_prev_sent_deg"] + row["close_sign"] * p["delta_close_deg"],
            row["q_candidate_deg"],
            abs_tol=1e-9,
            rel_tol=0,
        )
    )


def _cycle_integral(samples, start, end, stop, window, switches):
    """Separate plateau integrals. Never bridge a sample across an effective reference change."""
    if (
        not isinstance(window, (CycleScore, RandomCycleScore, CaptureScore))
        or start is None
        or end is None
        or not start < end
    ):
        return _integrate(samples, start, end, stop, window)
    parts = []
    for i, (lo, hi) in enumerate(zip([start, *switches], [*switches, end], strict=True)):
        if not lo < hi:
            continue
        target = _goal(window, {"target_version": i})
        item = _integrate(samples, lo, hi, stop, window, target=target)
        parts.append({**item, "target_N": target})
    out = dict(parts[0])
    if isinstance(window, (RandomCycleScore, CaptureScore)):
        out["expected_segments"] = len(window.cycle.goals)
    time = end - start
    support = [(part["end_ns"] - part["start_ns"]) * part["coverage"] for part in parts]
    out.update(
        end_ns=end,
        coverage=sum(support) / time,
        in_band=sum(part["in_band"] * (part["end_ns"] - part["start_ns"]) for part in parts) / time,
        observed_mae_N=sum((part["observed_mae_N"] or 0) * s for part, s in zip(parts, support, strict=True))
        / sum(support)
        if sum(support)
        else None,
        segments=parts,
    )
    for key in ("longest_gap_ns", "peak_left_N", "peak_right_N", "overshoot_N"):
        out[key] = max((part[key] for part in parts if part[key] is not None), default=None)
    out["excursions"] = sum(x["excursions"] for x in parts)
    out["recoveries"] = sum(x["recoveries"] for x in parts)
    out["recovery_ms"] = [t for x in parts for t in x["recovery_ms"]]
    if not isinstance(window, CaptureScore):
        out["initial_3s"] = _integrate(samples, start, min(start + 3 * NS, end), stop, window)
    return out


def _integrate(samples, start, end, stop, window, *, target=None):
    """Integrate measured force on the fixed clock; no credit for gaps or unobserved tails."""
    if target is None:
        target = window.target_n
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
        error = abs(mean - target)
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
        summary.update(peak_left_N=peaks[0], peak_right_N=peaks[1], overshoot_N=max(0.0, peaks[2] - target))
    summary.update(
        coverage=support / horizon,
        in_band=band / horizon,
        observed_mae_N=weighted / support if support else None,
        longest_gap_ns=max(gap, end - previous),
    )
    return summary


def _matches_raw(row, index):
    """Join actual source identities. A similar force curve from a different trial is not admissible."""
    sample = index.get(row.get("force_sequence"))
    return bool(
        sample
        and sample[1] == row["force_timestamp_ns"]
        and sample[2] == row["force_arrival_timestamp_ns"]
        and math.isclose(sample[3], row["force_left_N"], abs_tol=1e-6, rel_tol=1e-7)
        and math.isclose(sample[4], row["force_right_N"], abs_tol=1e-6, rel_tol=1e-7)
        and math.isclose((sample[3] + sample[4]) / 2, row["force_mean_N"], abs_tol=1e-6, rel_tol=1e-7)
    )


def _pure_approach(row):
    g = row["fv04"]
    source = "policy" if len(g["axes"]) == 7 else "teacher"
    return (
        row.get("feedback_stage") == "pre_contact"
        and row.get("phase") in ("FOLLOW", "APPROACH")
        and row.get("gripper_action_source") == source
        and row["action_sources"].get("gripper.pos") == source
        and not row.get("teacher_active")
        and row.get("student_prediction") is None
        and not row.get("rl")
        and row["decision_anchor_ns"] < g["grant_until_ns"]
        and all(
            row[k] == 0 for k in ("delta_i_deg", "delta_p_deg", "delta_setpoint_deg", "delta_student_deg")
        )
        and successful_write(row) is not None
    )


def _pure_reset(row):
    return (
        successful_write(row) is not None
        and row.get("phase") == "FORCE_TRACK"
        and row["gripper_action_source"] == "transition"
        and row["action_sources"].get("gripper.pos") == "transition"
        and row["send_end_ns"] < row["fv04"]["grant_until_ns"]
        and not row.get("teacher_active")
        and row.get("student_prediction") is None
        and all(
            row[k] == 0 for k in ("delta_i_deg", "delta_p_deg", "delta_setpoint_deg", "delta_student_deg")
        )
        and row.get("delta_contact_deg") == row["delta_raw_deg"] <= 0
        and row["fv04"].get("reset_submitted_ns") == row["send_end_ns"]
    )


def native_limits(metadata, raw_rows):
    """Bind separately recorded invalid arrivals and the actual supported profile, never simulator defaults."""
    w = (metadata.get("fv04_supported") or {}).get("contract")
    if not w:
        return None
    safety = metadata["config"]["safety"]
    return {
        "minimum": w["minimum_contact_n"],
        "approach": w.get("approach_ns") is not None,
        "left_limit": safety["hard_force_limit_left_N"],
        "right_limit": safety["hard_force_limit_right_N"],
        "invalid_arrivals": [r["arrival_timestamp_ns"] for r in raw_rows if r["is_valid"] is not True],
    }


def first_interruption(rows, raw, guard, start, until, align):
    """Count a hazard by when the Owner could know, even if the FAULT row was assembled later."""
    interrupts = [r["decision_anchor_ns"] for r in rows if r["phase"] == "FAULT"]
    edge_failure = False
    for row in rows:
        failure = row.get("fv04_first_native_failure") or {}
        watch = row.get("fv04_terminal_watch") or {}
        for key in (failure.get("arrival_ns"), failure.get("decision_ns"), row.get("fv04_stop_request_ns")):
            if type(key) is int:
                interrupts.append(key)
        if until is not None:
            edge_failure |= failure.get("arrival_ns") == until or bool(watch.get("terminal_error"))
            if watch.get("terminal_error_ns") is not None:
                interrupts.append(watch["terminal_error_ns"])
            if (
                row.get("fv04_stop_request_ns") == until
                and row.get("fv04_first_stop_cause") != "fv04_supported_window_end"
            ):
                edge_failure = True
    if guard is not None and start is not None:
        interrupts.extend(t for t in guard["invalid_arrivals"] if start <= t <= until)
        minimum = guard["minimum"]
        for _, s, t, left, right in raw:
            if not start <= t <= until:
                continue
            if (
                s > t
                or not math.isfinite(left + right)
                or left >= guard["left_limit"]
                or right >= guard["right_limit"]
                or (
                    (left + right) * 0.5 < minimum
                    or (align is not None and t >= align and min(left, right) <= 0)
                    if guard["approach"]
                    else min(left, right) < minimum
                )
            ):
                interrupts.append(t)
                edge_failure |= t == until
        # Guard triggers exactly at the cutoff are failures too. Do not credit a safety trip as a timed stop.
        edge_failure |= until in guard["invalid_arrivals"]
    return min(interrupts, default=None), edge_failure


def score_attempt(rows, raw, window, identity, *, events=None):
    """Keep both clock windows, rejected actions, missing data, interruptions and outcome evidence separate."""
    method, sha = identity["method"], identity["sha256"]
    events = events or {}
    raw = list(raw)
    native_guard = identity.get("native_guard")
    evidence_matches = identity.get("evidence") == bind_evidence(rows, raw, window, native_guard=native_guard)
    raw = sorted(raw, key=lambda x: (x[1], x[0]))
    index = {s[0]: s for s in raw}
    issues = [] if evidence_matches else ["unverified control, raw or scoring provenance"]
    if method not in ("fixed_ip", "adaptive_ip") and identity.get("normalization") not in ACCEPTED_SCALES:
        issues.append("unrecognized student normalization")
    if len(index) != len(raw):
        issues.append("duplicate raw sequence")
    if rows and any(r["run_uid"] != rows[0]["run_uid"] for r in rows):
        issues.append("mixed run identity")
    initial = align = first = q_after = until = start = granted = None
    failures = []
    timeline = []
    switches = []
    if isinstance(window, (RandomCycleScore, CaptureScore)):
        cycle = window.cycle
        edges = cycle.deadlines_ns[:-1]
    else:
        cycle = Cycle(window.target_n, "none") if isinstance(window, CycleScore) else None
        edges = (5 * NS, 10 * NS) if cycle else ()
    early_intervention = False
    for row in rows:
        t = row["decision_anchor_ns"]
        if row["phase"] == "FAULT":
            failures.append(row["failure_reason"] or "fault")
        g = row.get("fv04") or {}
        if until is not None and t >= until:
            continue
        if row.get("force_valid") and not _matches_raw(row, index):
            issues.append("raw/selected sample mismatch")
        if not g and row["phase"] != "FAULT" and (row["send_status"] == "submitted" or timeline):
            issues.append("unattributed control")
        if g:
            if row["phase"] != "FAULT":
                if initial is None and g.get("reset_decision_ns") != t and not _pure_approach(row):
                    early_intervention |= bool(
                        row.get("teacher_active")
                        or row.get("delta_i_deg")
                        or row.get("delta_p_deg")
                        or row.get("delta_setpoint_deg")
                    )
                    issues.append("invalid startup or hidden intervention")
                if successful_write(row) is None:
                    issues.append("bad Owner receipt")
            stage = cycle.stage(t - start) if cycle and start is not None and t >= start else 0
            changed = stage != len(switches)
            if cycle:
                if (
                    row.get("target_version") != stage
                    or g.get("target_sequence") != stage + 1
                    or g.get("target_N") != cycle.at(stage)
                ):
                    issues.append("wrong staircase target/version")
                if changed:
                    if (
                        stage != len(switches) + 1
                        or g.get("target_effective_ns") != t
                        or row.get("feedback_stage") != "force_feedback"
                        or t - start - edges[stage - 1] > window.max_control_gap_ns
                    ):
                        issues.append("wrong staircase edge")
                    elif len(switches) < len(edges):
                        switches.append(t)
            if g.get("normalization") != identity.get("normalization") or not _eligible(
                row, method, sha, cycle.at(stage) if cycle else window.target_n
            ):
                issues.append("wrong identity, observation or target")
            if timeline:
                prev = timeline[-1]
                if (
                    row["tick_id"] != prev["tick_id"] + 1
                    or not 0 < t - prev["decision_anchor_ns"] <= window.max_control_gap_ns
                    or (prev.get("commit_check_ns") or 0) > t
                ):
                    issues.append("non-contiguous Owner decisions")
                if (
                    row["prev_successful_tick_id"] != prev["tick_id"]
                    or row["q_prev_sent_deg"] != prev["q_sent_deg"]
                ):
                    issues.append("wrong reference predecessor")
                if any(
                    g[key] != prev["fv04"][key]
                    and not (changed and key in ("target_effective_ns", "target_sequence"))
                    for key in (
                        "attempt",
                        "target_origin",
                        "target_effective_ns",
                        "target_expiry_ns",
                        "target_sequence",
                        "target_source_ns",
                        "target_producer",
                        "axes",
                        "coordinate_token",
                        "shadow",
                    )
                ):
                    issues.append("changed attempt, axes, or target")
            timeline.append(row)
        if initial is None and g.get("reset_decision_ns") == t:
            valid_edge = index.get(g.get("contact_sequence"))
            first_touch = min(
                (
                    (a, s, i)
                    for i, s, a, left, right in raw
                    if g["target_source_ns"] <= a <= t
                    and 0 <= a - s <= row["force_max_age_ms"] * 1e6
                    and (
                        g.get("supported_end_ns") is not None
                        or s > timeline[0]["decision_anchor_ns"] - 200_000_000
                    )
                    and (left + right) * 0.5 >= row["contact_force_threshold_N"]
                ),
                default=None,
            )
            if (
                not valid_edge
                or first_touch
                != (g.get("contact_arrival_ns"), g.get("contact_source_ns"), g.get("contact_sequence"))
                or g["grant_ns"] >= g["contact_source_ns"]
                or not g["contact_source_ns"] <= g["contact_arrival_ns"] <= t < g["grant_until_ns"]
                or tuple(valid_edge[1:3]) != (g["contact_source_ns"], g["contact_arrival_ns"])
                or (valid_edge[3] + valid_edge[4]) * 0.5 < row["contact_force_threshold_N"]
                or not row["contact_estimate_valid"]
                or row["contact_estimate"] != "contact"
                or row.get("feedback_stage") != "reset"
                or not _eligible(row, method, sha, window.target_n)
            ):
                issues.append("invalid contact authorization")
                continue
            initial = row
            start = max(g["contact_arrival_ns"], g["grant_ns"], g["target_effective_ns"])
            if start != g["joint_start_ns"]:
                issues.append("wrong joint origin")
            until = start + window.duration_ns
            if g.get("supported_end_ns") is not None and g["supported_end_ns"] != until:
                issues.append("supported window does not match its registered endpoint")
            if _pure_reset(row):
                align = row["send_end_ns"]
        elif initial is not None and g:
            if any(
                g[k] != initial["fv04"][k]
                for k in ("grant_ns", "grant_sequence", "grant_until_ns", "grant_producer")
            ):
                issues.append("changed consumed permission")
            if (
                align
                and not g.get("shadow")
                and row.get("feedback_stage") == "force_feedback"
                and (
                    g.get("control_granted_ns") is None
                    or (granted is not None and g.get("control_granted_ns") != granted)
                )
            ):
                issues.append("missing or inconsistent controller grant")
            if granted is None and g.get("control_granted_ns") is not None and align:
                granted = g["control_granted_ns"]
                if not align < granted == t:
                    issues.append("invalid grant time")
            if (
                first is None
                and granted
                and qualified(row, method, sha, window, align)
                and row["send_end_ns"] < until
            ):
                first = row
            if (
                first is not None
                and q_after is None
                and row.get("feedback_valid")
                and row["feedback_sequence"] > first["feedback_sequence"]
                and first["send_end_ns"] < row["feedback_received_ns"] <= t
                and math.isfinite(row["q_measured_deg"])
            ):
                q_after = row
    cutoff, edge_failure = first_interruption(rows, raw, native_guard, start, until, align)
    stop = cutoff if cutoff is not None else max((s[2] for s in raw), default=0)
    later = [r for r in rows if initial and initial["decision_anchor_ns"] < r["decision_anchor_ns"] < until]
    accepted = [r for r in later if qualified(r, method, sha, window, align) and r["send_end_ns"] < until]
    intrusions = [
        r["decision_anchor_ns"]
        for r in later
        if r.get("teacher_active")
        or (
            r.get("send_status") == "submitted"
            and r.get("gripper_action_source") != initial["fv04"]["source"]
        )
    ]
    if events.get("intervention") and start is not None:
        intrusions.append(events.get("intervention_ns") or start)
    intervention = bool(intrusions or early_intervention or events.get("intervention"))
    if issues:
        first = q_after = None
        accepted = []
    origin = first["send_end_ns"] if first else None
    primary = _cycle_integral(raw, start, until, stop, window, switches)
    diagnostic = _cycle_integral(raw, origin, until, min([stop, *intrusions]), window, switches)
    # A teacher-only window never earns successful learner tracking time.
    if first is None or intervention:
        primary["in_band"] = 0.0
    if issues:
        primary = _integrate([], start, until, stop, window)
    within_fault = bool(edge_failure or (cutoff is not None and (until is None or cutoff < until)))
    complete = bool(
        first
        and q_after
        and stop >= until
        and len(switches) == len(edges)
        and diagnostic["first_force_ns"] is not None
        and primary["longest_gap_ns"] <= window.max_gap_ns
        and diagnostic["longest_gap_ns"] <= window.max_gap_ns
        and not intervention
        and not within_fault
        and not issues
        and len(accepted) == len(later)
        and accepted
        and until - accepted[-1]["decision_anchor_ns"] <= window.max_control_gap_ns
    )
    status = (
        "invalid_evidence"
        if issues
        else "not_started"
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
        "evidence_errors": sorted(set(issues)),
        "within_window_fault": within_fault,
        "contact_ns": initial["fv04"]["contact_source_ns"] if initial else None,
        "contact_available_ns": initial["fv04"]["contact_arrival_ns"] if initial else None,
        "target_effective_ns": initial["fv04"]["target_effective_ns"] if initial else None,
        "authorized_ns": initial["fv04"]["grant_ns"] if initial else None,
        "reset_decision_ns": initial["decision_anchor_ns"] if initial else None,
        "reset_ns": align,
        "control_granted_ns": granted,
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
        "build_ms": (primary["settled_ns"] - start) / 1e6 if primary["settled_ns"] and first else None,
        "events": events,
        "dropped": events.get("dropped"),
        "task_success": None,
    }
