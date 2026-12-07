"""One provenance-preserving evaluation per attempted grasp; all timestamps are local monotonic ns."""

from __future__ import annotations

import argparse
import bisect
import json
import math
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import mean

from lerobot.force_control.trace import _distribution, _statistics

from ..stage7.collection import outside_dataset

VERSION = "b601-trial-evaluation/1"
OUTCOMES = (
    "correct_object",
    "held_through_transport",
    "placed_correctly",
    "released_correctly",
    "dropped",
    "human_takeover",
    "protective_stop",
)
MATCH = (
    "object_instance",
    "grasp_point",
    "contact_condition",
    "perturbation_protocol",
    "arm_motion_id",
    "handover_id",
    "control_hz",
    "safety_profile",
    "instruction_case",
)


def finite(v):
    return type(v) in (int, float) and math.isfinite(v)


def _input(value, name):
    if not value:
        raise ValueError(f"Missing or inconsistent {name}")


def _times(points):
    times = [p["at_ns"] for p in points]
    _input(
        all(type(t) is int and t >= 0 for t in times) and all(a < b for a, b in pairwise(times)),
        "timestamps",
    )
    return times


def _settle_runs(samples, target, band, dwell_ns, max_gap_ns):
    """Return the first observed band entry sustained to the end of a complete dwell."""
    entry = last = None
    for at, force in samples:
        if force is None or abs(force - target) > band:
            entry = None
        else:
            if entry is None or last is None or at - last > max_gap_ns:
                entry = at
            if at - entry >= dwell_ns:
                return entry, at
        last = at
    return None, None


def score(trial, *, band_N=0.5, dwell_s=0.2, max_gap_s=0.06, required_band_fraction=None):  # noqa: N803
    """Score one emitted input record. Aborted trials may have no ticks, but keep their outcome."""
    if not all(finite(x) and x > 0 for x in (band_N, dwell_s, max_gap_s)):
        raise ValueError("Force band, dwell and maximum gap must be finite and positive")
    _input(
        required_band_fraction is None or finite(required_band_fraction) and 0 < required_band_fraction <= 1,
        "required band fraction",
    )
    _input(finite(trial["force_max_age_ms"]) and trial["force_max_age_ms"] > 0, "source freshness")
    _input(trial.get("schema") == VERSION, "schema")
    for k in ("trial_id", "independent_id", "session_id", "method", "evidence", "match"):
        _input(trial.get(k), k)
    _input(
        isinstance(trial.get("instruction"), str)
        and bool(trial["instruction"].strip())
        or trial.get("instruction") is None
        and (
            trial.get("completion_status") in ("started", "unsaved", "failed", "interrupted", "aborted")
            or (trial.get("data_reference") or {}).get("technical_valid") is False
        ),
        "original instruction",
    )
    _input(trial["evidence"] in ("physical", "historical_teacher", "simulation", "fixed_replay"), "evidence")
    _input(
        isinstance(trial["method"], dict)
        and all(trial["method"].get(k) for k in ("name", "backbone", "feedback", "tactile_history")),
        "method",
    )
    truth = trial["outcomes"]
    for k in OUTCOMES:
        _input(k in truth and (truth[k] is None or type(truth[k]) is bool), k)
    _input(
        not (truth["dropped"] is True and truth["held_through_transport"] is True), "hold/drop observations"
    )
    if any(truth[k] is not None for k in OUTCOMES):
        _input(trial.get("outcome_source"), "outcome source")
    targets = trial["targets"]
    tt = _times(targets)
    for j, t in enumerate(targets):
        _input(
            type(t["revision"]) is int
            and t["revision"] >= 0
            and (j == 0 or t["revision"] >= targets[j - 1]["revision"]),
            "target revision",
        )
        if j and t["revision"] == targets[j - 1]["revision"]:
            _input(
                t.get("transition") in ("effective_ramp", "binding_boundary", "task_message_update"),
                "observed transition within a target revision",
            )
            if t.get("transition") == "effective_ramp":
                _input(
                    (t.get("binding"), t.get("language_N"))
                    == (targets[j - 1].get("binding"), targets[j - 1].get("language_N")),
                    "ramp within the same binding",
                )
        for field, origin in (
            ("language_N", "language_source"),
            ("predicted_N", "prediction_source"),
            ("effective_N", "effective_source"),
        ):
            if t.get(field) is not None:
                _input(finite(t[field]) and t[field] >= 0 and t.get(origin), field)
    rows = trial["samples"]
    _times(rows)
    _input(
        all(type(p["row_index"]) is int for p in rows)
        and all(a["row_index"] < b["row_index"] for a, b in pairwise(rows)),
        "control row order",
    )
    touch = trial.get("native", [])
    # Invalid native acquisition attempts may carry no force values. A peak uses all valid pairs.
    valid_native = [
        v for v in touch if v.get("valid") is True and all(finite(v.get(k)) for k in ("left_N", "right_N"))
    ]
    groups = defaultdict(list)
    for point in rows:
        at = point["at_ns"]
        idx = bisect.bisect_right(tt, at) - 1
        if idx < 0 or point.get("phase") not in ("feedback", "transport"):
            continue
        eligible = (
            point.get("valid") is True
            and all(finite(point.get(k)) for k in ("left_N", "right_N"))
            and type(point.get("force_ns")) is int
            and type(point.get("arrival_ns")) is int
            and 0 <= point["force_ns"] <= at
            and 0 <= point["arrival_ns"] <= at
            and at - point["force_ns"] <= trial["force_max_age_ms"] * 1e6
        )
        groups[idx].append((point, (point["left_N"] + point["right_N"]) / 2 if eligible else None))
    segments = []
    max_gap_ns = round(max_gap_s * 1e9)
    for i, target in enumerate(targets):
        values = groups[i]
        eff = target.get("effective_N")
        usable = [(pt, f) for pt, f in values if f is not None and eff is not None]
        controls = [
            {
                "decision_anchor_ns": pt["at_ns"],
                "phase": "FORCE_TRACK",
                "force_mean_N": f,
                "force_target_effective_N": eff,
                "feedback_valid": True,
            }
            for pt, f in usable
        ]
        standard = _statistics(controls, [], band_n=band_N)
        spans = []
        planned_ns = 0
        requested = target.get("language_N")
        for (a, fa), (b, fb) in pairwise(values):
            dt = b["at_ns"] - a["at_ns"]
            if b["row_index"] == a["row_index"] + 1:
                planned_ns += dt
            # Never integrate across a missing control tick, a phase exit or a known measurement gap.
            if (
                fa is not None
                and fb is not None
                and dt <= max_gap_ns
                and b["row_index"] == a["row_index"] + 1
            ):
                spans.append(
                    (
                        dt,
                        eff is not None and abs(fa - eff) <= band_N,
                        requested is not None and abs(fa - requested) <= band_N,
                    )
                )
        observed_ns = sum(dt for dt, _, _ in spans)
        in_band_ns = sum(dt for dt, inside, _ in spans if inside)
        contiguous = []
        previous = None
        for pt, f in values:
            if previous is not None and pt["row_index"] != previous + 1:
                contiguous.append((pt["at_ns"] - 1, None))
            contiguous.append((pt["at_ns"], f))
            previous = pt["row_index"]
        entry, confirm = (
            (None, None)
            if eff is None
            else _settle_runs(contiguous, eff, band_N, round(dwell_s * 1e9), max_gap_ns)
        )
        origin = values[0][0]["at_ns"] if values else None
        # For a target change that occurs during feedback the change time is the response-time origin.
        if i and values and rows and target["at_ns"] >= rows[0]["at_ns"]:
            before_idx = bisect.bisect_left([p["at_ns"] for p in rows], target["at_ns"]) - 1
            if before_idx >= 0 and rows[before_idx].get("phase") in ("transport", "feedback"):
                origin = target["at_ns"]
        down = (
            i > 0
            and eff is not None
            and targets[i - 1].get("effective_N") is not None
            and eff < targets[i - 1]["effective_N"]
        )
        undershoot = max([0.0] + [eff - f for _, f in usable]) if usable else None
        segments.append(
            {
                "revision": target["revision"],
                "binding": target.get("binding"),
                "source": dict(target),
                "feedback_ticks": len(values),
                "valid_ticks": len(usable),
                "valid_measurement_ticks": sum(f is not None for _, f in values),
                "mae_vs_effective_N": standard["force_track_mae_N"],
                "rmse_vs_effective_N": standard["force_track_rmse_N"],
                "mae_vs_language_N": mean(abs(f - requested) for pt, f in values if f is not None)
                if requested is not None and any(f is not None for _, f in values)
                else None,
                "overforce_N": standard["force_track_max_overshoot_N"],
                "underforce_N": undershoot,
                "step_overshoot_N": undershoot if down else standard["force_track_max_overshoot_N"],
                "in_band_tick_fraction": standard["force_track_in_band_fraction"],
                "observed_duration_s": observed_ns / 1e9,
                "in_band_duration_s": in_band_ns / 1e9,
                "eligible_phase_span_s": planned_ns / 1e9,
                "requested_in_band_fraction": sum(dt for dt, _, ok in spans if ok) / observed_ns
                if requested is not None and observed_ns
                else None,
                "in_band_time_fraction": in_band_ns / observed_ns
                if eff is not None and observed_ns
                else None,
                "settling_origin_ns": origin,
                "settling_entry_s": (entry - origin) / 1e9 if entry is not None else None,
                "settling_dwell_confirmed_s": (confirm - origin) / 1e9 if confirm is not None else None,
            }
        )
    observations = [
        (pt, f)
        for idx, vals in groups.items()
        for pt, f in vals
        if f is not None and targets[idx].get("effective_N") is not None
    ]
    measures = [(row["valid_ticks"], row["mae_vs_effective_N"]) for row in segments if row["valid_ticks"]]
    observed = sum(s["observed_duration_s"] for s in segments if s["source"].get("effective_N") is not None)
    events = []
    for e in trial.get("recovery_events", []):
        _input(e.get("event_id") and e.get("source"), "event identity and source")
        mark = e.get("marker_ns")
        confirmation = e.get("confirmed_ns")
        if mark is not None:
            _input(type(mark) is int and mark >= 0, "independent mark")
        if confirmation is not None:
            _input(
                type(confirmation) is int and mark is not None and confirmation >= mark,
                "event confirmation clock",
            )
        _input(
            not e.get("effective_recovery")
            or (
                e.get("eligible")
                and e.get("returned_to_band")
                and confirmation is not None
                and not e.get("adverse_events")
            ),
            "verified recovery",
        )
        events.append(
            {**e, "return_confirmation_s": None if confirmation is None else (confirmation - mark) / 1e9}
        )
    _input(len({e["event_id"] for e in events}) == len(events), "unique recovery IDs")
    adverse = any(truth[k] is True for k in OUTCOMES[-3:])
    wanted = [truth[k] for k in OUTCOMES[:4]]
    success = (
        False
        if adverse or False in wanted
        else (
            True if all(x is True for x in wanted) and all(truth[k] is False for k in OUTCOMES[-3:]) else None
        )
    )
    force_pass = None
    contiguous_log = (
        bool(rows)
        and all(p.get("control_observed", True) is True for p in rows)
        and all(
            b["row_index"] == a["row_index"] + 1 and 0 < b["at_ns"] - a["at_ns"] <= max_gap_ns
            for a, b in pairwise(rows)
        )
    )
    expected = trial.get("expected_sample_range")
    if expected is not None:
        contiguous_log = contiguous_log and [rows[0]["row_index"], rows[-1]["row_index"] + 1] == expected
    if (
        required_band_fraction is not None
        and trial.get("force_window_complete") is True
        and expected is not None
        and contiguous_log
        and segments
        and all(
            s["requested_in_band_fraction"] is not None
            and s["observed_duration_s"] == s["eligible_phase_span_s"]
            and s["feedback_ticks"] == s["valid_measurement_ticks"]
            for s in segments
        )
    ):
        force_pass = all(s["requested_in_band_fraction"] >= required_band_fraction for s in segments)
    failed_attempt = (
        trial.get("completion_status") in ("unsaved", "failed", "interrupted", "aborted")
        or trial.get("operator_outcome") == "failure"
    )
    overall = (
        False
        if failed_attempt or success is False or force_pass is False
        else (True if success is True and force_pass is True else None)
    )

    def latency(name):
        a = trial.get("latency_ms", {}).get(name)
        if a is None:
            return {"source": None, **_distribution([])}
        _input(a.get("source") and all(finite(v) and v >= 0 for v in a["values"]), "timing provenance")
        return {"source": a["source"], **_distribution(a["values"])}

    motion = trial.get("arm_motion")
    result = {
        k: trial[k]
        for k in ("trial_id", "independent_id", "session_id", "evidence", "method", "match", "instruction")
    }
    result.update(
        segments=segments,
        outcomes=truth,
        outcome_source=trial.get("outcome_source"),
        manipulation_success=success,
        regrasp_verified=trial.get("regrasp_verified"),
        force_window_complete=trial.get("force_window_complete"),
        observed_control_log_contiguous=contiguous_log,
        target_schedule_origin_ns=rows[0]["at_ns"] if rows else None,
        requested_force_pass=force_pass,
        force_task_success=overall,
        comparison_block=trial.get("comparison_block"),
        completion_status=trial.get("completion_status"),
        failure_reason=trial.get("failure_reason"),
        valid_force_ticks=len(observations),
        trial_force_mae_N=(sum(n * v for n, v in measures) / len(observations) if observations else None),
        in_band_time_fraction=sum(s["in_band_duration_s"] for s in segments) / observed if observed else None,
        native_peak_N={f: max((v[f + "_N"] for v in valid_native), default=None) for f in ("left", "right")},
        native_acquisition_attempts=len(touch),
        native_invalid_or_incomplete_pairs=len(touch) - len(valid_native),
        native_valid_pairs=len(valid_native),
        recovery_events=events,
        arm_motion=motion,
        latency_ms={
            k: latency(k) for k in ("brain_forward", "brain_source_to_consumption", "local_feedback")
        },
        data_reference=trial.get("data_reference"),
        force_definition="bilateral_normal_mean_N",
    )
    return result


def _trial_metrics(row):
    """Reduce a trial once, retaining the source of each metric and any missing observation."""
    segments = row["segments"]
    errors = [(s["valid_ticks"], s["rmse_vs_effective_N"]) for s in segments if s.get("valid_ticks")]
    timed = row.get("latency_ms", {})
    native = row.get("native_peak_N", {})
    metrics = {
        "rmse_vs_effective_N": (
            math.sqrt(sum(n * error**2 for n, error in errors) / sum(n for n, _ in errors))
            if errors
            else None
        ),
        "in_band_observed_time_fraction": row.get("in_band_time_fraction"),
        "max_step_overshoot_N": max(
            (s["step_overshoot_N"] for s in segments if finite(s.get("step_overshoot_N"))), default=None
        ),
        "left_native_peak_N": native.get("left"),
        "right_native_peak_N": native.get("right"),
    }
    for name in ("brain_forward", "brain_source_to_consumption", "local_feedback"):
        metrics[f"{name}_trial_p99_ms"] = timed.get(name, {}).get("p99")
    return metrics


def _averages_by_trial(items):
    rows = [_trial_metrics(row) for row in items]
    results = {}
    for metric in rows[0]:
        observed = [r[metric] for r in rows if finite(r[metric])]
        results[metric] = {
            "observed_trials": len(observed),
            "unknown_trials": len(rows) - len(observed),
            "mean_over_observed_trials": mean(observed) if observed else None,
        }
    return results


def summarize(scored):
    """One weight per trial, never per frame. Paired comparison requires matched motion and protocol."""
    ids = [r["trial_id"] for r in scored]
    _input(len(ids) == len(set(ids)), "unique trial IDs")
    group = defaultdict(list)
    for r in scored:
        label = (r["evidence"], json.dumps(r["method"], sort_keys=True))
        group[label].append(r)
    table = []
    for (kind, _), items in group.items():
        roots = [r["independent_id"] for r in items]
        _input(len(roots) == len(set(roots)), "same grasp counted twice for one method")
        vals = [r["trial_force_mae_N"] for r in items if r["trial_force_mae_N"] is not None]
        table.append(
            {
                "evidence": kind,
                "method": items[0]["method"],
                "attempts": len(items),
                "unique_units": len(set(roots)),
                "verified_regrasps": sum(r.get("regrasp_verified") is True for r in items),
                "manipulation_outcomes": dict(Counter(str(r["manipulation_success"]) for r in items)),
                "force_task_outcomes": dict(Counter(str(r["force_task_success"]) for r in items)),
                "task_outcomes_by_trial": {
                    name: {
                        "yes": sum(r["outcomes"][name] is True for r in items),
                        "no": sum(r["outcomes"][name] is False for r in items),
                        "unknown": sum(r["outcomes"][name] is None for r in items),
                    }
                    for name in OUTCOMES
                },
                "trial_weighted_metrics": _averages_by_trial(items),
                "force_mae_trial_mean_N": mean(vals) if vals else None,
                "trials_with_force": len(vals),
                "missing_force_trials": len(items) - len(vals),
                "independent_markers": sum(
                    e["marker_ns"] is not None for r in items for e in r["recovery_events"]
                ),
                "effective_recoveries": sum(
                    bool(e["effective_recovery"]) for r in items for e in r["recovery_events"]
                ),
            }
        )
    return table


def _effective_schedule(trial):
    """Use offsets from the first observed decision so a host clock translation cannot change a contrast."""
    origin = trial.get("target_schedule_origin_ns")
    if type(origin) is not int or origin < 0 or not trial["segments"]:
        return None
    schedule = []
    for segment in trial["segments"]:
        target = segment["source"]
        at, goal = target.get("at_ns"), target.get("effective_N")
        if (
            type(at) is not int
            or at < 0
            or not finite(goal)
            or goal < 0
            or not target.get("effective_source")
        ):
            return None
        schedule.append((at - origin, goal))
    return schedule


def compare(
    a, b, *, allowed_path_fraction=None, allowed_duration_fraction=None, allowed_profile_peak_deg=None
):
    """Report what was matched before interpreting a feedback contrast."""
    differences = [k for k in MATCH if a["match"].get(k) is None or a["match"].get(k) != b["match"].get(k)]
    if a["evidence"] != b["evidence"]:
        differences.append("evidence")
    if [(v["binding"], v["source"].get("language_N")) for v in a["segments"]] != [
        (v["binding"], v["source"].get("language_N")) for v in b["segments"]
    ]:
        differences.append("requested_target_schedule")
    schedule_a, schedule_b = _effective_schedule(a), _effective_schedule(b)
    same_effective = (schedule_a == schedule_b) if schedule_a is not None and schedule_b is not None else None
    if same_effective is not True:
        differences.append("effective_target_schedule")
    arm_a, arm_b = a.get("arm_motion"), b.get("arm_motion")
    motion = scale_match = profile_difference = None
    if arm_a and arm_b:
        if arm_a.get("trace_sha256") and arm_a["trace_sha256"] == arm_b.get("trace_sha256"):
            motion = True
        elif all(finite(v) and v >= 0 for v in (allowed_path_fraction, allowed_duration_fraction)):

            def within(key, tol):
                x, y = arm_a.get(key), arm_b.get(key)
                return finite(x) and finite(y) and abs(x - y) <= tol * max(x, y, 1e-12)

            scale_match = within("joint_path_deg", allowed_path_fraction) and within(
                "duration_s", allowed_duration_fraction
            )
            pa, pb = arm_a.get("time_normalized_deg"), arm_b.get("time_normalized_deg")
            if (
                pa
                and pb
                and len(pa) == len(pb)
                and all(len(r) == 6 for r in (*pa, *pb))
                and finite(allowed_profile_peak_deg)
                and allowed_profile_peak_deg >= 0
            ):
                profile_difference = max(
                    abs(x - y) for ra, rb in zip(pa, pb, strict=True) for x, y in zip(ra, rb, strict=True)
                )
                motion = scale_match and profile_difference <= allowed_profile_peak_deg
    return {
        "trial_a": a["trial_id"],
        "trial_b": b["trial_id"],
        "matched_protocol": not differences,
        "matched_effective_target_schedule": same_effective,
        "matched_measured_motion": motion,
        "matched_path_and_duration": scale_match,
        "time_normalized_peak_axis_difference_deg": profile_difference,
        "eligible_for_matched_feedback_contrast": not differences
        and motion is True
        and a["method"]["backbone"] == b["method"]["backbone"],
        "unmatched": differences,
        "arm_a": a.get("arm_motion"),
        "arm_b": b.get("arm_motion"),
        "backbone_changed": a["method"]["backbone"] != b["method"]["backbone"],
        "interpretation": "descriptive comparison; inspect achieved motion and the assigned intervention",
    }


def evaluate(trials, *, motion_tolerances=None, **rules):
    matching = {}
    if motion_tolerances is not None:
        labels = ("allowed_path_fraction", "allowed_duration_fraction", "allowed_profile_peak_deg")
        _input(
            len(motion_tolerances) == len(labels) and all(finite(v) and v >= 0 for v in motion_tolerances),
            "three finite nonnegative motion tolerances",
        )
        matching = dict(zip(labels, motion_tolerances, strict=True))
    rows = [score(t, **rules) for t in trials]
    comparisons = [
        compare(a, b, **matching)
        for i, a in enumerate(rows)
        if a["comparison_block"]
        for b in rows[i + 1 :]
        if a["comparison_block"] == b["comparison_block"] and a["method"] != b["method"]
    ]
    return {
        "schema": VERSION,
        "rules": {**rules, "motion_tolerances": matching} if matching else rules,
        "trials": rows,
        "groups": summarize(rows),
        "matched_comparisons": comparisons,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="JSON array of trial records, including aborted attempts")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--band-N", type=float, default=0.5)
    p.add_argument("--dwell-s", type=float, default=0.2)
    p.add_argument("--max-gap-s", type=float, default=0.06)
    p.add_argument("--required-band-fraction", type=float)
    p.add_argument(
        "--motion-tolerances",
        type=float,
        nargs=3,
        metavar=("PATH_FRACTION", "DURATION_FRACTION", "MAX_AXIS_DEG"),
        help="Preregistered comparison limits for achieved arm motion; omit to require an identical trace",
    )
    args = p.parse_args()
    if args.input.resolve() == args.output.resolve():
        p.error("Input and evaluation output must have distinct paths")
    outside_dataset(args.output)
    report = evaluate(
        json.loads(args.input.read_bytes()),
        band_N=args.band_N,
        dwell_s=args.dwell_s,
        max_gap_s=args.max_gap_s,
        required_band_fraction=args.required_band_fraction,
        motion_tolerances=args.motion_tolerances,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
