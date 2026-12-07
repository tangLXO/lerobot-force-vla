"""Read-only BenchTrace comparison and Raw reward audit for RL Teacher."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from itertools import pairwise
from pathlib import Path

from PIL import Image, ImageDraw

from lerobot.force_control.trace import CONTROL_FILE, MANIFEST_FILE, RAW_FILE, SCHEMA
from lerobot.force_control.types import ForceObservation

from .reward import RewardAudit, RewardConfig, RewardResult, RewardTerms, RewardTracker

_NS = 1_000_000_000
_RECOVERY_EVENTS = frozenset({"low_force_recovery", "high_force_recovery", "contact_change_recovery"})
_COLORS = ("#007786", "#c64f34", "#5c5bb3", "#49783c", "#996100", "#252e36")


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _quantiles(values):
    ordered = sorted(value for value in values if _finite(value) and value >= 0)
    result = dict.fromkeys(("p50", "p95", "p99", "max"))
    result["count"] = len(ordered)
    if ordered:
        for name, quantile in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99), ("max", 1.0)):
            position = quantile * (len(ordered) - 1)
            lo, hi = math.floor(position), math.ceil(position)
            result[name] = ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)
    return result


def _read_rows(root, name, manifest, errors):
    def reject_constant(value):
        raise ValueError(f"Nonfinite JSON value {value}")

    evidence = manifest.get("files", {}).get(name, {})
    digest = hashlib.sha256()
    count = 0
    with (root / name).open("rb") as handle:
        for line in handle:
            digest.update(line)
            count += 1
            try:
                row = json.loads(line, parse_constant=reject_constant)
            except (UnicodeDecodeError, ValueError) as exc:
                raise ValueError(f"{root / name} contains malformed JSON on line {count}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{root / name} line {count} must be an object")
            yield row
        if (count, handle.tell(), digest.hexdigest()) != (
            evidence.get("rows"),
            evidence.get("size_bytes"),
            evidence.get("sha256"),
        ):
            errors.append(f"Manifest count, size or checksum mismatch for {name}")


class _Raw:
    def __init__(self, rows, metadata):
        left = metadata.get("left_feature", "left.normal_force")
        right = metadata.get("right_feature", "right.normal_force")
        points = []
        self.rejected = 0
        for row in rows:
            stamp, arrival, sequence = (
                row.get(key) for key in ("timestamp_ns", "arrival_timestamp_ns", "sequence")
            )
            if not all(type(value) is int and value >= 0 for value in (stamp, arrival, sequence)):
                self.rejected += 1
                continue
            values = row.get("values")
            values = values if isinstance(values, dict) else {}
            left_n, right_n = values.get(left), values.get(right)
            valid = row.get("is_valid") is True and _finite(left_n) and _finite(right_n)
            points.append(
                ForceObservation(
                    left_n if valid else 0.0, right_n if valid else 0.0, stamp, arrival, sequence, valid
                )
            )
        self.points = sorted(points, key=lambda point: (point.timestamp_ns, point.sequence))
        self.times = [point.timestamp_ns for point in self.points]

    def between(self, start, end):
        return self.points[bisect_left(self.times, start) : bisect_right(self.times, end)]


_CONTROL_FIELDS = frozenset(
    {
        "decision_anchor_ns",
        "dt_control_s",
        "phase",
        "epoch",
        "tick_id",
        "event",
        "phase_at_tick_start",
        "hybrid_transition",
        "contact_reference",
        "contact_event",
        "contact_alignment_pending",
        "communication_only",
        "force_target_effective_N",
        "force_mean_N",
        "controller_algorithm",
        "gripper_action_source",
        "student_mode",
        "q_sent_deg",
        "u_label_deg_s",
        "send_start_ns",
        "send_end_ns",
        "send_status",
        "clip_flags",
        "safety_override",
        "deadline_miss",
        "failure_reason",
        "loop_elapsed_s",
        "rl_cycle_ns",
        "rl_history_copy_ns",
        "rl",
        "rl_window",
        "rl_prediction",
        "rl_reward",
        "rl_fault_diagnostic",
        "rl_outcome",
        "rl_decision_period_s",
        "startup_evidence",
    }
)


@dataclass
class _Segment:
    epoch: int | None
    start_ns: int
    end_ns: int
    start_source: str
    target_n: float
    direction: int
    rows: list[dict]


def _segments(rows):
    segments = []
    segment = None
    for row in rows:
        anchor = row.get("decision_anchor_ns")
        if type(anchor) is not int:
            continue
        rl = row.get("rl") or {}
        explicit_start = rl.get("target_segment_ns")
        epoch = row.get("epoch")
        phase = row.get("phase")
        target = row.get("force_target_effective_N")
        if phase == "FAULT" and segment is not None:
            fault_times = [
                reward["fault_timestamp_ns"]
                for reward in row.get("rl_reward", ())
                if type(reward.get("fault_timestamp_ns")) is int
            ]
            diagnostic = row.get("rl_fault_diagnostic") or {}
            fault_ns = diagnostic.get("timestamp_ns")
            if type(fault_ns) is int:
                fault_times.append(fault_ns)
            segment.end_ns = max(segment.start_ns, min(fault_times, default=anchor))
            segment.rows.append(row)
            segment = None
            continue
        if row.get("communication_only"):
            continue
        active = phase == "FORCE_TRACK" or (phase == "APPROACH" and type(explicit_start) is int)
        if not active or not _finite(target):
            if segment is not None:
                segment.end_ns = anchor
                segment = None
            continue
        if segment is not None and (
            epoch == segment.epoch
            and target == segment.target_n
            and (type(explicit_start) is not int or explicit_start == segment.start_ns)
        ):
            segment.rows.append(row)
            segment.end_ns = anchor
            continue
        previous = segment
        if type(explicit_start) is int and 0 <= explicit_start <= anchor:
            start = explicit_start
            source = (
                "recorded_contact_detection"
                if start == rl.get("contact_detected_ns")
                else "recorded_target_activation"
            )
        elif previous is None:
            contact_ref = row.get("contact_reference") or {}
            candidate = contact_ref.get("timestamp_ns")
            start = candidate if type(candidate) is int and 0 <= candidate <= anchor else anchor
            source = "recorded_contact_reference" if start == candidate else "first_force_track_tick"
        else:
            start, source = anchor, "first_tick_with_effective_target"
        if previous is not None:
            previous.end_ns = max(previous.start_ns, start)
        baseline = (
            previous.target_n if previous is not None and previous.epoch == epoch else row.get("force_mean_N")
        )
        direction = rl.get("target_direction")
        if type(direction) is not int or direction not in (-1, 0, 1):
            direction = int(target > baseline) - int(target < baseline) if _finite(baseline) else 0
        segment = _Segment(epoch, start, anchor, source, target, direction, [row])
        segments.append(segment)
    return segments


def _force_metrics(raw, config, target, direction, start, end, *, reject_long_gaps=False):
    points = raw.between(start, end)
    low, high = target - config.error_band_n, target + config.error_band_n
    age_limit = round(config.sample_max_age_s * _NS)
    hold_limit = round(config.hold_duration_s * _NS)
    first_entry = hold_start = in_band_since = None
    held = covered = band_time = error_2n_time = 0
    weighted_absolute_error = weighted_signed_error = 0.0
    overshoot = absolute_peak = None
    left_peak = right_peak = None
    left_abs_peak = right_abs_peak = None
    tail_start = max(start, end - hold_limit)
    tail_support = tail_error = 0
    post_hold_exits = 0
    latest_supported_ns = None
    for point, following in pairwise([*points, None]):
        if not point.is_valid:
            in_band_since = None
            continue
        error = point.mean_N - target
        left_peak = point.left_N if left_peak is None else max(left_peak, point.left_N)
        right_peak = point.right_N if right_peak is None else max(right_peak, point.right_N)
        left_abs_peak = max(left_abs_peak or 0, abs(point.left_N))
        right_abs_peak = max(right_abs_peak or 0, abs(point.right_N))
        absolute_peak = max(absolute_peak or 0, abs(error))
        if direction:
            overshoot = max(overshoot or 0, direction * error)
        in_band = low <= point.mean_N <= high
        stop = (
            min(following.timestamp_ns, point.timestamp_ns + age_limit)
            if following is not None
            else point.timestamp_ns
        )
        duration = stop - point.timestamp_ns
        if reject_long_gaps and following is not None and following.timestamp_ns - point.timestamp_ns > age_limit:
            stop = point.timestamp_ns
            duration = 0
        covered += duration
        if duration:
            weighted_absolute_error += abs(error) * (duration / _NS)
            weighted_signed_error += error * (duration / _NS)
            tail_duration = max(0, stop - max(point.timestamp_ns, tail_start))
            tail_support += tail_duration
            tail_error += error * tail_duration
        if abs(error) >= 2:
            error_2n_time += duration
        if in_band:
            if first_entry is None:
                first_entry = point.timestamp_ns
            if in_band_since is None:
                in_band_since = point.timestamp_ns
            span = stop - in_band_since
            held = max(held, span)
            band_time += duration
            if hold_start is None and span >= hold_limit:
                hold_start = in_band_since
        else:
            if hold_start is not None and in_band_since is not None:
                post_hold_exits += 1
            in_band_since = None
        latest_supported_ns = stop
        if following is not None and stop < following.timestamp_ns:
            in_band_since = None
    durable_start = (
        in_band_since
        if latest_supported_ns is not None
        and end - latest_supported_ns <= age_limit
        and in_band_since is not None
        and latest_supported_ns - in_band_since >= hold_limit
        else None
    )
    return {
        "raw_valid_count": sum(point.is_valid for point in points),
        "raw_invalid_count": sum(not point.is_valid for point in points),
        "raw_support_s": covered / _NS,
        "in_band_fraction": band_time / covered if covered else None,
        "planned_window_in_band_fraction": band_time / (end - start) if end > start else None,
        "first_entry_s": None if first_entry is None else (first_entry - start) / _NS,
        "settle_with_hold_s": None if hold_start is None else (hold_start - start) / _NS,
        "longest_hold_s": held / _NS,
        "durable_entry_s": None if durable_start is None else (durable_start - start) / _NS,
        "observed_exits_after_hold": post_hold_exits,
        "meets_settle_hold": hold_start is not None
        and (hold_start - start) / _NS <= config.settle_deadline_s,
        "directional_overshoot_n": overshoot,
        "meets_overshoot": None if overshoot is None else overshoot <= config.overshoot_scale_n,
        "max_absolute_error_n": absolute_peak,
        "mean_absolute_error_n": weighted_absolute_error / (covered / _NS) if covered else None,
        "mean_signed_error_n": weighted_signed_error / (covered / _NS) if covered else None,
        "tail_mean_signed_error_n": tail_error / tail_support if tail_support else None,
        "tail_support_s": tail_support / _NS,
        "left_peak_n": left_peak,
        "right_peak_n": right_peak,
        "left_absolute_peak_n": left_abs_peak,
        "right_absolute_peak_n": right_abs_peak,
        "abs_error_at_least_2n_s": error_2n_time / _NS if covered else None,
    }


def _source(row):
    source = row.get("gripper_action_source")
    rl = row.get("rl") or {}
    if source == "force_rl":
        return rl.get("requested_stage") or rl.get("stage") or source
    if source == "student":
        return "student_50hz"
    return "ip" if source in (None, "teacher", "transition") else source


def _takeovers(segment, raw, config):
    takeovers = []
    previous = None
    for row in segment.rows:
        if row.get("send_status") != "submitted":
            continue
        if (
            previous is not None
            and row.get("gripper_action_source") in ("student", "force_rl")
            and previous.get("gripper_action_source") != row.get("gripper_action_source")
        ):
            start = row.get("send_start_ns")
            before_q, after_q = previous.get("q_sent_deg"), row.get("q_sent_deg")
            before_u, after_u = previous.get("u_label_deg_s"), row.get("u_label_deg_s")
            if type(start) is int:
                end = min(segment.end_ns, start + round(config.settle_deadline_s * _NS))
                before_points = raw.between(start - round(config.sample_max_age_s * _NS), start)
                baseline = next((point.mean_N for point in reversed(before_points) if point.is_valid), None)
                changes = (
                    [point.mean_N - baseline for point in raw.between(start, end) if point.is_valid]
                    if baseline is not None
                    else []
                )
                takeovers.append(
                    {
                        "source": _source(row),
                        "start_ns": start,
                        "window_s": max(0, end - start) / _NS,
                        "position_step_deg": after_q - before_q
                        if _finite(before_q) and _finite(after_q)
                        else None,
                        "velocity_step_deg_s": after_u - before_u
                        if _finite(before_u) and _finite(after_u)
                        else None,
                        "baseline_force_n": baseline,
                        "peak_force_deviation_n": max(map(abs, changes), default=None),
                    }
                )
        previous = row
    return takeovers


def _segment_report(segment, raw, config):
    counts = Counter(_source(row) for row in segment.rows if row.get("send_status") == "submitted")
    edges = [
        {"timestamp_ns": row["decision_anchor_ns"], "kind": "start" if rl["disturbance_active"] else "end"}
        for row in segment.rows
        if (rl := row.get("rl") or {}).get("disturbance_mark_ns") == row["decision_anchor_ns"]
        and "disturbance_active" in rl
    ]
    ends = {edge["timestamp_ns"] for edge in edges if edge["kind"] == "end"}
    recoveries = [
        {
            "event": "disturbance_end"
            if row["decision_anchor_ns"] in ends
            else row.get("contact_event") or row.get("event"),
            "start_ns": row["decision_anchor_ns"],
            **_force_metrics(raw, config, segment.target_n, 0, row["decision_anchor_ns"], segment.end_ns),
        }
        for row in segment.rows
        if row["decision_anchor_ns"] in ends
        or (row.get("event") in _RECOVERY_EVENTS and not (row.get("rl") or {}).get("disturbance_active"))
        or row.get("contact_event") in ("contact_lost", "contact_restored")
    ]
    submitted = [row["q_sent_deg"] for row in segment.rows if _finite(row.get("q_sent_deg"))]
    motion = [b - a for a, b in pairwise(submitted) if b != a]
    evaluation = [(row.get("rl") or {}).get("evaluation_index") for row in segment.rows]
    return {
        "epoch": segment.epoch,
        "start_ns": segment.start_ns,
        "end_ns": segment.end_ns,
        "duration_s": (segment.end_ns - segment.start_ns) / _NS,
        "start_source": segment.start_source,
        "target_n": segment.target_n,
        "direction": segment.direction,
        "controller": counts.most_common(1)[0][0] if counts else None,
        "evaluation_index": next((index for index in evaluation if index is not None), None),
        "submitted_total_travel_deg": sum(map(abs, motion)),
        "submitted_direction_reversals": sum(a * b < 0 for a, b in pairwise(motion)),
        "submitted_by_source": dict(counts),
        "model_versions": sorted(
            {str(model) for row in segment.rows if (model := (row.get("rl_prediction") or {}).get("model"))}
        ),
        "safety_intervention_count": sum(
            bool(row.get("clip_flags") or row.get("safety_override")) for row in segment.rows
        ),
        "fault_count": sum(
            row.get("phase") == "FAULT" and not (row.get("rl_fault_diagnostic") or {}).get("operator_stop")
            for row in segment.rows
        ),
        **_force_metrics(raw, config, segment.target_n, segment.direction, segment.start_ns, segment.end_ns),
        "takeovers": _takeovers(segment, raw, config),
        "recoveries": recoveries,
        "disturbance_edges": edges,
    }


def _drive_observation(rows, metadata):
    """Measure the host interval bracketed by enabled and disabled status feedback."""
    starts = (
        command.get("feedback") or {}
        for row in rows
        for command in (row.get("startup_evidence") or {}).get("commands", ())
        if command.get("stage") == "enable_only"
    )
    shutdown = (metadata.get("shutdown_evidence") or {}).get("fault_disposition") or {}
    endings = (
        item.get("feedback") or {}
        for item in shutdown.get("per_joint_results", ())
        if item.get("name") == "gripper"
    )
    start = next((item.get("receive_timestamp_ns") for item in starts if item.get("status_code") == 1), None)
    end = next((item.get("receive_timestamp_ns") for item in endings if item.get("status_code") == 0), None)
    return {
        "enabled_observed_ns": start,
        "disabled_observed_ns": end,
        "host_bracket_s": (end - start) / _NS
        if type(start) is int and type(end) is int and end >= start
        else None,
    }


def _recorded_config(metadata):
    config = (metadata.get("rl_config") or {}).get("reward")
    return RewardConfig(**config) if isinstance(config, dict) else None


def _audits(rows, raw, config, *, counterfactual):
    audits = {}
    tracker = RewardTracker(config) if config else None
    tracker_segment = tracker_epoch = None
    eligible = True
    rescored = matched = missing = different = errors = 0
    absolute_deltas = []
    new_audit = RewardAudit(config.version) if config else None
    result_fields = {item.name for item in fields(RewardResult)}
    for row in rows:
        if tracker is not None and tracker_epoch != row.get("epoch"):
            tracker_epoch = row.get("epoch")
            tracker.reset_episode()
            tracker_segment = None
            eligible = True
        for saved in row.get("rl_reward", ()):
            evidence = saved.get("evidence")
            try:
                original = RewardResult(
                    **{k: v for k, v in saved.items() if k in result_fields and k != "terms"},
                    terms=RewardTerms(**saved["terms"]) if saved.get("terms") else None,
                )
                audit = audits.setdefault(original.reward_version, RewardAudit(original.reward_version))
                audit.add(original)
                if not counterfactual and config is not None and original.reward_version != config.version:
                    different += 1
                    eligible = False
                if not (tracker and evidence and eligible):
                    missing += 1
                    eligible = False
                    continue
                segment = (original.target_n, evidence["segment_start_ns"], evidence["direction"])
                if tracker_segment != segment:
                    tracker.start_segment(*segment)
                    tracker_segment = segment
                points = raw.between(original.start_ns - config.sample_lookback_ns, original.end_ns)
                result = tracker.score(
                    original.start_ns,
                    original.end_ns,
                    points,
                    applied_action=evidence["applied_action"],
                    previous_action=evidence["previous_action"],
                    safety_intervened=evidence["safety_intervened"],
                    fault_reason=original.fault_reason,
                    fault_timestamp_ns=original.fault_timestamp_ns,
                    truncated=original.truncated,
                    observation_available=evidence["observation_available"],
                    attributed=evidence.get("attributed", True),
                )
                if result is None:
                    raise ValueError("duplicate fault transition")
                new_audit.add(result)
                rescored += 1
                if result.reward is not None and original.reward is not None:
                    absolute_deltas.append(abs(result.reward - original.reward))
                if (result.reward is None and original.reward is None) or (
                    result.reward is not None
                    and original.reward is not None
                    and math.isclose(result.reward, original.reward, rel_tol=1e-8, abs_tol=1e-8)
                ):
                    matched += 1
            except (KeyError, TypeError, AttributeError, ValueError, RuntimeError):
                eligible = False
                errors += 1
    return {
        "recorded_by_version": {
            version: {**asdict(audit), "normal_clip_rate": audit.normal_clip_rate}
            for version, audit in audits.items()
        },
        "raw_rescore": {
            "count": rescored,
            "matching_recorded_count": matched,
            "unavailable_count": missing,
            "reward_version_mismatch_count": different,
            "invalid_evidence_count": errors,
            "counterfactual": counterfactual,
            "absolute_reward_delta": _quantiles(absolute_deltas),
            "audit": None if new_audit is None else asdict(new_audit),
        },
    }


def _load(root, override):
    manifest = json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA or manifest.get("clock") != "host.perf_counter_ns":
        raise ValueError(f"{root} is not a supported host-monotonic BenchTrace")
    metadata = manifest.get("metadata", {})
    errors = []
    raw = _Raw(_read_rows(root, RAW_FILE, manifest, errors), metadata)
    rows = [
        {key: row[key] for key in row.keys() & _CONTROL_FIELDS}
        for row in _read_rows(root, CONTROL_FILE, manifest, errors)
    ]
    recorded = _recorded_config(metadata)
    config = override or recorded or RewardConfig()
    segments = [_segment_report(segment, raw, config) for segment in _segments(rows)]
    learner = [(row.get("rl") or {}).get("learner") or {} for row in rows]
    timing = {
        "owner_period_ms": _quantiles(
            row["dt_control_s"] * 1e3
            for row in rows
            if _finite(row.get("dt_control_s")) and not row.get("communication_only")
        ),
        "decision_period_ms": _quantiles(
            row["rl_decision_period_s"] * 1e3 for row in rows if _finite(row.get("rl_decision_period_s"))
        ),
        "loop_elapsed_ms": _quantiles(
            row["loop_elapsed_s"] * 1e3 for row in rows if _finite(row.get("loop_elapsed_s"))
        ),
        "rl_cycle_ms": _quantiles(
            row["rl_cycle_ns"] / 1e6 for row in rows if _finite(row.get("rl_cycle_ns"))
        ),
        "history_copy_ms": _quantiles(
            row["rl_history_copy_ns"] / 1e6 for row in rows if _finite(row.get("rl_history_copy_ns"))
        ),
        "window_pack_ms": _quantiles(
            window["pack_ns"] / 1e6
            for row in rows
            if _finite((window := row.get("rl_window") or {}).get("pack_ns"))
        ),
        "inference_ms": _quantiles(
            prediction["inference_ns"] / 1e6
            for row in rows
            if _finite((prediction := row.get("rl_prediction") or {}).get("inference_ns"))
        ),
    }
    faults = Counter(
        row.get("failure_reason") or "unspecified"
        for row in rows
        if row.get("phase") == "FAULT"
        and row.get("phase_at_tick_start") != "FAULT"
        and not (row.get("rl_fault_diagnostic") or {}).get("operator_stop")
    )
    identity = metadata.get("config") or {}
    runtime = identity.get("runtime") or {}
    final_rl = (metadata.get("rl_final") or {}).get("rl") or {}
    saved = final_rl.get("saved") or {}
    outcomes = Counter(row["rl_outcome"] for row in rows if row.get("rl_outcome"))
    run = {
        "root": str(root),
        "run_uid": manifest.get("run_uid"),
        "backend": metadata.get("backend"),
        "object_id": runtime.get("object_id") or metadata.get("object_id"),
        "condition_id": runtime.get("contact_condition_id"),
        "trace_complete": manifest.get("complete") is True and not errors,
        "integrity_errors": errors,
        "terminal_state": manifest.get("terminal_state"),
        "trace_failure_reason": manifest.get("failure_reason"),
        "control_rows": len(rows),
        "raw_rows": len(raw.points),
        "invalid_raw_row_count": raw.rejected,
        "faults": dict(faults),
        "outcomes": dict(outcomes),
        "drive_status_interval": _drive_observation(rows, metadata),
        "training": {
            "submitted_interactions": final_rl.get("interaction_steps"),
            "submitted_control_s": final_rl.get("submitted_control_s"),
            "final_critic_updates": saved.get("updates"),
            "final_actor_updates": saved.get("actor_updates"),
            "new_replay_transitions": saved.get("new_replay_transitions"),
            "critic_updates_this_segment": saved.get("critic_updates_this_segment"),
            "actor_updates_this_segment": saved.get("actor_updates_this_segment"),
            "valid_replay_size": saved.get("replay_size"),
            "replay_object_counts": saved.get("object_counts"),
            "planned_frozen_sequence_completed": final_rl.get("evaluation_completed"),
        },
        "segments": segments,
        "timing": timing,
        "faulted_target_segment_rate": sum(segment["fault_count"] > 0 for segment in segments) / len(segments)
        if segments
        else None,
        "safety_intervention_count": sum(
            bool(row.get("clip_flags") or row.get("safety_override")) for row in rows
        ),
        "deadline_miss_count": sum(row.get("deadline_miss") is True for row in rows),
        "metrics_config": asdict(config),
        "reward": _audits(rows, raw, override or recorded, counterfactual=override is not None),
        "learner_last_metrics": next((item for item in reversed(learner) if item), {}),
    }
    start = segments[0]["start_ns"] if segments else raw.times[0] if raw.times else 0
    end = segments[-1]["end_ns"] if segments else raw.times[-1] if raw.times else 0
    plot = _plot_series(raw, segments, start, end)
    return run, plot


def _plot_series(raw, segments, start, end):
    # Preserve native peaks when reducing long traces to at most two points per pixel bin.
    width_ns = max(1, (end - start) // 1000)
    bins = {}
    for point in raw.between(start, end):
        if not point.is_valid:
            continue
        key = (point.timestamp_ns - start) // width_ns
        observed = ((point.timestamp_ns - start) / _NS, point.mean_N)
        low, high = bins.get(key, (observed, observed))
        bins[key] = (
            min(low, observed, key=lambda item: item[1]),
            max(high, observed, key=lambda item: item[1]),
        )
    force = [point for pair in bins.values() for point in sorted(set(pair))]
    target = [
        ((segment[edge] - start) / _NS, segment["target_n"])
        for segment in segments
        for edge in ("start_ns", "end_ns")
    ]
    return force, target


def _draw_comparison(path, runs, plots):
    width, height = 1250, 580 + 18 * min(len(runs), 12)
    canvas = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(canvas)
    left, right, top, bottom = 80, width - 30, 72, 515
    points = [point for plot in plots for series in plot for point in series]
    xmax = max(1e-9, max((point[0] for point in points), default=1.0))
    lo = min(0.0, min((point[1] for point in points), default=0.0))
    hi = max(lo + 1.0, max((point[1] for point in points), default=1.0))
    draw.text((30, 22), "Raw force tracking comparison", fill="#202933", font_size=22)
    draw.text(
        (30, 51),
        "Time relative to the first recorded contact or target segment. Light lines show targets.",
        fill="#4d5860",
    )
    draw.text((8, 75), "Force (N)", fill="#202933")
    for i in range(6):
        fraction = i / 5
        x = left + fraction * (right - left)
        y = bottom - fraction * (bottom - top)
        draw.line((x, top, x, bottom), fill="#e4e9ed")
        draw.line((left, y, right, y), fill="#e4e9ed")
        draw.text((x - 10, bottom + 8), f"{xmax * fraction:.3g}", fill="#4d5860")
        draw.text((33, y - 6), f"{lo + (hi - lo) * fraction:.3g}", fill="#4d5860")
    draw.text((right - 55, bottom + 28), "Time (s)", fill="#202933")
    for index, (run, (force, target)) in enumerate(zip(runs, plots, strict=True)):
        color = _COLORS[index % len(_COLORS)]
        light = tuple((int(color[offset : offset + 2], 16) + 255) // 2 for offset in (1, 3, 5))
        for series, line_color in ((target, light), (force, color)):
            coords = [
                (left + (t / xmax) * (right - left), bottom - ((f - lo) / (hi - lo)) * (bottom - top))
                for t, f in series
            ]
            if len(coords) > 1:
                draw.line(coords, fill=line_color, width=2)
            elif coords:
                x, y = coords[0]
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=line_color)
        if index < 12:
            y = 551 + index * 18
            sources = ", ".join(sorted({str(segment["controller"]) for segment in run["segments"]}))
            draw.line((35, y + 6, 62, y + 6), fill=color, width=3)
            draw.text((70, y), f"{Path(run['root']).name}  |  {sources or 'Raw only'}", fill="#202933")
    if not points:
        draw.text((left + 25, top + 25), "No usable force samples", fill="#4d5860")
    canvas.save(path)


def export_report(
    roots: Iterable[str | Path], output: str | Path, *, reward_config: RewardConfig | None = None
) -> dict:
    """Export comparison JSON, per-segment CSV and an overlay PNG to a new directory."""
    roots = [Path(root).resolve() for root in roots]
    output = Path(output).resolve()
    if not roots or any(output.is_relative_to(root) for root in roots):
        raise ValueError("Provide at least one trace and an output directory outside the trace roots")
    runs, plots = zip(*(_load(root, reward_config) for root in roots), strict=True)
    report = {
        "schema": "force_rl_report_v1",
        "runs": runs,
        "limitations": [
            "Manifest checks verify the recorded count, size and checksum. Incomplete or mismatched traces are diagnostic evidence only.",
            "Settling and hold use valid Raw samples with bounded support. Software submission provides no motor execution acknowledgement.",
            "Historical traces may expose only the first FORCE_TRACK tick, so alignment before that tick is unavailable.",
            "Rescoring requires the effective contract and explicit action, timing, and segment evidence. Missing intervals prevent a faithful replay of the current episode.",
            "Takeover and disturbance recovery are reported when the trace identifies a source transition or disturbance event.",
            "Timing follows the recorded Owner boundaries. Empty distributions indicate unavailable measurements.",
            "The PNG aligns runs by their first segment; compare individual segment rows when target schedules differ.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    with (output / "report.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    flattened = [
        {
            "root": run["root"],
            "run_uid": run["run_uid"],
            "object_id": run["object_id"],
            **{key: value for key, value in segment.items() if not isinstance(value, (dict, list))},
        }
        for run in runs
        for segment in run["segments"]
    ]
    columns = list(flattened[0]) if flattened else ["root", "run_uid", "object_id", "target_n"]
    with (output / "segments.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flattened)
    _draw_comparison(output / "comparison.png", runs, plots)
    return report


def main() -> None:
    """Run a read-only trace comparison from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True, help="A new directory outside the traces")
    scoring = parser.add_mutually_exclusive_group()
    scoring.add_argument("--pilot-protocol", type=Path, help="Shared physical scoring protocol for frozen attempts")
    scoring.add_argument(
        "--reward-config", type=Path, help="Optional reward settings for counterfactual rescoring"
    )
    args = parser.parse_args()
    if args.pilot_protocol is not None:
        from .pilot_report import export_pilot_scores

        scores = export_pilot_scores(args.roots, args.output, args.pilot_protocol)
        if any(attempt["errors"] for attempt in scores["attempts"]):
            parser.exit(2, "Attempt evidence is missing or inconsistent; see pilot_scores.json.\n")
        return
    config = None
    if args.reward_config is not None:
        document = json.loads(args.reward_config.read_text(encoding="utf-8"))
        config = RewardConfig(**document.get("reward", document))
    export_report(args.roots, args.output, reward_config=config)


if __name__ == "__main__":
    main()
