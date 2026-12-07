"""Score frozen Stage 10 grasp attempts from verified BenchTrace source files."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from lerobot.force_control.trace import CONTROL_FILE, MANIFEST_FILE, RAW_FILE, SCHEMA

from .report import _NS, _finite, _force_metrics, _Raw, _read_rows
from .reward import RewardConfig

_EVALUATION_SOURCES = {
    "evaluate_ip": "teacher",
    "evaluate_adaptive_ip": "adaptive_ip",
    "evaluate_bc": "force_rl",
    "evaluate_student": "student",
    "evaluate_sac": "force_rl",
}


@dataclass(frozen=True)
class PilotProtocol:
    """Predeclared native-force windows and acceptance criteria shared by every method."""

    error_band_n: float
    dwell_s: float
    max_gap_s: float
    tail_s: float
    minimum_coverage: float | None
    required_in_band_fraction: float | None
    window_s: float | None = None
    descriptive_only: bool = False

    def __post_init__(self):
        """Reject absent onsite values and impossible observation windows."""
        if type(self.descriptive_only) is not bool:
            raise ValueError("descriptive_only requires a boolean")
        for name, value in vars(self).items():
            if name == "descriptive_only":
                continue
            if (
                self.descriptive_only
                and name in {"minimum_coverage", "required_in_band_fraction"}
                and value is None
            ):
                continue
            if name == "window_s" and value is None:  # Use the preregistered full target plateau.
                continue
            if not _finite(value) or value <= 0:
                raise ValueError(f"Fill a finite positive scoring value for {name}")
        if max(self.minimum_coverage or 0, self.required_in_band_fraction or 0) > 1:
            raise ValueError("Coverage and in-band fractions cannot exceed one")
        if self.window_s is not None and max(self.tail_s, self.dwell_s) > self.window_s:
            raise ValueError("Tail and dwell must fit the planned scoring window")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _observation(run, uid):
    path = run / "physical_observation.json"
    if not path.exists():
        return None
    value = _json(path)
    if value.get("run_uid") != uid or value.get("support_mode") not in {"supported", "suspended"}:
        raise ValueError("Observation needs the matching run_uid and observed support mode")
    if not isinstance(value.get("source"), str) or not value["source"].strip():
        raise ValueError("Observation needs an independent video or observer reference")
    for key in ("held", "dropped", "moved", "actually_released", "landing_correct"):
        if value.get(key) is not None and type(value[key]) is not bool:
            raise ValueError(f"Invalid observation {key}")
    if value.get("held") is True and value.get("dropped") is True:
        raise ValueError("Held throughout and dropped are inconsistent")
    for event in value.get("disturbances", []):
        start, end = event.get("start_ns"), event.get("end_ns")
        if (
            event.get("kind") not in {"underforce", "overforce", "sham"}
            or not event.get("source")
            or any(t is not None and (type(t) is not int or t < 0) for t in (start, end))
            or (start is not None and end is not None and start >= end)
            or (event.get("executed") is not None and type(event["executed"]) is not bool)
        ):
            raise ValueError("Disturbance needs a kind, source and monotonic start/end")
    return {**value, "source_file_sha256": _sha(path)}


def _observed_evaluation(rows, method, schedule):
    """Bind Owner evaluation indices to prospective intervals. Keep the first fault as the endpoint."""
    starts, directions, boundaries, edges = {}, {}, {}, []
    takeover = last = reason = None
    stage = None
    for row in rows:
        at = row.get("decision_anchor_ns")
        if type(at) is not int:
            continue
        rl = row.get("rl") or {}
        if row.get("phase") == "FAULT":
            diagnostic = row.get("rl_fault_diagnostic") or {}
            why = row.get("failure_reason") or diagnostic.get("reason")
            if why and why != "user_stop" and not diagnostic.get("operator_stop"):
                reason = why
            if last is not None:
                boundaries.setdefault(last, diagnostic.get("timestamp_ns") or at)
            break
        if row.get("communication_only"):
            continue
        name = rl.get("stage")
        if name not in _EVALUATION_SOURCES:
            if last is not None:
                boundaries.setdefault(last, at)
            continue
        index = rl.get("evaluation_index")
        if type(index) is not int or not 0 <= index < len(schedule) or row.get("phase") != "FORCE_TRACK":
            continue
        if stage is None:
            stage = name
        if stage != name or (method and name != "evaluate_" + method.replace("-", "_")):
            raise ValueError("Frozen evaluation method changed or disagrees with trial.json")
        if last is not None and (index < last or last in boundaries and index == last):
            raise ValueError("Disjoint frozen evaluations cannot share a grasp score")
        if row.get("force_target_effective_N") != schedule[index]:
            raise ValueError("Owner effective target disagrees with the registered schedule")
        if index not in starts:
            activation = rl.get("target_segment_ns")
            if type(activation) is not int or not 0 <= activation <= at:
                raise ValueError("Missing Owner target activation on the decision clock")
            starts[index] = activation
            directions[index] = rl.get("target_direction")
            if last is not None:
                boundaries.setdefault(last, activation)
        if row.get("send_status") == "submitted" and type(row.get("send_end_ns")) is int:
            correct_source = row.get("gripper_action_source") == _EVALUATION_SOURCES[name] and not row.get(
                "contact_alignment_pending"
            )
            if takeover is not None and not correct_source:
                raise ValueError("Submitted gripper action left the assigned frozen controller")
            if takeover is None and correct_source:
                takeover = row["send_end_ns"]
        if rl.get("disturbance_mark_ns") == at:
            edges.append({"at_ns": at, "active": rl.get("disturbance_active")})
        last, last_at = index, at
    if last is not None:
        boundaries.setdefault(last, last_at)
    return starts, directions, boundaries, takeover, reason, stage, edges


def _score_span(raw, config, protocol, target, direction, start, planned_end, observed_end):
    duration = (planned_end - start) / _NS
    stop = min(planned_end, observed_end)
    metrics = _force_metrics(raw, config, target, direction, start, stop, reject_long_gaps=True)
    support = metrics["raw_support_s"]
    fraction = support / duration
    in_band = (metrics["in_band_fraction"] or 0.0) * fraction
    dwell = metrics["settle_with_hold_s"]
    return {
        "end_ns": planned_end,
        "observed_end_ns": stop,
        "planned_s": duration,
        "raw_support_s": support,
        "coverage": fraction,
        "valid_native_samples": metrics["raw_valid_count"],
        "invalid_native_samples": metrics["raw_invalid_count"],
        "uncovered_s": duration - support,
        "mean_force_n": target + metrics["mean_signed_error_n"] if support else None,
        "mae_n": metrics["mean_absolute_error_n"],
        "planned_in_band_fraction": in_band if support else None,
        "first_entry_s": metrics["first_entry_s"],
        "sustained_entry_s": dwell,
        "sustained_confirmed_s": dwell + protocol.dwell_s if dwell is not None else None,
        "observed_exits_after_hold": metrics["observed_exits_after_hold"] if dwell is not None else None,
        "recovery_status": (
            "sustained"
            if dwell is not None
            else "insufficient_coverage"
            if not support or stop < planned_end or fraction < (protocol.minimum_coverage or 0)
            else "not_recovered_in_window"
        ),
        "upward_overshoot_n": metrics["directional_overshoot_n"] if direction == 1 else None,
        "downward_undershoot_n": metrics["directional_overshoot_n"] if direction == -1 else None,
        "left_absolute_peak_n": metrics["left_absolute_peak_n"],
        "right_absolute_peak_n": metrics["right_absolute_peak_n"],
        "tracking_pass": (in_band >= protocol.required_in_band_fraction and dwell is not None)
        if not protocol.descriptive_only and support and fraction >= protocol.minimum_coverage
        else None,
    }


def _windows(raw, schedule, hold, observed, protocol):
    starts, directions, boundaries, takeover, *_ = observed
    config = RewardConfig(
        error_band_n=protocol.error_band_n,
        hold_duration_s=protocol.dwell_s,
        sample_max_age_s=protocol.max_gap_s,
    )
    windows = []
    for target, group in groupby(range(len(schedule)), key=schedule.__getitem__):
        indices = list(group)
        first = indices[0]
        activated = starts.get(first)
        row = {
            "index": len(windows),
            "evaluation_indices": indices,
            "target_n": target,
            "target_activation_ns": activated,
            "start_ns": None,
            "mean_force_n": None,
            "tracking_pass": None,
            "recovery_status": "not_reached",
        }
        windows.append(row)
        if activated is None or takeover is None:
            continue
        start = max(activated, takeover)
        planned_end = activated + round(min(protocol.window_s or float("inf"), hold * len(indices)) * _NS)
        if start >= planned_end:
            continue
        end = boundaries[first]
        for idx in indices[1:]:
            if idx not in starts or starts[idx] != end:
                break
            end = boundaries[idx]
        if end <= start:
            continue
        direction = directions[first] if directions[first] in {-1, 0, 1} else 0
        row.update(start_ns=start, direction=direction)
        row.update(_score_span(raw, config, protocol, target, direction, start, planned_end, end))
        # The last sample at or before the target change is the initial observation, irrespective of direction.
        previous = raw.between(activated - round(protocol.max_gap_s * _NS), activated)
        origin = previous[-1] if previous and previous[-1].is_valid else None
        row["initial_force_source_ns"] = origin.timestamp_ns if origin else None
        row["initial_force_n"] = origin.mean_N if origin else None
        row["initial_signed_error_n"] = origin.mean_N - target if origin else None
        tail_start = max(start, planned_end - round(protocol.tail_s * _NS))
        tail = _score_span(
            raw, config, protocol, target, direction, tail_start, planned_end, max(tail_start, end)
        )
        row.update(tail_start_ns=tail_start, tail_mae_n=tail["mae_n"], tail_coverage=tail["coverage"])
    return windows, config


def _score_disturbances(plan, observation, windows, observed, raw, config, protocol):
    starts, _, boundaries, *_ = observed
    actual = (observation or {}).get("disturbances", [])
    scored = []
    used = set()
    for item in plan:
        kind, event_id = item["kind"], item.get("event_id")
        index = item["evaluation_index"]
        row = {"plan": item, "event": None, "recovery_status": "no_observed_event", "recovery_pass": None}
        scored.append(row)
        candidates = [
            j
            for j, e in enumerate(actual)
            if j not in used
            and (
                event_id
                and e.get("event_id") == event_id
                or not e.get("event_id")
                and e["kind"] == kind
                and sum(p["kind"] == kind for p in plan) == 1
            )
        ]
        if len(candidates) != 1:
            if candidates:
                row["recovery_status"] = "ambiguous_observation"
            elif index not in starts:
                row["recovery_status"] = "planned_stage_not_reached"
            continue
        j = candidates[0]
        used.add(j)
        event = actual[j]
        row["event"] = event
        if event.get("executed") is False:
            row["recovery_status"] = "not_administered"
            continue
        if event.get("start_ns") is None or event.get("end_ns") is None:
            row["recovery_status"] = "missing_event_time"
            continue
        w = next(w for w in windows if index in w["evaluation_indices"])
        if (
            event["kind"] != kind
            or index not in starts
            or w["start_ns"] is None
            or not max(starts[index], w["start_ns"])
            <= event["start_ns"]
            < event["end_ns"]
            <= min(boundaries[index], w["observed_end_ns"])
        ):
            row["recovery_status"] = "outside_planned_stage"
            continue
        row["start_vs_cue_s"] = (event["start_ns"] - starts[index]) / _NS - item["cue_start_s"]
        row["end_vs_cue_s"] = (event["end_ns"] - starts[index]) / _NS - item["cue_end_s"]
        start = event["end_ns"]
        planned_end = start + round(item["recovery_window_s"] * _NS)
        next_events = [
            e["start_ns"]
            for e in actual
            if e.get("executed") is not False and e.get("start_ns") is not None and e["start_ns"] >= start
        ]
        stop = min([planned_end, w["observed_end_ns"], *next_events])
        if stop <= start:
            row["recovery_status"] = "no_recovery_exposure"
            continue
        metrics = _score_span(raw, config, protocol, w["target_n"], 0, start, planned_end, stop)
        values = [p.mean_N for p in raw.between(event["start_ns"], start) if p.is_valid]
        row.update(window_index=w["index"], **metrics)
        row.update(during_min_n=min(values, default=None), during_max_n=max(values, default=None))
        if kind == "sham":
            departure = None
        elif values:
            departure = (
                min(values) < w["target_n"] - protocol.error_band_n
                if kind == "underforce"
                else max(values) > w["target_n"] + protocol.error_band_n
            )
        else:
            departure = None
        row["directional_departure_observed"] = departure
        if kind != "sham" and departure is not True:
            row["recovery_status"] = "directional_excursion_unverified"
        elif metrics["sustained_confirmed_s"] is not None:
            row["recovery_pass"] = True
        elif metrics["recovery_status"] == "not_recovered_in_window":
            row["recovery_pass"] = False
    for j, event in enumerate(actual):
        if j not in used:
            scored.append(
                {
                    "plan": None,
                    "event": event,
                    "recovery_status": "unplanned_observation",
                    "recovery_pass": None,
                }
            )
    return scored


def _attempt(path, protocol, protocol_sha256=None):
    trace = path if (path / MANIFEST_FILE).exists() else path / "trace"
    if not (trace / MANIFEST_FILE).exists() and (path / "stream" / MANIFEST_FILE).exists():
        trace = path / "stream"
    run = trace.parent
    receipt_path = run / "run_receipt.json"
    receipt = _json(receipt_path) if receipt_path.exists() else {}
    trial_path = run / "trial.json"
    trial = _json(trial_path) if trial_path.exists() else {}
    result = {
        "run_root": str(run),
        "run_uid": None,
        "method": trial.get("method"),
        "backend": None,
        "outcome": receipt.get("outcome"),
        "source_files": {},
        "physical_control_pass": None,
        "protective_abort": None,
        "observation": None,
        "windows": [],
        "errors": [],
    }
    locked_score = trial.get("pilot_input_sha256", {}).get("scoring_protocol")
    protocol_mismatch = locked_score is not None and locked_score != protocol_sha256
    if protocol_mismatch:
        result["errors"].append(f"The scoring protocol differs from the trial lock {locked_score}")
    if receipt.get("outcome") in {
        "failed",
        "operator_abort",
        "planned_truncation",
        "window_ended_incomplete",
    }:
        result["physical_control_pass"] = False
    if not (trace / MANIFEST_FILE).is_file():
        result["errors"].append("missing_trace")
        result["run_uid"] = (receipt.get("run") or {}).get("run_uid")
        result["outcome"] = result["outcome"] or "unscorable"
        targets = (trial.get("trial") or {}).get("targets_N", [])
        for target, indices in groupby(range(len(targets)), key=targets.__getitem__):
            result["windows"].append(
                {
                    "index": len(result["windows"]),
                    "target_n": target,
                    "evaluation_indices": list(indices),
                    "start_ns": None,
                    "mean_force_n": None,
                    "tracking_pass": None,
                    "recovery_status": "missing_trace",
                }
            )
        result["disturbance_recoveries"] = [
            {"plan": item, "event": None, "recovery_status": "missing_trace", "recovery_pass": None}
            for item in trial.get("disturbance_plan", [])
        ]
        return result
    m = _json(trace / MANIFEST_FILE)
    if m.get("schema") != SCHEMA or m.get("clock") != "host.perf_counter_ns" or not m.get("run_uid"):
        raise ValueError("Unsupported BenchTrace schema, clock or run identity")
    uid, meta = m["run_uid"], m["metadata"]
    result.update(run_uid=uid, backend=meta.get("backend"), trace_complete=m.get("complete") is True)
    result["support_setup"] = (trial.get("trial") or {}).get("support")
    result["source_files"] = {"manifest_sha256": _sha(trace / MANIFEST_FILE), **m["files"]}
    if trial_path.exists():
        result["source_files"]["trial_sha256"] = _sha(trial_path)
    if receipt_path.exists():
        result["source_files"]["run_receipt_sha256"] = _sha(receipt_path)
    if receipt and (receipt.get("run") or {}).get("run_uid") not in {None, uid}:
        raise ValueError("Run receipt and trace identity disagree")
    params = meta["rl_config"]["session"]
    schedule = params["evaluation_targets_N"] * params["evaluation_rounds"]
    if not schedule or not all(_finite(target) for target in schedule):
        raise ValueError("Missing effective evaluation targets")
    raw = _Raw(_read_rows(trace, RAW_FILE, m, result["errors"]), meta)
    rows = _read_rows(trace, CONTROL_FILE, m, result["errors"])
    # Exhaust the reader even after an early terminal event so every file checksum is verified.
    observed = _observed_evaluation(rows, trial.get("method"), schedule)
    for _ in rows:
        pass
    starts, _, _, takeover, reason, stage, edges = observed
    if raw.rejected:
        result["errors"].append(f"{raw.rejected} native rows missing a source clock or sequence")
    result.update(
        method=trial.get("method") or (stage or "").removeprefix("evaluate_") or None,
        first_submission_end_ns=takeover,
        protective_abort=bool(reason),
        abort_reason=reason,
        recorded_disturbance_edges=edges,
    )
    result["windows"], config = _windows(raw, schedule, params["evaluation_hold_s"], observed, protocol)
    if result["errors"]:
        for window in result["windows"]:
            window["tracking_pass"] = None
    if not result["outcome"]:
        if reason:
            result["outcome"] = "protective_abort"
        elif m.get("complete") and len(starts) == len(schedule):
            # Historic runners did not have the Stage 10 completion flag.
            expected_end = starts[len(schedule) - 1] + round(params["evaluation_hold_s"] * _NS)
            result["outcome"] = (
                "frozen_sequence_completed"
                if observed[2][len(schedule) - 1] >= expected_end
                else "incomplete"
            )
        else:
            result["outcome"] = "incomplete"
    flags = [w["tracking_pass"] for w in result["windows"]]
    if reason or result["outcome"] != "frozen_sequence_completed":
        result["physical_control_pass"] = False
    elif not result["errors"] and m.get("complete"):
        result["physical_control_pass"] = False if False in flags else (None if None in flags else True)
    try:
        observation = _observation(run, uid)
    except (KeyError, TypeError, ValueError) as exc:
        observation = None
        result["errors"].append(f"Independent field observation unusable: {exc}")
    result["observation"] = observation
    plan = trial.get("disturbance_plan", [])
    result["disturbance_recoveries"] = _score_disturbances(
        plan, observation, result["windows"], observed, raw, config, protocol
    )
    if protocol_mismatch:
        for recovery in result["disturbance_recoveries"]:
            recovery["recovery_pass"] = None
    result["all_target_windows_pass"] = result["physical_control_pass"]
    if plan and result["physical_control_pass"] is not False:
        passes = [
            result["physical_control_pass"],
            *(d["recovery_pass"] for d in result["disturbance_recoveries"] if d["plan"]),
        ]
        result["physical_control_pass"] = False if False in passes else (None if None in passes else True)
    return result


def export_pilot_scores(roots, output, protocol_path):
    """Write one denominator-preserving row per distinct attempted regrasp."""
    protocol_bytes = Path(protocol_path).read_bytes()
    payload = json.loads(protocol_bytes.decode("utf-8-sig"))
    protocol_sha256 = hashlib.sha256(protocol_bytes).hexdigest()
    protocol = PilotProtocol(**payload)
    output = Path(output).resolve()
    paths = [Path(root).resolve() for root in roots]
    if not paths or any(output.is_relative_to(path) for path in paths):
        raise ValueError("Choose an output directory outside all input roots")
    if not all(path.is_dir() for path in paths):
        raise ValueError("Provide an existing directory per attempted grasp")
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate grasp directory")
    attempts = []
    for path in paths:
        try:
            attempt = _attempt(path, protocol, protocol_sha256)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            attempt = {
                "run_root": str(path),
                "run_uid": None,
                "windows": [],
                "errors": [str(exc)],
                "method": None,
                "backend": None,
                "observation": None,
                "protective_abort": None,
                "outcome": "unscorable",
                "physical_control_pass": None,
            }
        attempts.append(attempt)
    ids = [a["run_uid"] for a in attempts if a["run_uid"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate run_uid would count one regrasp twice")
    report = {
        "schema": "b601.first_round_physical/1",
        "protocol": payload,
        "protocol_sha256": protocol_sha256,
        "attempts": attempts,
        "attempt_count": len(attempts),
        "outcomes": dict(Counter(a["outcome"] or "missing_outcome" for a in attempts)),
        "control_passed": sum(a["physical_control_pass"] is True for a in attempts),
        "control_failed": sum(a["physical_control_pass"] is False for a in attempts),
        "control_unknown": sum(a["physical_control_pass"] is None for a in attempts),
        "protective_aborts": sum(a["protective_abort"] is True for a in attempts),
    }
    report["holding_by_support"] = {}
    for mode in ("supported", "suspended"):
        annotated = [
            a["observation"] for a in attempts if (a.get("observation") or {}).get("support_mode") == mode
        ]
        report["holding_by_support"][mode] = {
            "observed_attempts": len(annotated),
            "held": sum(o.get("held") is True for o in annotated),
            "failed_to_hold": sum(o.get("held") is False or o.get("dropped") is True for o in annotated),
            "unknown": sum(o.get("held") is None and o.get("dropped") is not True for o in annotated),
        }
    report["without_independent_observation"] = sum(a.get("observation") is None for a in attempts)
    output.mkdir(parents=True, exist_ok=False)
    (output / "pilot_scores.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
