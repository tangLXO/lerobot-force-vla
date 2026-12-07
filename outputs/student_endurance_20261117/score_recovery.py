"""Score independently marked disturbances from a saved Student run."""

import argparse
import json
from itertools import pairwise
from pathlib import Path
from statistics import mean, median

from lerobot.force_control.trace import validate_trace

SECOND = 1_000_000_000
TARGET_N = 5.0
BAND_N = 0.5


def _read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _in_band(sample):
    return abs(mean(sample[1:]) - TARGET_N) <= BAND_N


def _covered(samples, start, stop, max_gap):
    times = [start, *(sample[0] for sample in samples), stop]
    return all(0 <= right - left <= max_gap for left, right in pairwise(times))


def score_event(samples, event, stop, max_gap):
    """Measure the force response, independent of object retention."""
    onset, release = event["onset_ns"], event["release_ns"]
    uncertainty = event["release_uncertainty_ns"]
    baseline_start = onset - SECOND
    after_release = release + uncertainty
    deadline = release + 3 * SECOND
    required_end = deadline + SECOND + uncertainty + max_gap
    observation_end = min(stop, required_end)
    baseline = [sample for sample in samples if baseline_start <= sample[0] < onset]
    disturbed = [sample for sample in samples if onset <= sample[0] <= observation_end]
    report = {**event}
    if baseline:
        report["baseline_mean_N"] = mean(mean(sample[1:]) for sample in baseline)
    if disturbed:
        report["peak_left_N"] = max(sample[1] for sample in disturbed)
        report["peak_right_N"] = max(sample[2] for sample in disturbed)
        report["peak_mean_N"] = max(mean(sample[1:]) for sample in disturbed)
        report["max_abs_target_error_N"] = max(abs(mean(sample[1:]) - TARGET_N) for sample in disturbed)
    if not baseline or not _covered(baseline, baseline_start, onset, max_gap):
        return {**report, "status": "insufficient_baseline_samples"}
    if not all(map(_in_band, baseline)):
        return {**report, "status": "baseline_out_of_band"}
    if observation_end < after_release or not _covered(disturbed, onset, observation_end, max_gap):
        return {**report, "status": "insufficient_event_samples"}
    if all(map(_in_band, disturbed)):
        return {**report, "status": "no_band_excursion"}

    stable_start = None
    for sample in disturbed:
        time = sample[0]
        if time < after_release:
            continue
        if not _in_band(sample):
            stable_start = None
            continue
        if stable_start is None:
            stable_start = time
        if time - stable_start >= SECOND:
            worst_case = stable_start - release + uncertainty
            status = "pass" if worst_case <= 3 * SECOND else "deadline_uncertain"
            return {
                **report,
                "status": status,
                "in_band_start_ns": stable_start,
                "dwell_confirmed_ns": time,
                "start_after_mark_s": (stable_start - release) / SECOND,
                "upper_bound_s": worst_case / SECOND,
            }
    status = "not_recovered_within_window" if observation_end == required_end else "truncated"
    return {**report, "status": status}


def assess_retention(result, event_rows, onset):
    """Require independent retention evidence and report measured jaw movement."""
    baseline = [
        row["q_measured_deg"] for row in event_rows if row["tick_start_ns"] < onset and row["feedback_valid"]
    ]
    measured = [row for row in event_rows if row["tick_start_ns"] >= onset and row["feedback_valid"]]
    result["force_status"] = result["status"]
    if baseline and measured:
        reference = median(baseline)
        result["baseline_q_measured_deg"] = reference
        result["max_measured_closure_from_baseline_deg"] = max(
            row["close_sign"] * (row["q_measured_deg"] - reference) for row in measured
        )
    if result.get("retention") == "lost":
        result["status"] = "object_lost"
    elif not event_rows or any(
        row["gripper_action_source"] != "student" or row["send_status"] != "submitted" for row in event_rows
    ):
        result["status"] = "student_interrupted"
    elif result["status"] == "pass":
        if result.get("retention") != "retained" or not result.get("retention_evidence", "").strip():
            result["status"] = "retention_unverified"
        elif not baseline or not measured:
            result["status"] = "position_unverified"
    return result


def main():
    """Read the saved native trace and emit an event report without modifying it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream", type=Path)
    parser.add_argument("events", type=Path)
    args = parser.parse_args()
    stream = args.stream
    manifest = json.loads((stream / "manifest.json").read_text(encoding="utf-8"))
    markers = json.loads(args.events.read_text(encoding="utf-8"))
    events = markers["events"]
    valid = validate_trace(stream)
    if not valid["valid"]:
        parser.error(f"Native trace is incomplete or invalid: {valid['errors']}")
    if markers["run_uid"] != manifest["run_uid"] or markers["clock"] != manifest["clock"] or len(events) != 3:
        parser.error("Expected three events for this native run UID and clock")
    last_release = 0
    for event in events:
        onset, release, uncertainty = (
            event[key] for key in ("onset_ns", "release_ns", "release_uncertainty_ns")
        )
        if (
            not all(type(value) is int for value in (onset, release, uncertainty))
            or onset <= last_release
            or uncertainty < 0
            or onset >= release - uncertainty
            or not event["evidence"].strip()
        ):
            parser.error("Expected ordered onset/release timestamps and independent evidence")
        if event.get("retention", "unknown") not in ("retained", "lost", "unknown") or (
            "retention_evidence" in event and not isinstance(event["retention_evidence"], str)
        ):
            parser.error("Expected retained, lost or unknown retention and a text evidence reference")
        last_release = release + uncertainty

    metadata = manifest["metadata"]
    safety = metadata["config"]["safety"]
    profile = json.loads((Path(__file__).resolve().parents[2] / "b601_student_default.json").read_bytes())
    control = _read_rows(stream / "control.jsonl")
    submitted = [row for row in control if row["send_status"] == "submitted"]
    transport = metadata["config"]["b601"]["control"]
    if (
        not submitted
        or safety["max_run_time_s"] != 60
        or metadata["student_checkpoint"]["sha256"] != profile["sha256"]
        or metadata.get("student_forward_backend") != "isolated_cpu_process_v1"
        or transport["command_feedback_mode"] != "cached"
        or transport["command_tx_gap_us"] != 120
        or any(row["force_target_effective_N"] != TARGET_N for row in submitted)
    ):
        parser.error("Expected the pinned Student model, fixed 5 N, 60 s limit and cached/120 us")
    raw = _read_rows(stream / "raw_force.jsonl")
    samples = [
        (row["timestamp_ns"], row["values"]["left.normal_force"], row["values"]["right.normal_force"])
        for row in raw
        if row["is_valid"]
    ]
    stop = submitted[-1]["send_end_ns"]
    results = []
    for index, event in enumerate(events):
        end = min(events[index + 1]["onset_ns"], stop) if index + 1 < len(events) else stop
        result = score_event(samples, event, end, int(safety["force_max_age_ms"] * 1e6))
        end = result.get("dwell_confirmed_ns", min(end, event["release_ns"] + 4 * SECOND))
        event_rows = [row for row in control if event["onset_ns"] - SECOND <= row["tick_start_ns"] <= end]
        results.append(assess_retention(result, event_rows, event["onset_ns"]))
    faults = [row["failure_reason"] for row in control if row.get("failure_reason")]
    duration = (control[-1]["tick_start_ns"] - submitted[0]["tick_start_ns"]) / SECOND
    print(
        json.dumps(
            {
                "run_uid": manifest["run_uid"],
                "control_span_s": duration,
                "faults": faults,
                "transport_closed": metadata.get("shutdown_evidence", {}).get("transport_closed"),
                "events": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
