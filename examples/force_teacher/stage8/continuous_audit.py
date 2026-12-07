"""Read a completed continuous run and verify its timing evidence without contacting a service."""

import argparse
import json
from pathlib import Path

import numpy as np

from lerobot.force_control.async_plan import PERIOD_NS

from ..stage7.school_probe import percentiles


def audit(folder):
    index = json.loads((folder / "summary.json").read_bytes())
    timings = {"source_to_poll_ms": [], "rpc_ms": [], "forward_ms": [], "loop_ms": []}
    totals = {
        "requests": 0,
        "received_in_clip": 0,
        "nominal_slots": 0,
        "selected": 0,
        "submitted": 0,
        "after_stop_selected": 0,
        "shadow": 0,
        "shadow_fully_inside_rpc": 0,
        "eligible_direct_200ms": 0,
    }
    deadline_unknown = []
    late_submissions = []
    for summary in index["passes"]:
        name = f"{summary['method']}_{summary['repeat']}"
        run = json.loads((folder / f"{name}.json").read_bytes())
        if run["summary"] != summary:
            raise ValueError(f"Summary differs for {name}")
        ticks = run["ticks"]
        returned = [event for event in run["events"] if "packet" in event]
        events = [event for event in returned if not event["after_clip"]]
        # Older successful runs saved every returned prediction in arrival order. New receipts also
        # describe rejected malformed packets with a null index and no corresponding numeric array.
        stored = [e for e in returned if "array_index" not in e or e["array_index"] is not None]
        if any("array_index" in e and e["array_index"] != i for i, e in enumerate(stored)):
            raise ValueError(f"Inconsistent prediction array index in {name}")
        with np.load(folder / f"{name}.npz", allow_pickle=False) as packet:
            arm = packet["arm_deg"]
            expected = arm.shape == (len(stored), 50, 6) if stored else arm.size == 0
            if not expected or not np.isfinite(arm).all():
                raise ValueError(f"Incomplete canonical six-axis predictions in {name}")
        active_rpcs = []
        timely = 0
        for event in events:
            age_ns = event["consumed_ns"] - event["source_ns"]
            if not event["source_ns"] <= event["received_ns"] <= event["consumed_ns"]:
                raise ValueError(f"Receipt outside the local clock in {name}")
            if abs(age_ns - round(event["age_ms"] * 1e6)) > 1:
                raise ValueError(f"Inconsistent observation age in {name}")
            timely += age_ns <= 200_000_000
            timings["source_to_poll_ms"].append(age_ns / 1e6)
            for clock in ("rpc_ms", "forward_ms"):
                timings[clock].append(event[clock])
            active_rpcs.append((event["received_ns"] - round(event["rpc_ms"] * 1e6), event["received_ns"]))
        totals["eligible_direct_200ms"] += timely
        totals["requests"] += summary["dispatched"]
        totals["received_in_clip"] += len(events)
        totals["nominal_slots"] += summary["scheduled"]
        stop = summary["first_safety_stop"]
        for tick in ticks:
            start, end = tick["start_ns"], tick["end_ns"]
            timings["loop_ms"].append((end - start) / 1e6)
            if tick["selected_slot"]:
                totals["selected"] += 1
                after_stop = stop and (
                    (stop.get("slot") is not None and tick["slot"] >= stop["slot"])
                    or (stop.get("consumed_ns") is not None and start >= stop["consumed_ns"])
                )
                if after_stop:
                    if tick["submitted"]:
                        raise ValueError(f"Ordinary submission after a recorded stop in {name}")
                    totals["after_stop_selected"] += 1
            if tick["submitted"]:
                totals["submitted"] += 1
                if not tick["selected_slot"]:
                    raise ValueError(f"Submission outside an admitted slot in {name}")
                scheduled = start - round(tick["wake_ms"] * 1e6)
                if "scheduled_ns" in tick and tick["scheduled_ns"] != scheduled:
                    raise ValueError(f"Inconsistent local schedule in {name}")
                deadline = scheduled + PERIOD_NS
                submitted_at = tick.get("submit_ns")
                if submitted_at is not None:
                    if not start <= submitted_at <= end:
                        raise ValueError(f"Submission clock outside its tick in {name}")
                    remote_slot = tick.get("candidate_slot_start_ns")
                    if remote_slot is None or not remote_slot <= submitted_at < remote_slot + PERIOD_NS:
                        raise ValueError(f"Submission outside the source plan slot in {name}")
                    if submitted_at >= deadline:
                        late_submissions.append({"run": name, "slot": tick["slot"]})
                elif "submit_ns" in tick:
                    raise ValueError(f"Missing recorded submission clock in {name}")
                elif end >= deadline:
                    deadline_unknown.append(
                        {
                            "run": name,
                            "slot": tick["slot"],
                            "whole_tick_end_minus_deadline_ms": (end - deadline) / 1e6,
                        }
                    )
            if tick["shadow_delta_deg"] is not None:
                totals["shadow"] += 1
                totals["shadow_fully_inside_rpc"] += any(a <= start and end <= b for a, b in active_rpcs)
    return {
        "run_uid": index["run_uid"],
        "frames": index["frames"],
        **totals,
        "latency_percentiles": {k: percentiles(v) for k, v in timings.items()},
        "local_deadline_unknown_for_submission": deadline_unknown,
        "known_late_submissions": late_submissions,
        "submissions_provably_before_local_deadline": totals["submitted"]
        - len(deadline_unknown)
        - len(late_submissions),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("live", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.live)
    if args.output.resolve().parent == args.live.resolve():
        parser.error("Write the audit outside the original live receipt directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
