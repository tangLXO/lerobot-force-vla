"""Record operator intent on the capture workstation, or align an existing marker log."""

import argparse
import bisect
import json
import platform
import time
from pathlib import Path

from collection_labels import require

EVENTS = {"grant", "deny", "revoke", "switch", "disturbance", "intervention"}


def align(events, frames, session_id, trial_id, capture_host):
    """Assign a marker to the first source observation at or after its actual time."""
    anchors = [r["decision_anchor_ns"] for r in frames]
    require(
        anchors and all(b > a for a, b in zip(anchors, anchors[1:], strict=False)), "Invalid frame anchors"
    )
    previous = -1
    output = []
    for event in events:
        require(
            (event["session_id"], event["trial_id"]) == (session_id, trial_id),
            "Marker belongs to another trial",
        )
        require(event["host"] == capture_host, "Clock belongs to another workstation")
        t = event["marker_ns"]
        require(
            type(t) is int and t >= previous and event["clock"] == "capture_host_perf_counter_ns",
            "Wrong marker time or clock domain",
        )
        previous = t
        index = bisect.bisect_left(anchors, t)
        inside = anchors[0] <= t <= anchors[-1]
        output.append(
            {
                **event,
                "first_eligible_frame": index if inside else None,
                "marker_inside_recording": inside,
                "first_frame_lag_ns": anchors[index] - t if inside else None,
            }
        )
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("mark", "align"))
    p.add_argument("--session", required=True)
    p.add_argument("--trial", required=True)
    p.add_argument("--markers", type=Path, required=True)
    p.add_argument("--frames", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--capture-host")
    args = p.parse_args()
    if args.mode == "mark":
        args.markers.parent.mkdir(parents=True, exist_ok=True)
        with args.markers.open("x", encoding="utf8") as fp:
            print("event object-instance grasp-id task-version    (blank line finishes)", flush=True)
            while True:
                try:
                    line = input()
                except EOFError:
                    break
                t = time.perf_counter_ns()
                if not line.strip():
                    break
                parts = line.split()
                if (
                    len(parts) != 4
                    or parts[0] not in EVENTS
                    or not parts[3].isascii()
                    or not parts[3].isdigit()
                ):
                    print(
                        f"Expected one of {sorted(EVENTS)}, object, grasp ID and integer task version",
                        flush=True,
                    )
                    continue
                record = {
                    "schema": "b601_operator_marker_v1",
                    "event": parts[0],
                    "object": parts[1],
                    "grasp_id": parts[2],
                    "task_version": int(parts[3]),
                    "marker_ns": t,
                    "host": platform.node(),
                    "clock": "capture_host_perf_counter_ns",
                    "session_id": args.session,
                    "trial_id": args.trial,
                }
                fp.write(json.dumps(record, ensure_ascii=False) + "\n")
                fp.flush()
                print(f"marked {parts[0]} {t}", flush=True)
    else:
        if not args.frames or not args.output or not args.capture_host:
            p.error("align requires --frames, --output and --capture-host from the collection session")
        with args.frames.open("rb") as frame_file, args.markers.open("rb") as marker_file:
            result = align(
                list(map(json.loads, marker_file)),
                list(map(json.loads, frame_file)),
                args.session,
                args.trial,
                args.capture_host,
            )
        with args.output.open("x", encoding="utf8") as fp:
            json.dump(result, fp, ensure_ascii=False, indent=2)
            fp.write("\n")


if __name__ == "__main__":
    main()
