"""Compare recorded timestamps to the Owner's command-age limit for an unrefreshed 50-step plan."""

import json
from pathlib import Path

import numpy as np

from replay_execution import held_annotations, load_recording


def main():
    results = {}
    for annotation in held_annotations():
        meta, frames, controls = load_recording(annotation)
        runtime = meta["provenance"]["run_config"]["runtime"]
        ttl = int(runtime["command_ttl_ms"] * 1e6)
        anchors = np.array([f["decision_anchor_ns"] for f in frames], dtype=np.int64)
        starts = np.array([c["send_start_ns"] for c in controls], dtype=np.int64)
        observations = anchors[(np.arange(len(frames)) // 50) * 50]
        maximum_human_age = max(
            c["decision_anchor_ns"] - c["arm_command_timestamp_ns"] for c in controls
        )
        info = {
            "policy_bridge_default_ttl_ms": ttl / 1e6,
            "recorded_leader_ttl_ms": sorted(
                {c["arm_command_ttl_ns"] / 1e6 for c in controls}
            ),
            "actual_maximum_leader_age_ms_at_decision": maximum_human_age / 1e6,
        }
        for name, instants in (
            ("decision", anchors),
            ("logged_send_start_proxy", starts),
        ):
            ages = instants - observations
            first = int(np.flatnonzero(ages[:50] > ttl)[0])
            counts = [
                int((ages[i : i + 50] <= ttl).sum())
                for i in range(0, len(frames) - 49, 50)
            ]
            info[name] = {
                "first_expired_offset_in_initial_chunk": first,
                "age_ms": float(ages[first] / 1e6),
                "admissible_slots_per_full_chunk_min": min(counts),
                "admissible_slots_per_full_chunk_max": max(counts),
            }
        results[annotation["run"]] = info
    path = Path(__file__).with_name("freshness.json")
    path.write_text(
        json.dumps(
            {
                "assumption": "Use the decision time as originating observation time; a single plan supplies 50 consecutive slots, no fresh plan arrives, no added network/inference delay. Logged send start is a proxy for the immediately preceding freshness check.",
                "episodes": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(results)


if __name__ == "__main__":
    main()
