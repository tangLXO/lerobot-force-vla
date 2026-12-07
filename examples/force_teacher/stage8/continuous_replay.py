"""Complete-episode replay of measured action packets and a dense-source control using the same scheduler."""

import argparse
import hashlib
import heapq
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lerobot.force_control.async_plan import (
    PERIOD_NS,
    ArmReply,
    AsyncExecution,
    Attempt,
    Decision,
    Observation,
)
from lerobot.force_control.local_arm_plan import ArmFeedback, LocalArmTracker

from ..stage7.coordination import CoordinationLimits
from ..stage7.school_probe import CORPUS, ROOT, percentiles
from .continuous import VALID_PLAN_RESULTS, ContinuousChunks, commit_local_arm

OLD = ROOT / "outputs/b601_stage7_engineering"
OUT = ROOT / "outputs/b601_stage8_engineering/continuous"
UIDS = ("7816e7b8", "9d6d8602")


@dataclass(frozen=True)
class Archived:
    frame: int
    source_ns: int
    anchor: tuple
    absolute: tuple
    latency: int
    grant: bool | None = None


def episode(uid, corpus=CORPUS):
    index = json.loads((ROOT / "outputs/model_development_20261126/teacher_pilot_index.json").read_bytes())
    (entry,) = [e for e in index["episodes"] if e["run_uid"].startswith(uid)]
    path = corpus / Path(entry["root"]).relative_to("outputs")
    frames = [
        json.loads(line)
        for line in (path / "teacher" / entry["episode_uid"] / "frames.jsonl").read_bytes().splitlines()
    ]
    config = json.loads((path / entry["manifest"]).read_bytes())["provenance"]["run_config"]
    return entry, frames, CoordinationLimits.from_run_config(config)


def measured_packets(uid, frames):
    base = ROOT / "outputs/b601_system_stage4/network_boundary/unified/normal" / uid
    packets = []
    for q in json.loads((base / "requests.json").read_bytes()):
        raw = (base / q["reply_file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != q["reply_sha256"]:
            raise ValueError("Archived school reply digest differs")
        r = json.loads(raw)
        frame = frames[q["frame"]]
        np.testing.assert_array_equal(
            np.array(frame["state_deg"][:6], dtype=np.float32), r["source_joints_deg"]
        )
        if q["recorded_source_ns"] != frame["decision_anchor_ns"] or r["source_ns"] != q["source_ns"]:
            raise ValueError("Retimed source in archived RPC")
        packets.append(
            Archived(
                q["frame"],
                frame["decision_anchor_ns"],
                tuple(r["source_joints_deg"]),
                tuple(map(tuple, r["absolute_arm_deg"])),
                q["decoded_ns"] - q["source_ns"],
                r["grasp_authorization_probability"] >= 0.5,
            )
        )
    return packets


def dense_control(frames):
    """Simulated smooth absolute six-axis planner with the recorded A6 response delays."""
    receipts = json.loads((OLD / "deployment/school_a6.json").read_bytes())["samples"][1:]
    base = frames[0]["decision_anchor_ns"]
    home = np.array([0.0, -60.0, -75.0, 0.0, 0.0, 0.0])
    motion = np.array([4.0, -3.0, 3.0, 1.0, 1.0, 1.0])
    packets = []
    for i, f in enumerate(frames):
        age = (f["decision_anchor_ns"] - base) / 1e9
        anchor = home + motion * math.sin(age)
        angles = home + np.sin(age + np.arange(50)[:, None] * 0.02) * motion
        r = receipts[i % len(receipts)]
        packets.append(
            Archived(
                i,
                f["decision_anchor_ns"],
                tuple(anchor),
                tuple(map(tuple, angles)),
                r["received_ns"] - r["source_ns"],
                True,
            )
        )
    return packets


def feedback_for(frame, offset, limits, synthetic=None):
    if synthetic is not None:
        stamp = frame["decision_anchor_ns"] + offset
        return ArmFeedback(synthetic, (stamp,) * 6, (frame["frame_index"],) * 6)
    by_name = {v["name"]: v for v in frame["joint_feedback"]}
    joints = [by_name[p["name"]] for p in limits.arm_profiles]
    return ArmFeedback(
        tuple(j["position_deg"] for j in joints),
        tuple(j["receive_timestamp_ns"] + offset for j in joints),
        tuple(j["receive_sequence"] for j in joints),
        all(j["is_valid"] for j in joints),
    )


def run_trace(entry, frames, limits, packets, method, fixture):
    timestamps = [f["decision_anchor_ns"] for f in frames]
    scope = Attempt(entry["task"], 1, entry["episode_uid"], 1, entry["object_id"])
    queue = AsyncExecution(scope, grant_age_ns=limits.command_ttl_ns, release_age_ns=limits.command_ttl_ns)
    tracker = LocalArmTracker(
        queue,
        limits.arm_profiles,
        feedback_age_ns=round(limits.safety.joint_feedback_max_age_ms * 1e6),
        decision_age_ns=round(limits.safety.decision_max_age_ms * 1e6),
        ttl_ns=limits.command_ttl_ns,
    )
    scheduler = ContinuousChunks(method, scope)
    heap, switches, outcomes, ticks, requests = [], [], [], [], []
    frame = source_index = seq = 0
    first_stop = None
    received_end = 0
    dense_delays = (
        [
            r["received_ns"] - r["source_ns"]
            for r in json.loads((OLD / "deployment/school_a6.json").read_bytes())["samples"][1:]
        ]
        if fixture == "dense_simulation"
        else None
    )
    started = False
    last_sent = None
    start = timestamps[0] + 5_000_000
    for tick, now in enumerate(range(start, timestamps[-1] + 5_000_001, PERIOD_NS)):
        while frame + 1 < len(timestamps) and timestamps[frame + 1] <= now:
            frame += 1
        fb = feedback_for(
            frames[frame], 0, limits, packets[frame].anchor if fixture == "dense_simulation" else None
        )
        while heap and heap[0][0] <= now:
            due, number, source, packet = heapq.heappop(heap)
            result = scheduler.delivery(
                ArmReply(scope, number, source.captured_ns, "absolute", packet.absolute),
                now,
                request_source=source,
            )
            if result == "staged":
                received_end = max(received_end, source.captured_ns + len(packet.absolute) * PERIOD_NS)
            permit = (
                queue.offer_decision(Decision(scope, number, "grasp", packet.grant), now)
                if result in VALID_PLAN_RESULTS and packet.grant is not None
                else None
            )
            outcomes.append(
                {
                    "sequence": number,
                    "source_ns": source.captured_ns,
                    "modeled_arrival_ns": due,
                    "consumed_ns": now,
                    "age_ms": (now - source.captured_ns) / 1e6,
                    "packet": result,
                    "permission": permit,
                }
            )
        next_source = None
        while source_index < len(packets) and packets[source_index].source_ns <= now:
            next_source = packets[source_index]
            source_index += 1
        if next_source is not None and scheduler.wants_observation(now):
            source = Observation(scope, seq, next_source.source_ns, next_source.anchor)
            scheduler.sent(source, now)
            queue.observe(source, now)
            delay = dense_delays[seq % len(dense_delays)] if dense_delays is not None else next_source.latency
            if type(delay) is not int or delay < 0:
                raise ValueError("Expected a causal source-to-receipt interval in integer nanoseconds")
            # The recorded delay starts at the original observation. A delayed local dispatch can only
            # move already-due delivery to dispatch itself; adding the full delay again counts it twice.
            arrival = max(now, source.captured_ns + delay)
            heapq.heappush(heap, (arrival, seq, source, next_source))
            requests.append(
                {
                    "sequence": seq,
                    "frame": next_source.frame,
                    "issued_ns": now,
                    "source_ns": source.captured_ns,
                    "source_to_receipt_ns": delay,
                    "modeled_arrival_ns": arrival,
                }
            )
            seq += 1
        changed, jump = scheduler.advance(now, fb, tracker, queue.offer_arm)
        if changed == "installed":
            switches.append({"tick": tick, "overlap_jump_deg": jump})
        valid = scheduler.active is not None and scheduler.active.slot(now) is not None
        if valid:
            started = True
        cmd, status = tracker.propose(now, fb)
        submitted = False
        wire_jump = None
        if first_stop is None:
            if cmd is not None:
                disposition = commit_local_arm(tracker, cmd, fb, scheduled_ns=now, submit_ns=now)
                if disposition == "submitted":
                    submitted = True
                    if last_sent is not None:
                        wire_jump = max(abs(a - b) for a, b in zip(cmd.positions, last_sent, strict=True))
                    last_sent = cmd.positions
                elif started:
                    first_stop = {"tick": tick, "state": disposition, "frame": frame}
            elif started:
                first_stop = {"tick": tick, "state": status, "frame": frame}
        ticks.append(
            {
                "tick": tick,
                "source_frame": frame,
                "remaining_slot": valid,
                "raw_available": now < received_end,
                "selected": changed,
                "submitted": submitted,
                "scheduled_ns": now,
                "submit_ns": now if submitted else None,
                "candidate_source_ns": cmd.slot.source.captured_ns if cmd is not None else None,
                "candidate_slot_start_ns": cmd.slot.planned_ns if cmd is not None else None,
                "candidate_status": status,
                "wire_jump_deg": wire_jump,
            }
        )
    available = [t["remaining_slot"] for t in ticks]
    first = next((i for i, v in enumerate(available) if v), len(available))
    starvation = sum(
        not cur and prev for prev, cur in zip(available[first:], available[first + 1 :], strict=False)
    )
    raw = [t["raw_available"] for t in ticks]
    raw_first = next((i for i, x in enumerate(raw) if x), len(raw))
    duration = len(ticks) * PERIOD_NS / 1e9
    summary = {
        "method": method,
        "fixture": fixture,
        "run": entry["run_uid"],
        "ticks": len(ticks),
        "requests": len(requests),
        "installs": len(switches),
        "update_hz": len(switches) / duration,
        "valid_slots": sum(available),
        "slot_fraction": sum(available) / len(ticks),
        "startup_slots": first,
        "starvations_after_start": starvation,
        "raw_coverage": sum(raw) / len(raw),
        "raw_valid_slots": sum(raw),
        "raw_startup_slots": raw_first,
        "raw_gaps_after_start": sum(
            a and not b for a, b in zip(raw[raw_first:], raw[raw_first + 1 :], strict=False)
        ),
        "starved_ticks_after_start": available[first:].count(False),
        "first_safety_stop": first_stop,
        "submitted_before_stop": sum(t["submitted"] for t in ticks),
        "arrived": len(outcomes),
        "still_in_flight_at_end": len(heap),
        "replies": dict(Counter(x["packet"] for x in outcomes)),
        "permission_results": dict(Counter(x["permission"] for x in outcomes if x["permission"])),
        "direct_ttl_pass": sum(x["age_ms"] <= limits.command_ttl_ns / 1e6 for x in outcomes),
        "switch_overlap_deg": percentiles(
            [x["overlap_jump_deg"] for x in switches if x["overlap_jump_deg"] is not None]
        ),
        "successive_submitted_max_axis_deg": percentiles(
            [x["wire_jump_deg"] for x in ticks if x["wire_jump_deg"] is not None]
        ),
        "selection_ticks": dict(Counter(t["selected"] for t in ticks)),
    }
    return {
        "summary": summary,
        "requests": requests,
        "receipts": outcomes,
        "switches": switches,
        "ticks": ticks,
    }


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for uid in UIDS:
        entry, frames, limits = episode(uid)
        for name, packets in (
            ("archived_joint_rpc", measured_packets(uid, frames)),
            ("dense_simulation", dense_control(frames)),
        ):
            for method in ("D0", "D1", "D2"):
                result = run_trace(entry, frames, limits, packets, method, name)
                (output / f"{name}_{uid}_{method}.json").write_text(
                    json.dumps(result, allow_nan=False), encoding="utf8"
                )
                summaries.append(result["summary"])
    (output / "replay_summary.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False), encoding="utf8"
    )
    for r in summaries:
        print(
            r["fixture"],
            r["run"][:8],
            r["method"],
            r["valid_slots"],
            r["ticks"],
            r["starvations_after_start"],
            r["first_safety_stop"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    main(**vars(p.parse_args()))
