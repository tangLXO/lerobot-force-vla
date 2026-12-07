"""Replay the six-axis candidate on actual recording clocks with archived H100 RPC durations."""

import argparse
import bisect
import csv
import json
from pathlib import Path

import numpy as np

from lerobot.force_control.async_plan import ArmReply, AsyncExecution, Attempt, Decision, Observation


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def clips(data, annotations):
    for ann in read_csv(annotations):
        if ann["split"] != "held_out":
            continue
        root = data / ann["root"]
        manifest = json.loads((root / "meta/teacher_episodes" / (ann["episode_uid"] + ".json")).read_bytes())
        ttl = round(manifest["provenance"]["run_config"]["runtime"]["command_ttl_ms"] * 1e6)
        with (root / "teacher" / ann["episode_uid"] / "frames.jsonl").open(encoding="utf8") as stream:
            frames = [json.loads(line) for line in stream]
        stamps = [f["decision_anchor_ns"] for f in frames]
        assert all(t1 < t2 for t1, t2 in zip(stamps, stamps[1:], strict=False))
        assert len(frames) == int(ann["frames"])
        threshold = manifest["provenance"]["run_config"]["teacher"]["contact_force_threshold_N"]
        yield (
            {**ann, "object_id": manifest["config"]["object_id"], "threshold_N": threshold},
            frames,
            stamps,
            ttl,
        )


def source_frames(stamps, durations, first, last):
    frame = first
    origins = []
    while frame <= last:
        delay = durations[len(origins) % len(durations)]
        if delay <= 0:
            raise ValueError("Expected a positive local source-to-return duration")
        origins.append(frame)
        frame = bisect.bisect_left(stamps, stamps[frame] + delay)
    return origins


def play(ann, frames, stamps, origins, durations, steps, ttl, path, first, last, use_delta, decisions=None):
    scope = Attempt(ann["run_uid"], 1, ann["episode_uid"], frames[first]["epoch"], ann["object_id"])
    queue = AsyncExecution(scope, grant_age_ns=ttl, release_age_ns=ttl)
    with np.load(path, allow_pickle=False) as z:
        assert str(z["uid"]) == ann["run_uid"]
        index = {int(f): i for i, f in enumerate(z["frame"])}
        pred = z[f"pred_{steps}"]
        pending = None
        ticks = []
        send = set(origins)
        active = False
        for frame in range(first, last + 1):
            now = stamps[frame]
            disposition = None
            if pending and now >= pending[0]:
                received, reply = pending
                disposition = queue.offer_arm(reply, received)
                if disposition not in {"accepted", "expired", "unknown_source"}:
                    raise ValueError(f"Unexpected recorded arm reply: {disposition}")
                if decisions is not None and queue.phase != "closed":
                    record = decisions[reply.sequence]
                    assert int(record["source_observation_ns"]) == reply.plan_start_ns
                    if float(record["grasp_authorization_probability"]) >= 0.5:
                        queue.offer_decision(Decision(scope, reply.sequence, "grasp", True), received)
                    allowed = float(record["release_permission_probability"]) >= 0.5
                    queue.offer_decision(Decision(scope, reply.sequence, "release", allowed), received)
                pending = None
            if frame in send and queue.phase != "closed":
                assert pending is None and frame in index
                i = index[frame]
                assert now == z["timestamp_ns"][i]
                measured = np.asarray(frames[frame]["state_deg"][:6])
                np.testing.assert_allclose(measured, z["anchor"][i, :6], rtol=0, atol=0.00005)
                source = Observation(scope, frame, now, tuple(measured))
                queue.observe(source, now)
                if use_delta:
                    angles = z[f"delta_{steps}"][i].astype(float)
                    np.testing.assert_allclose(angles + measured, pred[i, :, :6], rtol=1e-6, atol=0.00005)
                else:
                    angles = pred[i, :, :6].astype(float)
                reply = ArmReply(
                    scope, frame, now, "source_delta" if use_delta else "absolute", tuple(map(tuple, angles))
                )
                pending = now + durations[origins.index(frame) % len(durations)], reply
            slot = queue.arm_at(now)
            target = np.asarray(frames[frame]["action_deg"][:6])
            row = {"frame": frame, "consumer_ns": now, "covered": slot is not None, "fresh": False}
            if slot:
                err = np.asarray(slot.arm_deg) - target
                row.update(
                    source_frame=slot.source.sequence,
                    source_ns=slot.source.captured_ns,
                    planned_ns=slot.planned_ns,
                    slot=slot.slot,
                    age_ms=(now - slot.source.captured_ns) / 1e6,
                    recording_frame_offset=frame - slot.source.sequence - slot.slot,
                    fresh=queue.arm_admissible(slot, now, ttl),
                    mae_deg=float(abs(err).mean()),
                    hold_source_mae_deg=float(abs(np.asarray(slot.source.arm_deg) - target).mean()),
                    hold_current_mae_deg=float(
                        abs(np.asarray(frames[frame]["state_deg"][:6]) - target).mean()
                    ),
                    axis_abs_error_deg=abs(err).tolist(),
                )
            if decisions is not None:
                # A positive arm submission starts the strict combined attempt. A subsequent missed
                # required command ends it. The cold wait is optimistic for an already-active Owner.
                stop = None
                if active and queue.phase != "closed" and not row["fresh"]:
                    stop = "required_arm_intent_expired"
                elif (
                    queue.phase == "approach"
                    and np.mean(frames[frame]["tactile_N"]) >= ann["threshold_N"]
                    and (not row["fresh"] or not queue.contact(now))
                ):
                    stop = "missing_fresh_arm_or_grasp_authorization_at_contact"
                if stop:
                    queue.invalidate()
                if row["fresh"]:
                    active = True
                if queue.phase == "reset_pending":
                    # Upper bound in this combined-clock test. The separate GRU replay checks a real software receipt.
                    queue.reset_result(submitted=True)
                released = queue.take_release(now)
                row.update(
                    attempt_phase=queue.phase, stop=stop, release=bool(released), arm_reply=disposition
                )
            ticks.append(row)
    return ticks


def stats(rows):
    covered = [r for r in rows if r["covered"]]
    fresh = [r for r in covered if r["fresh"]]
    return {
        "ticks": len(rows),
        "horizon_covered": len(covered),
        "passes_owner_age": len(fresh),
        "horizon_mae_deg": np.mean([r["mae_deg"] for r in covered]) if covered else None,
        "source_hold_mae_deg": np.mean([r["hold_source_mae_deg"] for r in covered]) if covered else None,
        "current_hold_mae_deg": np.mean([r["hold_current_mae_deg"] for r in covered]) if covered else None,
        "age_eligible_mae_deg": np.mean([r["mae_deg"] for r in fresh]) if fresh else None,
        "horizon_per_axis_mae_deg": np.mean([r["axis_abs_error_deg"] for r in covered], axis=0).tolist()
        if covered
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Directory with held_<run>.npz and receipt.json")
    parser.add_argument(
        "--permissions", type=Path, help="Optionally bind independent current readouts to the same request."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    network = read_csv(args.requests)
    durations = {
        n: [int(r["returned_ns"]) - int(r["source_ns"]) for r in network if int(r["steps"]) == n]
        for n in (2, 10)
    }
    assert all(durations.values())
    report, raw, all_origins = {}, {}, {}
    first, last = 300, 730
    receipt = json.loads((args.model / "receipt.json").read_bytes()) if args.model else None
    decision_rows = read_csv(args.permissions) if args.permissions else None
    for ann, frames, stamps, ttl in clips(args.data, args.annotations):
        uid = ann["run"]
        all_origins[uid] = {n: source_frames(stamps, d, first, last) for n, d in durations.items()}
        if not args.model:
            continue
        decisions = (
            None
            if decision_rows is None
            else {int(r["frame_index"]): r for r in decision_rows if r["run_uid"] == ann["run_uid"]}
        )
        raw[uid] = {}
        for n, d in durations.items():
            raw[uid][n] = play(
                ann,
                frames,
                stamps,
                all_origins[uid][n],
                d,
                n,
                ttl,
                args.model / f"held_{uid}.npz",
                first,
                last,
                receipt["relative"],
                decisions,
            )
        common = {r["frame"] for r in raw[uid][2] if r["covered"]} & {
            r["frame"] for r in raw[uid][10] if r["covered"]
        }
        both_fresh = {r["frame"] for r in raw[uid][2] if r["fresh"]} & {
            r["frame"] for r in raw[uid][10] if r["fresh"]
        }
        report[uid] = {
            n: {
                "all": stats(rows),
                "paired": stats([r for r in rows if r["frame"] in common]),
                "both_age_eligible": stats([r for r in rows if r["frame"] in both_fresh]),
            }
            for n, rows in raw[uid].items()
        }
        if decisions is not None:
            for n, rows in raw[uid].items():
                report[uid][n]["strict_attempt"] = {
                    "first_fresh_arm": next((r["frame"] for r in rows if r["fresh"]), None),
                    "stop": next(([r["frame"], r["stop"]] for r in rows if r["stop"]), None),
                    "release": next((r["frame"] for r in rows if r["release"]), None),
                }
    (args.output / "origins.json").write_text(json.dumps(all_origins, indent=2) + "\n", encoding="utf8")
    if args.model:
        result = {
            "weights_sha256": receipt["weights_sha256"],
            "timing_source": str(args.requests),
            "permission_file": str(args.permissions) if args.permissions else None,
            "first_frame": first,
            "last_frame": last,
            "report": report,
        }
        (args.output / "coverage.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        (args.output / "ticks.json").write_text(json.dumps(raw, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
