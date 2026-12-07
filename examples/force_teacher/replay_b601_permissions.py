"""Exercise learned current permissions and target force with a local GRU on fixed recordings."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from replay_b601_async import read_csv

from lerobot.force_control.async_plan import AsyncExecution, Attempt, Decision, Observation


def event_timeline(ann, frames, controls, predictions, mode, delays, grant_age_ns, release_age_ns):
    scope = Attempt(ann["run_uid"], 1, ann["episode_uid"], frames[0]["epoch"], ann["object_id"])
    queue = AsyncExecution(scope, grant_age_ns=grant_age_ns, release_age_ns=release_age_ns)
    pending = None
    sent, reset, release, stopped = 0, None, None, None
    trace, receipts = [], Counter()

    def receive(frame, arrival):
        record = predictions[frame]
        for channel, field in [
            ("grasp", "grasp_authorization_probability"),
            ("release", "release_permission_probability"),
        ]:
            p = float(record[f"{mode}_{field}"])
            if not 0 <= p <= 1:
                raise ValueError("Invalid current probability")
            if channel == "grasp" and p < 0.5:
                # The weak negative denotes a consumed/unoffered grant. Training contains no explicit cancellation.
                receipts[(channel, "no_grant_proposed")] += 1
                trace.append([frame, arrival, channel, p, "no_grant_proposed"])
                continue
            msg = Decision(scope, frame, channel, p >= 0.5)
            disposition = queue.offer_decision(msg, arrival)
            receipts[(channel, disposition)] += 1
            trace.append([frame, arrival, channel, p, disposition])

    for i, (f, c) in enumerate(zip(frames, controls, strict=True)):
        now = f["decision_anchor_ns"]
        if i and queue.phase == "reset_pending":
            # Propose the next stage. The separate Owner replay checks the actual software reset receipt.
            queue.reset_result(submitted=True)
        if pending and pending[1] <= now:
            receive(*pending)
            pending = None
        if pending is None and i in predictions:
            record = predictions[i]
            assert int(record["source_observation_ns"]) == now
            queue.observe(Observation(scope, i, now, tuple(f["state_deg"][:6])), now)
            delay = delays[sent % len(delays)]
            sent += 1
            if delay:
                pending = (i, now + delay)
            else:
                receive(i, now)
        if queue.phase == "approach" and c["force_mean_N"] >= c["contact_force_threshold_N"]:
            if not queue.contact(now):
                stopped = i
                break
            reset = i
        if queue.take_release(now):
            release = i
            break
    return {
        "reset": reset,
        "release": release,
        "stopped_at_contact": stopped,
        "requests": sent,
        "receipts": {f"{k[0]}_{k[1]}": v for k, v in receipts.items()},
    }, trace


def replay_gripper(base, names, ann, frames, controls, meta, events, target, checkpoint, stroke):
    # Run with a fixed, demonstrated approach and six-axis route to isolate authorization and force control.
    # The text-only target may be prepared at task selection before the first observation.
    cfg = meta["provenance"]["run_config"]
    cfg["teacher"] = {**cfg["teacher"], "force_target_N": target}
    controls = [dict(c, force_target_effective_N=target) for c in controls]
    reset, release = events["reset"], events["release"]
    n = len(controls)
    if events["stopped_at_contact"] is not None:
        n = events["stopped_at_contact"]
    if release is not None:
        n = min(n, release + len(stroke))
    if not n:
        return {"attempt_ticks": 0}
    controls = controls[:n]
    idx = np.arange(n)
    goals = np.array([[c["submitted_action"][k] for k in names] for c in controls])
    policy = base.load_inference(checkpoint, history_contract=base.CONTRACT)

    def run(g):
        # The original harness performs source-age, local Safety, FORCE_POS and successful-submit checks.
        positions = iter(range(n))

        def route(before, *_):
            i = next(positions)
            if i == reset and before == base.FOLLOW:
                return base.HOLD
            if i == release and before == base.HOLD:
                return base.EXIT
            return before

        with patch.object(base, "choose_phase", route):
            return base.candidate(
                meta, controls, ann, g, np.zeros((n, 1)), idx, "requested", "new_observation", True, policy
            )

    rows = run(goals)
    if release is not None and rows[release]["after"] == base.EXIT:
        start_q = rows[release]["previous_own_q"]
        goals[release:, 6] = start_q - cfg["close_sign"] * stroke[: n - release]
        policy = base.load_inference(checkpoint, history_contract=base.CONTRACT)
        rows = run(goals)
    first_gru = next(
        (r["frame"] for r in rows if r["action_source"] == "frozen_GRU" and r["arm_forwarded"]), None
    )
    first_reset = next(
        (r["frame"] for r in rows if r["action_source"] == "local_reset" and r["arm_forwarded"]), None
    )
    first_exit = next(
        (r["frame"] for r in rows if r["before"] == base.HOLD and r["after"] == base.EXIT), None
    )
    fault = next((r["fault"] for r in rows if r["fault"]), None)
    if first_reset is not None and first_gru is not None:
        assert first_gru == first_reset + 1
    return {
        "attempt_ticks": n,
        "successful_software_reset": first_reset,
        "first_gru_correction": first_gru,
        "first_owner_exit": first_exit,
        "first_owner_fault": fault,
        "pre_support_exit": None if first_exit is None else first_exit < int(ann["stable_start"]),
        "air_ticks_gru": sum(
            r["in_confirmed_air"] and r["action_source"] == "frozen_GRU" and r["arm_forwarded"] for r in rows
        ),
        "air_ticks_in_recording": int(ann["air_stop_exclusive"]) - int(ann["air_start"]),
        "opening_submissions": sum(r["arm_forwarded"] and r["delta_close_deg"] < 0 for r in rows[first_exit:])
        if first_exit is not None
        else 0,
        "software_opening_deg": -cfg["close_sign"] * (rows[-1]["wire_q"] - rows[first_exit]["previous_own_q"])
        if first_exit is not None and rows[-1]["wire_q"] is not None
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["runs", "predictions", "checkpoint", "output"]:
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--mode", required=True, help="Prediction CSV column prefix, e.g. history")
    args = parser.parse_args()
    replay_dir = args.runs / "b601-role-validation-20261201"
    sys.path.insert(0, str(replay_dir.resolve()))
    from corpus_oracle import NAMES, base, load_trials

    torch.set_num_threads(1)
    ann_list = load_trials()
    stroke = np.asarray(
        json.loads((replay_dir / "release_stroke.json").read_bytes())["common_stroke_travel_deg"]
    )
    network = read_csv(args.runs / "b601-algorithm-round2-20261201/network/requests-H100.csv")
    timing = {
        "ideal": [0],
        **{
            f"H100_{n}_trace": [
                int(r["returned_ns"]) - int(r["source_ns"]) for r in network if int(r["steps"]) == n
            ]
            for n in (2, 10)
        },
    }
    predicted = read_csv(args.predictions)
    result, traces = {}, {}
    for ann in ann_list:
        if ann["split"] != "held_out":
            continue
        by_frame = {int(r["frame_index"]): r for r in predicted if r["run_uid"] == ann["run_uid"]}
        assert set(by_frame) == set(range(int(ann["frames"])))
        targets = {float(r["target_force_N"]) for r in by_frame.values()}
        assert len(targets) == 1 and np.isfinite(list(targets)).all()
        target = targets.pop()
        meta, frames, controls = base.load_recording(ann)
        ann = {**ann, "object_id": meta["config"]["object_id"]}
        object_report, object_traces = {}, {}
        for label, delays in timing.items():
            events, trace = event_timeline(
                ann, frames, controls, by_frame, args.mode, delays, 200_000_000, 200_000_000
            )
            out = replay_gripper(
                base, NAMES, ann, frames, controls, meta, events, target, args.checkpoint, stroke
            )
            object_report[label] = {"events": events, "gripper": out, "text_model_output_N": target}
            object_traces[label] = trace
        result[ann["run"]] = object_report
        traces[ann["run"]] = object_traces
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "events.json").write_text(json.dumps(traces, allow_nan=False), encoding="utf8")
    receipt = {
        "mode": args.mode,
        "predictions_sha256": base.digest(args.predictions),
        "gru_sha256": base.digest(args.checkpoint),
        "results": result,
    }
    (args.output / "gripper.json").write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
