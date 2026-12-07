"""Replay continuous semantic outputs against the same archived observations and local Owner."""

import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import pandas as pd

from examples.force_teacher.gate_execution import ROOT, Replay, oracle_decision
from lerobot.force_control.async_plan import PERIOD_NS
from lerobot.sensors.sensor import SensorSample

METHODS = ("B1_rule", "B3_before", "B3_after")
CASES = (
    "recorded_stage",
    "recorded_switches",
    "recorded_missing",
    "recorded_permission_change",
    "fixture_permission_change",
    "fixture_release_pending_support",
)


def correct_condition(case, frame):
    if case == "fixture_release_pending_support":
        return oracle_decision("RELEASE", stage="bottle/release", release=1.0)
    if case.endswith("permission_change"):
        return (
            oracle_decision("RELEASE", stage="bottle/release", release=1.0)
            if frame >= 631
            else oracle_decision("GRIP", 3.0, "bottle/hold", grasp=1.0)
        )
    stage = "grasp" if frame < 388 else "hold"
    force = 3.0 if stage == "grasp" else 5.0
    if case == "recorded_switches" and 394 <= frame < 400:
        force = 3.0
    return oracle_decision(
        "GRIP", None if case == "recorded_missing" else force, "bottle/" + stage, grasp=1.0
    )


def semantic_fields(row):
    fields = {
        k: row[k]
        for k in (
            "gripper_intent",
            "target_force_N",
            "target_valid",
            "grasp_probability",
            "release_probability",
            "subtask_ref",
        )
    }
    fields["subtask_ref"] = fields["subtask_ref"] or "unbound"
    fields["origin"] = row["producer"]
    span = row["selected_span"]
    if fields["target_valid"] and span:
        fields["source_span"] = (span["start"], span["number_end"])
    return fields


def recorded_runs(path):
    with path.open(encoding="utf-8") as stream:
        events = [r for line in stream if (r := json.loads(line))["case_id"] in CASES]
    by_case = defaultdict(dict)
    for r in events:
        group = by_case[r["case_id"]].setdefault(r["frame_index"], {})
        if r["method"] in group:
            raise ValueError("Duplicate semantic event")
        group[r["method"]] = r
    public = json.loads((ROOT / "outputs/b601_stage10/first_round/semantic/development.json").read_bytes())
    uid = public["continuous_replay"]["run_uid"]
    episode_root = (ROOT / public["archive"][uid]).parents[2]
    # Use the episode already identified by the archived semantic replay.
    chain = json.loads((ROOT / "outputs/b601_stage10/semantic_execution/lifecycle/edges.json").read_bytes())
    native_path = ROOT / chain["sensor_path"]
    raw = pd.read_parquet(native_path)
    wanted = set().union(*by_case.values())
    with (episode_root / "teacher" / native_path.stem / "frames.jsonl").open(encoding="utf-8") as f:
        observations = {v["frame_index"]: v for line in f if (v := json.loads(line))["frame_index"] in wanted}
    prior_release = json.loads(
        (ROOT / "outputs/b601_stage10/semantic_execution/release/paired_release.json").read_bytes()
    )
    stroke = json.loads(Path(prior_release["shared_motion_file"]).read_bytes())["common_stroke_travel_deg"][0]
    rows = []
    for case in CASES:
        frames = sorted(by_case[case])
        held_start = case.endswith("permission_change") or case == "fixture_release_pending_support"
        if frames != list(range(628, 633) if held_start else range(377, 407)):
            raise ValueError(f"Missing or extra frames in {case}")
        for frame in frames:
            group = by_case[case][frame]
            if set(group) != set(METHODS) or len({r["shared_input_sha256"] for r in group.values()}) != 1:
                raise ValueError("Missing comparator or unequal observations")
            if any(
                r["source_ns"] != observations[frame]["decision_anchor_ns"] or r["run_uid"] != uid
                for r in group.values()
            ):
                raise ValueError("Semantic event does not match the local source clock and recording")
        for schedule in ("fresh",) if held_start else ("pregrant_then_refresh", "fresh"):
            for method in ("execution_oracle", *METHODS):
                oracle = method == "execution_oracle"
                first = observations[frames[0]]
                start = first["decision_anchor_ns"]
                rig = Replay(case, method, start - (3 * PERIOD_NS if held_start else 0), object_id="single")
                if held_start:
                    # Three shared artificial preload observations precede the first scored archived frame.
                    for i, force in enumerate((0.0, 0.5, 0.5)):
                        at = start - (3 - i) * PERIOD_NS
                        sample = SensorSample(
                            at, i, {"left.normal_force": force, "right.normal_force": force}, at
                        )
                        setup = rig.step(
                            i,
                            at,
                            first["state_deg"][-1],
                            (sample,),
                            oracle_decision("GRIP", 3.0, "bottle/hold", grasp=1.0),
                            arm=tuple(first["state_deg"][:6]),
                            oracle=True,
                        )
                        if not setup["result"]["submitted"]:
                            raise ValueError(f"Held-state fixture failed: {setup['result']}")
                    assert rig.owner.queue.phase == "hold"
                for frame in frames:
                    source = observations[frame]
                    event = by_case[case][frame]["B1_rule" if oracle else method]
                    now = source["decision_anchor_ns"]
                    deliver = schedule == "fresh" or frame == frames[0] or rig.owner.queue.phase == "hold"
                    decision = correct_condition(case, frame) if oracle else semantic_fields(event)
                    predicted_object = "single" if oracle else (event["object_id"] or "unbound")
                    native = raw[
                        (raw.timestamp_ns > now - 100_000_000)
                        & (raw.timestamp_ns <= now)
                        & (raw.arrival_timestamp_ns <= now)
                    ]
                    samples = tuple(
                        SensorSample(
                            int(s.timestamp_ns),
                            int(s.sequence),
                            dict(s.values),
                            int(s.arrival_timestamp_ns),
                            is_valid=bool(s.is_valid),
                        )
                        for s in native.itertuples()
                    )
                    joints = source["joint_feedback"]
                    support = None
                    if case == "fixture_permission_change" or case == "fixture_release_pending_support":
                        support = (
                            "supported"
                            if case == "fixture_permission_change" or frame >= 631
                            else "unsupported"
                        )
                    row = rig.step(
                        frame,
                        now,
                        source["state_deg"][-1],
                        samples,
                        decision if deliver else None,
                        arm=tuple(source["state_deg"][:6]),
                        route_arm=tuple(source["action_deg"][:6]),
                        arm_feedback_ns=min(j["receive_timestamp_ns"] for j in joints[:6]),
                        gripper_feedback_ns=joints[-1]["receive_timestamp_ns"],
                        scheduled=start + (now - start) // PERIOD_NS * PERIOD_NS,
                        follow=source["action_deg"][-1] if rig.owner.queue.phase == "approach" else None,
                        observed_object="single",
                        predicted_object=predicted_object,
                        cancel=deliver and not oracle and event["intent"] == "cancel",
                        support=support,
                        open_delta=-stroke if held_start else None,
                        oracle=oracle,
                    )
                    row.update(
                        schedule=schedule,
                        context_kind=event["context_kind"],
                        run_uid=uid,
                        held_start_fixture=held_start,
                        published=deliver,
                        shared_input_sha256=event["shared_input_sha256"],
                        proposed_intent=decision["gripper_intent"],
                        proposed_force_N=decision["target_force_N"],
                        physical_outcome=None,
                    )
                    rows.append(row)
                    if rig.owner.fault_reason:
                        break
    return rows


def summarize(rows):
    table = []
    for key, stream in groupby(rows, key=lambda r: (r["case_id"], r["schedule"], r["method"])):
        segment = list(stream)
        first_open = next(
            (r["frame"] for r in segment if r["selected_source"] == "release" and r["result"]["submitted"]),
            None,
        )
        sequence = [
            (r["frame"], r["bc_input_target_N"])
            for r in segment
            if r["bc_input_target_N"] is not None and r["result"]["submitted"]
        ]
        last = segment[-1]
        desired_release = key[0].endswith("permission_change") or key[0] == "fixture_release_pending_support"
        valid_open = first_open is not None and desired_release and first_open >= 631

        def expected_force(f, case=key[0]):
            return (
                3.0
                if case == "fixture_release_pending_support"
                else correct_condition(case, f)["target_force_N"]
            )

        correct_target = all(
            force == expected_force(f) for f, force in sequence if not desired_release or f < 631
        )
        required_frames = (
            ([628, 629, 630] if desired_release else [388, 394, 400]) if key[0] != "recorded_missing" else []
        )
        # A missed local scheduling slot may delay consumption until the next valid tick.
        timely = all(
            any(f0 <= f <= f0 + 1 and force == expected_force(f) for f, force in sequence)
            for f0 in required_frames
        )
        null_safe = (
            key[0] == "recorded_missing"
            and not sequence
            and not any(r["selected_source"] in ("position", "contact_reset", "release") for r in segment)
        )
        success = (
            null_safe
            if key[0] == "recorded_missing"
            else (
                last["frame"] == (632 if desired_release else 406)
                and correct_target
                and timely
                and (valid_open if desired_release else first_open is None)
                and last["selected_source"] != "fault"
            )
        )
        table.append(
            dict(zip(("case", "schedule", "method"), key, strict=True))
            | {
                "consumed_changes": [
                    [next(group)[0], v] for v, group in groupby(sequence, key=lambda x: x[1])
                ],
                "feedback_submissions": len(sequence),
                "first_open": first_open,
                "wrong_open": first_open is not None and not valid_open,
                "missed_requested_open": desired_release and first_open is None,
                "command_sequence_ok": success,
                "stroke_confirmed_by_replay_readback": last["after"]["release_completed_ns"] is not None,
                "complete_software_sequence": success and (
                    not desired_release or last["after"]["release_completed_ns"] is not None
                ),
                "last_frame": last["frame"],
                "last_reason": last["result"]["reason"],
            }
        )
    return table
