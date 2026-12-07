"""Replay recorded feedback through the real B601 phase logic using queued policy joint targets."""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from lerobot.force_control.types import PolicyGripperIntent

from replay_execution import (
    commit_recorded,
    held_annotations,
    inputs_from_row,
    load_recording,
    make_teacher,
)

HERE = Path(__file__).resolve().parent
ARMS = ("no_tactile", "current", "history")
HOLD = "FORCE_TRACK"
WAIT = "FOLLOW_WAIT_CLEAR"


def simulate(annotation, meta, controls, positions=None):
    """Only substitute the goal source. Recorded follower mechanics are exogenous at every tick."""
    replaying_teacher = positions is None
    if not replaying_teacher:
        assert positions.shape == (len(controls), 7) and np.isfinite(positions).all()
    teacher = make_teacher(meta, controls[0])
    transitions = []
    rows = []
    prev_goal = None
    contact_frame = None
    for frame, c in enumerate(controls):
        inp = inputs_from_row(c)
        anchor = frame - frame % 50
        if not replaying_teacher:
            origin_ns = controls[anchor]["decision_anchor_ns"]
            inp = replace(
                inp,
                leader_gripper_deg=None,
                leader_raw_gripper_deg=None,
                leader_sequence=None,
                leader_captured_ns=None,
                policy_intent=PolicyGripperIntent(
                    float(positions[frame, 6]), frame, origin_ns
                ),
            )
        goal = float(inp.intent_position_deg)
        reference = teacher.contact_reference
        prop = teacher.propose(inp)
        assert prop.failure_reason is None and prop.command_enabled, (
            frame,
            prop.failure_reason,
        )
        before, after = str(prop.phase), str(prop.next_phase)
        if replaying_teacher:
            assert before == c["phase_before"] and after == c["phase_after"]
            assert abs(prop.q_candidate_deg - c["q_candidate_deg"]) < 1e-8
        if before == "FOLLOW" and after == HOLD:
            contact_frame = frame
        row = {
            "frame": frame,
            "control_tick": c["tick_id"],
            "chunk_origin": None if replaying_teacher else anchor,
            "phase_before": before,
            "phase_after": after,
            "intent_deg": goal,
            "previous_intent_deg": prev_goal,
            "contact_frame": contact_frame,
            "contact_intent_deg": None
            if reference is None
            else reference.intent_position_deg,
            "contact_measured_deg": None
            if reference is None
            else reference.follower_gripper_deg,
            "measured_deg": inp.q_measured_deg,
            "recorded_force_mean_N": inp.force.mean_N,
        }
        if before != after:
            transitions.append(dict(row))
        rows.append(row)
        if replaying_teacher:
            commit_recorded(teacher, prop, c)
        else:
            # This replay tests phase admission; it does not simulate a physical plant or a motor.
            teacher.commit(
                prop,
                q_sent_deg=prop.q_candidate_deg,
                q_accepted_deg=prop.q_candidate_deg,
                software_success=True,
            )
        assert str(teacher.phase) == after
        prev_goal = goal
        if after == "FOLLOW":
            contact_frame = None
    state = [r["phase_after"] for r in rows]
    air0, air1, stable, teacher_open = (
        int(annotation[k])
        for k in (
            "air_start",
            "air_stop_exclusive",
            "stable_start",
            "teacher_effective_open",
        )
    )
    entries = [r["frame"] for r in transitions if r["phase_after"] == HOLD]
    exits = [
        r["frame"]
        for r in transitions
        if r["phase_before"] == HOLD and r["phase_after"] == WAIT
    ]
    air_exits = [t for t in exits if air0 <= t < air1]
    early = [t for t in exits if t < stable]
    after_stable = [t for t in exits if t >= stable]
    return {
        "frames": len(state),
        "hold_entries": entries,
        "hold_exits": exits,
        "transitions": transitions,
        "release_before_core_air": [t for t in exits if t < air0],
        "release_in_core_air": air_exits,
        "phase_at_first_air_frame": state[air0],
        "released_before_air_and_out_of_hold_at_air_start": any(t < air0 for t in exits)
        and state[air0] != HOLD,
        "phase_after_last_core_air_frame": state[air1 - 1],
        "core_air_frames": air1 - air0,
        "core_air_frames_under_hold": sum(s == HOLD for s in state[air0:air1]),
        "hold_exits_after_core_air_before_visually_stable": [
            t for t in exits if air1 <= t < stable
        ],
        "hold_exits_before_visually_stable": early,
        "hold_exits_on_or_after_visually_stable": after_stable,
        "hold_exits_visually_stable_until_recorded_open": [
            t for t in exits if stable <= t < teacher_open
        ],
        "hold_frames_visually_stable_until_recorded_open": sum(
            s == HOLD for s in state[stable:teacher_open]
        ),
        "recorded_open_frame": teacher_open,
    }, rows


def run(teacher_only):
    out = {
        "contract": {
            "inputs": "Physical joint goals from the synchronous 50-step candidate queue reset at recorded frame 0. New decision every 50 ticks, increasing sequence on each consumed joint target, same observation stamp within a chunk.",
            "controller": "Unmodified ForceTeacher.propose and commit on every matched tick with the recorded force, measured follower position, previous submitted position and control interval. Each counterfactual candidate is assumed admitted and successfully sent. No transport, observation age rejection, safety shell, joint limit replay, plant dynamics or mode-bit actuation.",
            "reading": "Only an inferred local switch from FORCE_TRACK to FOLLOW_WAIT_CLEAR counts as exit; loss of object or physical opening is not observed in counterfactual replay. Feedback after divergence is still the original human demonstration.",
        },
        "episodes": {},
    }
    all_rows = []
    for ann in held_annotations():
        uid = ann["run"]
        meta, frames, controls = load_recording(ann)
        n = int(ann["frames"])
        assert len(controls) == len(frames) == n
        actual, teacher_rows = simulate(ann, meta, controls)
        joint_names = (
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_yaw",
            "wrist_roll",
            "gripper",
        )
        recorded_goals = np.array(
            [[c["arm_intent"][f"{name}.pos"] for name in joint_names] for c in controls]
        )
        _, as_policy_rows = simulate(ann, meta, controls, recorded_goals)
        assert [r["phase_after"] for r in as_policy_rows] == [
            r["phase_after"] for r in teacher_rows
        ]
        assert actual["hold_entries"] == [int(ann["teacher_hold_on"])] and actual[
            "hold_exits"
        ] == [int(ann["teacher_effective_open"])]
        print(uid, "teacher verified", n, actual["hold_entries"], actual["hold_exits"])
        if teacher_only:
            continue
        arms = {"recorded_teacher": actual}
        all_rows.extend(
            {"run": uid, "arm": "recorded_teacher", **r} for r in teacher_rows
        )
        with np.load(HERE / f"joint_{uid}.npz", allow_pickle=False) as saved:
            assert str(saved["run_uid"]) == ann["run_uid"]
            assert saved["joint_names"][-1] == "gripper.pos"
            np.testing.assert_array_equal(
                saved["source_frame"], np.arange(n) // 50 * 50
            )
            for arm in ARMS:
                result, rows = simulate(ann, meta, controls, saved[arm])
                assert result["hold_entries"][:1] == actual["hold_entries"][:1]
                arms[arm] = result
                all_rows.extend({"run": uid, "arm": arm, **r} for r in rows)
                print(
                    uid,
                    arm,
                    "entries",
                    result["hold_entries"],
                    "exits",
                    result["hold_exits"],
                    "air HOLD",
                    result["core_air_frames_under_hold"],
                    "/",
                    result["core_air_frames"],
                )
        out["episodes"][uid] = {
            "annotation": ann,
            "recorded_intent_through_policy_input_reproduced_all_phases": n,
            "arms": arms,
        }
    if not teacher_only:
        assert len(all_rows) == (1328 + 1339) * 4
        (HERE / "joint_gate_scores.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        with (HERE / "joint_gate_by_frame.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.DictWriter(f, list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-only", action="store_true")
    run(parser.parse_args().teacher_only)
