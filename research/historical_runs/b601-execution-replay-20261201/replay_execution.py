"""Replay the recorded Teacher controller and separately schedule archived π0 mode predictions.

No device is opened. Mode scheduling is counterfactual: generic PI0.select_action
queues joint targets only, while the separate mode predictor returns a 50-step array.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from lerobot.force_control.config import TeacherConfig
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_control.types import ControlInputs, ForceObservation

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
DATA = RUNS.parent / "data" / "b601_demos"
HISTORY = RUNS / "pi0-b601-history-learning-20261201"
CONTROL = RUNS / "pi0-b601-release-sampling-20261201"
BLIND = RUNS / "pi0-b601-no-tactile-20261201"
HORIZON = 50
THRESHOLD = 0.5


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def held_annotations():
    path = HISTORY / "annotations.csv"
    assert (
        sha256(path)
        == "ecf4a62eb05e62884c139f06d5fb5abb9bd77acae8a617b036bf1edd7fa5b994"
    )
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["split"] == "held_out"]


def load_recording(annotation):
    root = DATA / annotation["root"]
    uid = annotation["episode_uid"]
    meta = read_json(root / "meta" / "teacher_episodes" / f"{uid}.json")
    folder = root / "teacher" / uid
    with (folder / "control.jsonl").open(encoding="utf-8") as stream:
        by_tick = {}
        for line in stream:
            c = json.loads(line)
            key = (c["epoch"], c["tick_id"])
            assert key not in by_tick
            by_tick[key] = c
    with (folder / "frames.jsonl").open(encoding="utf-8") as stream:
        frames = [json.loads(line) for line in stream]
    controls = [by_tick[f["epoch"], f["control_tick_id"]] for f in frames]
    assert len(frames) == int(annotation["frames"]) == meta["frame_count"]
    assert [f["frame_index"] for f in frames] == list(range(len(frames)))
    assert len({c["epoch"] for c in controls}) == 1
    assert np.all(np.diff([c["tick_id"] for c in controls]) == 1)
    assert np.all(np.diff([f["decision_anchor_ns"] for f in frames]) > 0)
    return meta, frames, controls


def inputs_from_row(c):
    meta = c["arm_intent_metadata"]
    force = ForceObservation(
        left_N=c["force_left_N"],
        right_N=c["force_right_N"],
        timestamp_ns=c["force_timestamp_ns"],
        arrival_timestamp_ns=c["force_arrival_timestamp_ns"],
        sequence=c["force_sequence"],
        is_valid=c["force_valid"],
    )
    return ControlInputs(
        now_ns=c["decision_anchor_ns"],
        dt_control_s=c["dt_control_s"],
        q_measured_deg=c["q_measured_deg"],
        q_prev_sent_deg=c["q_prev_sent_deg"],
        force=force,
        joint_received_ns=c["joint_receive_timestamp_ns"],
        joint_sequence=c["joint_receive_sequence"],
        joint_valid=c["feedback_valid"],
        leader_gripper_deg=c["arm_intent"]["gripper.pos"],
        leader_raw_gripper_deg=meta["raw_action_deg"]["gripper.pos"],
        leader_sequence=meta["leader_sequence"],
        leader_captured_ns=c["arm_command_timestamp_ns"],
    )


def make_teacher(episode_meta, first_control):
    cfg = episode_meta["provenance"]["run_config"]
    assert cfg["initial_mode"] == "hybrid"
    teacher = ForceTeacher(TeacherConfig(**cfg["teacher"]), cfg["close_sign"])
    teacher.arm()
    teacher.start(
        first_control["decision_anchor_ns"],
        first_control["q_measured_deg"],
        mode="hybrid",
    )
    return teacher


def commit_recorded(teacher, proposal, c):
    teacher.commit(
        proposal,
        q_sent_deg=c["q_sent_deg"],
        q_accepted_deg=c["q_after_safety_deg"],
        software_success=c["send_status"] == "submitted",
        safety_override=c["safety_override"],
        i_blocked=c["i_blocked"],
    )


def replay_teacher(ann, meta, frames, controls):
    from inspect import getfile

    source = meta["provenance"]["source"]["files_sha256"]
    controller_sources = {}
    for cls in (ForceTeacher, TeacherConfig, ControlInputs):
        path = Path(getfile(cls))
        key = "force_control/" + path.name
        digest = sha256(path)
        assert digest == source[key], f"Capture and replay differ for {key}"
        controller_sources[key] = digest
    machine = make_teacher(meta, controls[0])
    keys = [joint + ".pos" for joint in meta["joint_names"]]
    rows = []
    phase_changes = []
    max_error = 0.0
    arm_leader_versions = set()
    for f, c in zip(frames, controls, strict=True):
        assert (
            f["decision_anchor_ns"] == c["decision_anchor_ns"]
            and c["run_uid"] == ann["run_uid"]
        )
        assert (
            f["action_valid"]
            and c["send_status"] == "submitted"
            and c["mode"] == "TEACHER"
        )
        assert c["controller_id"] == "force_teacher_ip"
        assert all(c["action_sources"][key] == "teleop" for key in keys[:-1])
        assert c["action_sources"]["gripper.pos"] == c["gripper_action_source"]
        assert c["arm_intent_metadata"].get("source") != "policy"
        assert (
            c["arm_intent_metadata"]["leader_request_started_ns"]
            == c["arm_command_timestamp_ns"]
        )
        arm_leader_versions.add(c["arm_intent_metadata"]["leader_sequence"])
        np.testing.assert_array_equal(
            f["action_deg"], [c["submitted_action"][k] for k in keys]
        )
        assert c["submitted_action"]["gripper.pos"] == c["q_sent_deg"]
        assert machine.phase.value == c["phase_before"]
        proposal = machine.propose(inputs_from_row(c))
        delta = abs(proposal.q_candidate_deg - c["q_candidate_deg"])
        max_error = max(max_error, delta)
        assert proposal.next_phase.value == f["teacher_phase"] == c["phase_after"]
        assert delta <= 1e-9, (ann["run"], f["frame_index"], delta)
        if machine.phase != proposal.next_phase:
            phase_changes.append(
                {
                    "frame": f["frame_index"],
                    "from": machine.phase.value,
                    "to": proposal.next_phase.value,
                }
            )
        commit_recorded(machine, proposal, c)
        rows.append(
            {
                "run": ann["run"],
                "frame": f["frame_index"],
                "control_tick_id": c["tick_id"],
                "anchor_ns": f["decision_anchor_ns"],
                "master_gripper_deg": c["arm_intent"]["gripper.pos"],
                "gripper_measured_deg": c["q_measured_deg"],
                "gripper_command_deg": c["q_sent_deg"],
                "force_N": c["force_mean_N"],
                "recorded_gripper_source": c["gripper_action_source"],
                "recorded_phase": c["phase_after"],
                "replayed_phase": machine.phase.value,
                "replayed_candidate_deg": proposal.q_candidate_deg,
            }
        )
    lo, hi = int(ann["air_start"]), int(ann["air_stop_exclusive"])
    air = rows[lo:hi]
    assert all(r["recorded_gripper_source"] == "teacher" for r in air)
    exits = [r["frame"] for r in phase_changes if r["from"] == "FORCE_TRACK"]
    assert exits == [int(ann["teacher_effective_open"])]
    return rows, {
        "frames": len(frames),
        "verified_submitted_seven_joint_actions": len(frames),
        "recorded_modes": sorted({c["mode"] for c in controls}),
        "recorded_rate_hz": meta["rates"]["measured_main_hz"],
        "teacher_target_max_error_deg": max_error,
        "matching_controller_sources": controller_sources,
        "contact_and_release_transitions": phase_changes,
        "recorded_hold_exit_frames": exits,
        "air_frames_in_force_track": sum(
            r["replayed_phase"] == "FORCE_TRACK" for r in air
        ),
        "air_frame_count": len(air),
        "air_frame_interval_half_open": [lo, hi],
        "air_min_recorded_force_N": min(r["force_N"] for r in air),
        "air_max_recorded_force_N": max(r["force_N"] for r in air),
        "distinct_master_message_sequences": len(arm_leader_versions),
        "motor_ack": meta["hardware_ack"],
        "recorded_task_result": meta["task_result"],
    }


def consume_horizon(p, stride, phase=0):
    """Look up the step a no-latency queue would pop. Final chunk stops at clip end.

    Frame 0 provides a partial first chunk for a shifted clock, until the first
    refresh at 'phase'. All subsequent refresh intervals have length 'stride'.
    """
    assert 0 <= phase < stride <= p.shape[1]
    t = np.arange(len(p))
    anchor = np.maximum(0, phase + ((t - phase) // stride) * stride)
    offset = t - anchor
    assert np.all((offset >= 0) & (offset < stride)) and np.all(anchor + offset == t)
    return p[anchor, offset], anchor, offset


def mode_score(values, ann, anchors, offsets, stamps):
    pred = values >= THRESHOLD
    lo, hi = int(ann["air_start"]), int(ann["air_stop_exclusive"])
    start, stable, exit_frame = (
        int(ann[k])
        for k in ("teacher_hold_on", "stable_start", "teacher_effective_open")
    )
    edges = np.flatnonzero(pred[:-1] & ~pred[1:]) + 1
    air_edges = edges[(lo <= edges) & (edges < hi)]
    entries = np.flatnonzero(np.diff(pred.astype(int), prepend=0) == 1)
    details = []
    for t in air_edges:
        restart = entries[entries > t]
        stop = int(restart[0]) if len(restart) else len(pred)
        details.append(
            {
                "frame": int(t),
                "from_chunk_frame": int(anchors[t]),
                "offset": int(offsets[t]),
                "p_hold": float(values[t]),
                "follow_run_frames": stop - int(t),
                "seconds_to_visible_stable": (int(stamps[stable]) - int(stamps[t]))
                / 1e9,
            }
        )
    return {
        "air_follow_frames": int((~pred[lo:hi]).sum()),
        "air_hold_frames": int(pred[lo:hi].sum()),
        "follow_at_air_start": bool(not pred[lo]),
        "air_hold_to_follow_frames": air_edges.tolist(),
        "air_edges_detail": details,
        "full_clip_entered_hold": bool(pred.any()),
        "teacher_hold_to_exit_follow_edges": edges[
            (edges >= start) & (edges < exit_frame)
        ].tolist(),
        "all_hold_to_follow_edges": edges.tolist(),
        "all_hold_entries": entries.tolist(),
    }


def load_modes(ann, truth):
    k = ann["run"]
    paths = {
        "no_tactile": BLIND / f"no_tactile_{k}.npz",
        "current": CONTROL / f"mode_{k}.npz",
        "history": HISTORY / f"history_{k}.npz",
    }
    out = {}
    for model, path in paths.items():
        with np.load(path) as archive:
            np.testing.assert_array_equal(archive["truth"], truth)
            p = archive["probabilities"]
            if model == "current":
                assert p.shape == (2, len(truth), HORIZON)
                p = p[1]  # arm "new": fixed event-enriched 512-example curriculum
            assert p.shape == (len(truth), HORIZON) and np.isfinite(p).all()
            assert np.all((0 <= p) & (p <= 1))
            out[model] = p
    return out, {model: sha256(path) for model, path in paths.items()}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    records = {
        "threshold": THRESHOLD,
        "horizon_frames": HORIZON,
        "queue_example": "Ideal zero-latency projection of mode array, refreshed every 50 frames at 0,50,100,...; standalone mode estimates are never sent to a device.",
        "first_step_example": "Read index 0 independently at each recorded frame; this is the previous offline scoring method.",
        "phase_sweep": "Try every shift 0 through 49 of the 50-step request grid with zero latency and a partial starting chunk. These are clock alignments, not independent robot trials.",
        "episodes": {},
    }
    all_rows, sweep = [], []
    for ann in held_annotations():
        meta, frames, controls = load_recording(ann)
        rows, teacher = replay_teacher(ann, meta, frames, controls)
        truth = np.array([row["recorded_phase"] == "FORCE_TRACK" for row in rows])
        stamps = [row["anchor_ns"] for row in rows]
        modes, hashes = load_modes(ann, truth)
        model_results = {}
        for model, p in modes.items():
            diagnostics = {}
            for label, stride in (("framewise", 1), ("queued_50", HORIZON)):
                values, anchors, offsets = consume_horizon(p, stride)
                diagnostics[label] = mode_score(values, ann, anchors, offsets, stamps)
                for t, row in enumerate(rows):
                    row.setdefault(f"{label}_query_frame", int(anchors[t]))
                    row.setdefault(f"{label}_offset", int(offsets[t]))
                    row[f"{model}_{label}_p_hold"] = float(values[t])
            n_exits, n_follow = [], []
            for phase in range(HORIZON):
                values, origin, offsets = consume_horizon(p, HORIZON, phase)
                ss = mode_score(values, ann, origin, offsets, stamps)
                count = len(ss["air_hold_to_follow_frames"])
                n_exits.append(count)
                n_follow.append(ss["air_follow_frames"])
                sweep.append(
                    {
                        "run": ann["run"],
                        "model": model,
                        "first_full_chunk_anchor": phase,
                        "air_hold_to_follow_edges": count,
                        "air_follow_frames": ss["air_follow_frames"],
                        "air_exit_frames": " ".join(
                            str(v) for v in ss["air_hold_to_follow_frames"]
                        ),
                    }
                )
            diagnostics["queued_alignment_sensitivity"] = {
                "alignments": len(n_exits),
                "alignments_with_any_air_exit": sum(n > 0 for n in n_exits),
                "range_air_exits": [min(n_exits), max(n_exits)],
                "range_air_follow_frames": [min(n_follow), max(n_follow)],
            }
            model_results[model] = diagnostics
        for t, row in enumerate(rows):
            row["confirmed_air"] = int(
                int(ann["air_start"]) <= t < int(ann["air_stop_exclusive"])
            )
        records["episodes"][ann["run"]] = {
            "teacher": teacher,
            "models": model_results,
            "input_npz_sha256": hashes,
        }
        all_rows.extend(rows)
    assert len(all_rows) == 2667
    write_csv(HERE / "frame_replay.csv", all_rows)
    write_csv(HERE / "alignment_sweep.csv", sweep)
    (HERE / "execution_replay.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for k, result in records["episodes"].items():
        print(
            k,
            "recorded Teacher",
            result["teacher"]["recorded_hold_exit_frames"],
            "error",
            result["teacher"]["teacher_target_max_error_deg"],
        )
        for name, model in result["models"].items():
            print(
                name,
                "framewise/queue air exits:",
                model["framewise"]["air_hold_to_follow_frames"],
                model["queued_50"]["air_hold_to_follow_frames"],
                model["queued_alignment_sensitivity"],
            )


if __name__ == "__main__":
    run()
