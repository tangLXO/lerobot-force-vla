"""Replay paired held-object instructions at the same archived support frame on a memory-only B601 Owner."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict, replace
from itertools import islice
from pathlib import Path

from first_round_semantics import METHODS, PACK, ROOT, read
from stage7_semantic_experiment.assets import ANN, RUNS
from stage8_binding_cases import VOCAB

from examples.force_teacher.semantic_release import held_packet, opening_from_stroke
from examples.force_teacher.stage7.coordination import BrainChunk
from examples.force_teacher.stage7.local_b2 import DEFAULT_FOLDER, WEIGHT_SHA, FrozenB2
from examples.force_teacher.stage7.local_runtime import MemoryActuator
from examples.force_teacher.stage8.handover import HandoverCoordinator
from lerobot.force_control.async_plan import PERIOD_NS, ArmReply, Attempt, Observation
from lerobot.force_student.portable_feedback import SourceStamp, SupportEvidence
from lerobot.policies.pi0.stage8_binding import decide, mentions
from lerobot.sensors.sensor import SensorSample

STROKE = RUNS / "b601-role-validation-20261201/release_stroke.json"


def _hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _frame(root, uid, marker, metadata):
    episode = metadata["episode_uid"]
    path = root / "teacher" / episode / "frames.jsonl"
    with path.open("rb") as f:
        row, *tail = [json.loads(line) for line in islice(f, marker, marker + 6)]
    row["next_frames"] = tail
    if row["frame_index"] != marker or not int(float(metadata["stable_start"])) <= marker < int(
        float(metadata["stable_stop_exclusive"])
    ):
        raise ValueError("Paired support observation does not identify the archived annotated frame")
    if metadata["uncertain_placement"].lower() != "false":
        raise ValueError("Ambiguous support annotation")
    cameras = row["cameras"]
    for name in ("front", "wrist"):
        clock = cameras[name]
        if not 0 <= clock["timestamp_ns"] <= clock["arrival_timestamp_ns"] <= row["decision_anchor_ns"]:
            raise ValueError("Camera unavailable at this recorded frame")
    return row, {
        "run_uid": uid,
        "episode_uid": episode,
        "frame_index": marker,
        "camera_clocks": cameras,
        "frame_table": str(path),
        "frame_table_sha256": _hash(path),
        "video_files": {str(v): _hash(v) for v in sorted((root / "videos").glob("*/*/*.mp4"))},
        "support_state": "supported",
        "annotation": "retrospective_independent_dual_camera_review",
        "annotation_file": str(ANN),
        "annotation_sha256": _hash(ANN),
        "source_ns": min(c["timestamp_ns"] for c in cameras.values()),
        "all_views_arrived_ns": max(c["arrival_timestamp_ns"] for c in cameras.values()),
        "online_support_detector_available": False,
    }


def _decision(row, probability):
    data = row["observation"]
    return decide(
        row["candidate_program"],
        row["instruction"],
        row["track"]["class"],
        row["phase"],
        data["p_ready"],
        probability,
        producer=METHODS[row["method"]],
        completed=data["completed_classes"],
    )


def _offer_arm(owner, obs, route, now):
    status = owner.observe(obs, now)
    if status != "registered":
        raise RuntimeError(status)
    reply = ArmReply(owner.attempt, obs.sequence, obs.captured_ns, "absolute", (route,) * 8)
    return owner.offer(BrainChunk(reply), now)


def _setup(owner, memory, row, frame, decision):
    # The question begins in an already-held state. A shared documented clear/contact preload prepares
    # that state locally; these three fixture samples are not observations of the archived grasp.
    anchor = frame["decision_anchor_ns"]
    arm = tuple(frame["state_deg"][:6])
    jaw = frame["state_deg"][-1]
    attempt = Attempt(
        "conditional_release_replay", 0, row["source_teacher_only"]["run_uid"], 0, row["track"]["id"]
    )
    start = anchor - 4 * PERIOD_NS
    owner.activate(attempt, None, now_ns=start)
    receipts = []
    for i, force in enumerate((0.0, 0.5, 0.5)):
        at = start + (i + 1) * PERIOD_NS
        obs = Observation(attempt, i, at, arm)
        _offer_arm(owner, obs, arm, at)
        initial = decision.to_portable(
            SourceStamp(attempt, i, at, at + owner.limits.command_ttl_ns, row["method"]),
            mode="position_follow",
        )
        # Named common setup grants the grasp once; the actual release permission is never set here.
        owner.offer_portable(
            replace(
                initial,
                intent="grasp" if i == 0 else "hold",
                mode="position_follow" if i < 2 else "force_feedback",
                grasp_probability=1.0 if i == 0 else None,
                release_probability=None,
            ),
            at,
        )
        sample = SensorSample(at, i, {"left.normal_force": force, "right.normal_force": force}, at)
        receipt = owner.tick(
            at,
            scheduled_ns=at,
            arm_deg=arm,
            gripper_deg=jaw,
            feedback_ns=at,
            tactile=(sample,),
            observed_object=attempt.object_id,
            submit=memory.submit,
        )
        receipts.append(receipt.source)
    if receipts != ["position_wait", "contact_reset", "force_feedback"]:
        raise RuntimeError(f"Shared held-state setup failed: {receipts} / {owner.fault_reason}")
    return attempt, receipts


def replay_release(row, frame, support_info, first_open_travel, condition):
    """Test one frozen language readout and one named evidence condition, using the real Owner gates."""
    semantic_at = frame["decision_anchor_ns"]
    if row["observation"]["source_ns"] != semantic_at or row["phase"] != "hold":
        raise ValueError("Mismatched source or inactive held stage")
    native = _decision(row, row["observation"]["p_support"])
    if asdict(native) != row["raw"]:
        raise ValueError("Replay did not reproduce the archived frozen language readout")
    use_label = condition not in {"native_visual", "permission_withheld"}
    permission_input = (
        float(support_info["support_state"] == "supported") if use_label else row["observation"]["p_support"]
    )
    current = _decision(row, permission_input)
    mem = MemoryActuator()
    owner = HandoverCoordinator(FrozenB2(DEFAULT_FOLDER), on_fault=mem.on_fault)
    scope, setup = _setup(owner, mem, row, frame, native)
    now = semantic_at
    arm = tuple(frame["state_deg"][:6])
    obs = Observation(scope, frame["frame_index"], semantic_at, arm)
    route = tuple(row["software_owner"]["route_arm_deg"])
    arm_receipt = _offer_arm(owner, obs, route, now)
    lifetime = owner.limits.command_ttl_ns
    stamp = SourceStamp(scope, obs.sequence, semantic_at, semantic_at + lifetime, row["method"])
    source = support_info["source_ns"]
    sup_stamp = SourceStamp(
        scope, obs.sequence, source, source + lifetime, "retrospective_dual_camera_observer"
    )
    if condition == "stale_support":
        sup_stamp = replace(sup_stamp, valid_until_ns=now - 1)
    evidence = (
        SupportEvidence(sup_stamp, "unsupported" if condition == "unsupported" else "supported")
        if condition not in {"native_visual", "missing_support"}
        else None
    )
    opening = opening_from_stroke(
        owner, obs, replace(stamp, producer="shared_train8_opening"), first_open_travel
    )
    scope_refs = [m.name for m in mentions(row["instruction"], VOCAB)]
    packet, adaptation = held_packet(
        current,
        stamp,
        row["instruction"],
        scope_refs,
        support=evidence,
        opening=None if condition == "no_opening_action" else opening,
    )
    if condition == "expired_packet":
        # The message was generated on time, but arrived one nanosecond after its declared lifetime.
        packet = replace(packet, stamp=replace(packet.stamp, valid_until_ns=semantic_at))
        now = semantic_at + 1
    before = owner.action_history[-1].gripper_deg
    offer = owner.offer_portable(packet, now)
    pending = replace(obs, sequence=obs.sequence + 1, captured_ns=now + 1)
    if condition == "observer_assisted":
        # A separate delayed reply of higher sequence, observed before the first write completed.
        assert owner.observe(pending, now + 1) == "registered"
        now += 2
    sample = SensorSample(
        frame["force_timestamp_ns"],
        frame["force_sequence"],
        dict(zip(("left.normal_force", "right.normal_force"), frame["tactile_N"], strict=True)),
        frame["force_arrival_timestamp_ns"],
    )
    receipt = owner.tick(
        now,
        scheduled_ns=semantic_at,
        arm_deg=arm,
        gripper_deg=frame["state_deg"][-1],
        feedback_ns=semantic_at,
        tactile=(sample,),
        observed_object=scope.object_id,
        submit=mem.submit,
    )
    release_strokes = [(q, kind) for _, _, q, kind in mem.submissions if kind == "release"]
    gate_at_decision = dict(owner.last_release_gate)
    post_release = None
    if release_strokes:
        duplicate = owner.offer_portable(packet, now)
        delayed = replace(
            packet,
            stamp=replace(stamp, sequence=pending.sequence, source_ns=pending.captured_ns),
            support=None,
            opening=None,
        )
        refusal = owner.offer_portable(delayed, now)
        post_release = {
            "phase_after_commit": owner.queue.phase,
            "active_force_n": owner.condition,
            "condition_producer": owner.condition_producer,
            "duplicate_receipt": duplicate,
            "pending_pre_release_receipt": refusal,
            "later_ticks": [],
        }
        for other in frame["next_frames"]:
            at = other["decision_anchor_ns"]
            fresh_force = SensorSample(
                other["force_timestamp_ns"],
                other["force_sequence"],
                dict(zip(("left.normal_force", "right.normal_force"), other["tactile_N"], strict=True)),
                other["force_arrival_timestamp_ns"],
            )
            later = owner.tick(
                at,
                scheduled_ns=at,
                arm_deg=tuple(other["state_deg"][:6]),
                gripper_deg=other["state_deg"][-1],
                feedback_ns=at,
                tactile=(fresh_force,),
                observed_object=scope.object_id,
                submit=mem.submit,
            )
            post_release["later_ticks"].append(
                {
                    "frame": other["frame_index"],
                    "receipt": asdict(later),
                    "phase": owner.queue.phase,
                    "active_force_n": owner.condition,
                    "gate": dict(owner.last_release_gate),
                }
            )
        if not (
            post_release["phase_after_commit"] == "released"
            and post_release["active_force_n"] is None
            and duplicate["intent"] == "duplicate_portable"
            and refusal["intent"] == "pre_release_source"
            and any(v["receipt"]["source"] == "release_wait" for v in post_release["later_ticks"])
            and all(
                v["receipt"]["source"] in {"inactive", "release", "release_wait"}
                for v in post_release["later_ticks"]
            )
            and sum(v["receipt"]["source"] == "release" for v in post_release["later_ticks"]) == 1
            and all(v["active_force_n"] is None for v in post_release["later_ticks"])
        ):
            raise RuntimeError(f"Unexpected release cleanup or duplicate action: {post_release}")
    return {
        "method": row["method"],
        "case_id": row["id"],
        "instruction": row["instruction"],
        "condition": condition,
        "frame": frame["frame_index"],
        "run_uid": scope.grasp,
        "shared_observation_sha256": hashlib.sha256(
            json.dumps(row["observation"], sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
        "instruction_and_observation_sha256": row["shared_input_sha256"],
        "held_setup": setup,
        "raw_native": asdict(native),
        "raw_conditioned": asdict(current),
        "semantic_input_support_source": "offline_human_support_annotation"
        if use_label
        else "frozen_stage7_observation_head",
        "native_support_probability": row["observation"]["p_support"],
        "semantic_input_support": permission_input,
        "intent_adaptation": adaptation,
        "packet": packet.to_payload(),
        "owner_offer": offer,
        "owner_release_gate": gate_at_decision,
        "post_release": post_release,
        "arm_offer": arm_receipt,
        "tick": asdict(receipt),
        "last_prior_successful_deg": before,
        "selected_gripper_delta_deg": receipt.gripper_deg - before if receipt.submitted else None,
        "submitted_opening_deg": [q for q, _ in release_strokes],
        "signed_release_travel_close_positive_deg": None
        if not release_strokes
        else owner.limits.close_sign * (release_strokes[0][0] - before),
        "physical_release_observed": None,
        "counterfactual_measured_force_n": None,
    }


def main():
    """Create a read-only replay receipt for both paired support frames and executed counterexamples."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    source_file = PACK / "decisions.json"
    check = read(PACK / "check.json")
    if check["decisions_sha256"] != _hash(source_file):
        raise ValueError("Archived method outputs changed")
    rows = read(source_file)
    archive = read(PACK / "development.json")["archive"]
    with ANN.open(encoding="utf-8-sig", newline="") as f:
        ann = {a["run_uid"]: a for a in csv.DictReader(f)}
    stroke = read(STROKE)
    if set(stroke["train_initial_stroke_lengths"]) & {uid[:8] for uid in archive}:
        raise ValueError("Opening motion uses a development grasp")
    trial_rows = []
    evidence = {}
    for uid, p in archive.items():
        pairs = [
            r
            for r in rows
            if (r["source_teacher_only"] or {}).get("run_uid") == uid and r["pair"] == "supported_permission"
        ]
        markers = {r["source_teacher_only"]["frame"] for r in pairs}
        if len(pairs) != 4 or len(markers) != 1:
            raise ValueError("Each actual frame needs hold/release for both frozen methods")
        if any(r["observation"] != pairs[0]["observation"] for r in pairs):
            raise ValueError("The paired language queries must share the identical recording observation")
        frame, info = _frame((ROOT / p).parents[2], uid, markers.pop(), ann[uid])
        evidence[uid] = info
        for r in pairs:
            for condition in ("native_visual", "observer_assisted"):
                trial_rows.append(
                    replay_release(r, frame, info, stroke["common_stroke_travel_deg"][0], condition)
                )
            if r["id"].endswith("_release"):
                for condition in (
                    "permission_withheld",
                    "missing_support",
                    "unsupported",
                    "stale_support",
                    "expired_packet",
                    "no_opening_action",
                ):
                    trial_rows.append(
                        replay_release(r, frame, info, stroke["common_stroke_travel_deg"][0], condition)
                    )
    for r in trial_rows:
        should_open = r["case_id"].endswith("_release")
        should_open &= r["condition"] == "observer_assisted"
        if bool(r["submitted_opening_deg"]) != should_open:
            raise RuntimeError(
                f"Unexpected action {r['method']} {r['case_id']} {r['condition']}: {r['owner_offer']}, {r['owner_release_gate']}, {r['tick']}"
            )
        if should_open and not r["signed_release_travel_close_positive_deg"] < 0:
            raise RuntimeError("Submission did not open relative to the last successful reference")
    report = {
        "schema": "b601.supported_release_memory_replay/1",
        "scope": "paired archived support frames; controlled held-state setup; memory actuator only",
        "inputs": evidence,
        "language_readout_file": str(source_file),
        "language_readout_sha256": _hash(source_file),
        "shared_motion_file": str(STROKE),
        "shared_motion_sha256": _hash(STROKE),
        "frozen_feedback_sha256": WEIGHT_SHA,
        "implementation_sha256": {
            str(q.relative_to(ROOT)): _hash(q)
            for q in (
                Path(__file__).resolve(),
                Path(__file__).with_name("semantic_release.py").resolve(),
                ROOT / "examples/force_teacher/stage8/handover.py",
                ROOT / "src/lerobot/policies/pi0/stage8_binding.py",
                ROOT / "examples/force_teacher/stage7/coordination_b601_profile.json",
            )
        },
        "rows": trial_rows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "paired_release.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "rows": len(trial_rows),
                "memory_openings": sum(bool(r["submitted_opening_deg"]) for r in trial_rows),
                "report_sha256": _hash(args.out / "paired_release.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
