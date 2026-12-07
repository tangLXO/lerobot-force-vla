"""Read the algorithm's exported conditions and check their v1 handoff to a stationary software Owner."""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import pandas as pd

from lerobot.force_control.async_plan import PERIOD_NS, ArmReply, Attempt, Decision, Observation
from lerobot.force_student.pilot_data import CONTRACT_PATH, load_pilot_data, sha256_file
from lerobot.force_student.task_condition import (
    INTERFACE_VERSION,
    TASK_LATENT_WIDTH,
    FeedbackAction,
    TaskCondition,
    TaskIntent,
)
from lerobot.sensors.sensor import SensorSample

from .coordination import BrainChunk, CoordinationLimits, Coordinator
from .local_runtime import MemoryActuator, ScriptedFeedback

ROOT = Path(__file__).resolve().parents[3]


def exported_intent(row, attempt: Attempt, kind: str) -> TaskIntent:
    """Use the exporter's gated permissions and valid masks. A latent packet reads only the z columns."""
    if kind not in ("C1", "C2"):
        raise ValueError("Expected one of the predicted condition representations")
    condition = None
    if row["condition_valid"]:
        if kind == "C1":
            condition = TaskCondition("C1", target_force_N=float(row["c1_force_N"]))
        else:
            condition = TaskCondition(
                "C2", latent=tuple(float(row[f"z{i}"]) for i in range(TASK_LATENT_WIDTH))
            )
    mode_ok = row["mode_valid"]
    intent = TaskIntent(
        attempt,
        int(row["frame_index"]),
        int(row["source_ns"]),
        row["producer"],
        condition,
        row["requested_mode"] if mode_ok else None,
        float(row["p_grasp"]) if mode_ok else None,
        float(row["p_release"]) if mode_ok else None,
    )
    return TaskIntent.from_payload(intent.to_payload())


def inspect_row(row, episode, kind, origin):
    tick = episode.ticks.iloc[int(row["frame_index"])]
    if (row["run_uid"], row["episode_uid"], int(row["source_ns"])) != (
        episode.run_uid,
        episode.episode_uid,
        int(tick.decision_anchor_ns),
    ):
        raise ValueError("Prediction does not match the frozen observation")
    # The externally assigned object identity scopes the Owner; it is never a model feature.
    attempt = Attempt(f"pilot:{episode.run_uid}", 1, episode.episode_uid, 0, str(tick.object_id))
    intent = exported_intent(row, attempt, kind)
    ns = intent.source_ns
    owner = Coordinator(ScriptedFeedback())
    if owner.activate(attempt, None, now_ns=ns) != "activated":
        raise ValueError("Could not activate the recorded identity")
    arm = tuple(float(tick[f"arm_{i}_deg"]) for i in range(6))
    if owner.observe(Observation(attempt, intent.sequence, ns, arm), ns) != "registered":
        raise ValueError("Could not register the original observation")
    status = owner.offer_intent(intent, ns)
    return {
        "origin": origin,
        "run_uid": episode.run_uid,
        "episode_uid": episode.episode_uid,
        "frame": intent.sequence,
        "source_ns": ns,
        "producer": intent.producer,
        "routing_object": attempt.object_id,
        "predicted_object": row["predicted_object"],
        "requested_mode": intent.mode,
        "p_grasp": intent.grasp_probability,
        "p_release": intent.release_probability,
        "condition": intent.to_payload()["condition"],
        "owner": status,
        "grasp_authorized": owner.queue.grasp_allowed(ns),
        "owner_phase": owner.queue.phase,
        "ordinary_submissions": len(owner.action_history),
    }


class ExportedAction:
    """Return one genuine exported model prediction only on its original, matching observation."""

    def __init__(self, sample, intent):
        self.sample, self.intent = sample, intent

    def reset(self):
        self.calls = 0

    def predict(self, context):
        if (
            context.now_ns != self.intent.source_ns
            or context.condition != self.intent.condition
            or context.q_prev_sent_deg != self.sample["previous_submitted_deg"]
            or context.gripper_deg != self.sample["current_measured_deg"]
        ):
            raise ValueError("Exported action cannot be attributed to this Owner observation")
        self.calls += 1
        return FeedbackAction(self.sample["predicted_delta_close_deg"])


def inspect_action(sample, episode, rows, limits):
    intent = TaskIntent.from_payload(sample["intent"])
    ns, seq, attempt = intent.source_ns, intent.sequence, intent.attempt
    tick = episode.ticks.iloc[seq]
    if (
        (episode.run_uid, episode.episode_uid, int(tick.decision_anchor_ns))
        != (sample["run_uid"], attempt.grasp, ns)
        or sample["previous_submitted_deg"] != tick.q_prev_sent_deg
        or sample["current_measured_deg"] != tick.q_measured_deg
        or sample["close_sign"] != limits.close_sign
    ):
        raise ValueError("Published candidate and recorded Owner frame differ")
    earlier = rows.loc[rows.source_ns.le(ns - 2 * PERIOD_NS)].iloc[-1]
    old = exported_intent(earlier, attempt, intent.condition.kind)
    feedback, actuator = ExportedAction(sample, intent), MemoryActuator()
    owner = Coordinator(feedback, limits=limits, on_fault=actuator.on_fault)
    if owner.activate(attempt, None, now_ns=old.source_ns) != "activated":
        raise ValueError("Could not activate candidate check")

    def register(entry):
        arm_tick = episode.ticks.iloc[entry.sequence]
        arm = tuple(float(arm_tick[f"arm_{axis}_deg"]) for axis in range(6))
        if (
            owner.observe(Observation(attempt, entry.sequence, entry.source_ns, arm), entry.source_ns)
            != "registered"
        ):
            raise ValueError("Could not register example observation")
        return ArmReply(attempt, entry.sequence, entry.source_ns, "absolute", (arm,) * 5)

    old_arm = register(old)
    # The original sample starts in hold. Keep only the earlier exported condition and inject the grant.
    condition_only = replace(old, mode=None, grasp_probability=None, release_probability=None)
    if owner.offer(BrainChunk(old_arm, intent=condition_only), old.source_ns)["intent"] != "accepted":
        raise ValueError("Earlier condition was not accepted")
    if owner.offer_permission(Decision(attempt, old.sequence, "grasp", True), old.source_ns) != "accepted":
        raise ValueError("Explicit setup grant failed")
    previous = sample["previous_submitted_deg"]
    for i, pressure in enumerate((0.0, limits.contact_force_threshold_N * 2)):
        time_ns = ns - (2 - i) * PERIOD_NS
        stimulus = SensorSample(
            time_ns,
            int(tick.force_sequence) - 2 + i,
            {"left.normal_force": pressure, "right.normal_force": pressure},
            time_ns,
        )
        setup = owner.tick(
            time_ns,
            scheduled_ns=time_ns,
            arm_deg=old_arm.arm_deg[0],
            gripper_deg=previous,
            feedback_ns=time_ns,
            gripper_sequence=int(tick.grip_rx_seq) - 2 + i,
            tactile=(stimulus,),
            submit=actuator.submit,
        )
        if not setup.submitted or setup.source != ("position_wait", "contact_reset")[i]:
            raise ValueError(f"Could not establish explicit setup: {setup}")

    arm = register(intent)
    status = owner.offer(BrainChunk(arm, intent=intent), ns)
    sensor = SensorSample(
        int(tick.force_timestamp_ns),
        int(tick.force_sequence),
        {"left.normal_force": float(tick.force_left_N), "right.normal_force": float(tick.force_right_N)},
        int(tick.force_arrival_timestamp_ns),
    )
    result = owner.tick(
        ns,
        scheduled_ns=ns,
        arm_deg=arm.arm_deg[0],
        gripper_deg=float(tick.q_measured_deg),
        feedback_ns=min(int(tick[f"arm_{i}_rx_ns"]) for i in range(6)),
        gripper_feedback_ns=int(tick.grip_rx_ns),
        gripper_sequence=int(tick.grip_rx_seq),
        tactile=(sensor,),
        submit=actuator.submit,
    )
    if not (
        status["intent"] == "accepted"
        and result.submitted
        and result.source == "force_feedback"
        and feedback.calls == 1
        and len(actuator.submissions) == 3
        and not actuator.faults
    ):
        raise ValueError(f"Action example did not reach simulated feedback submission: {status}, {result}")
    actual = owner.action_history[-1]
    diff = abs(float(result.gripper_deg) - sample["predicted_candidate_deg"])
    if not math.isclose(diff, 0.0, abs_tol=1e-10):
        raise ValueError(f"Example's candidate changed in the recorded safety envelope: {diff}")
    return {
        "run_uid": episode.run_uid,
        "frame": seq,
        "source_ns": ns,
        "model": sample["local_model"],
        "mode": intent.mode,
        "p_grasp": intent.grasp_probability,
        "p_release": intent.release_probability,
        "prior_condition_frame": old.sequence,
        "manual_prior_grasp_grant": True,
        "release_reference_supplied": False,
        "source": result.source,
        "submitted": result.submitted,
        "predicted_delta_close_deg": sample["predicted_delta_close_deg"],
        "submitted_delta_close_deg": actual.delta_close_deg,
        "predicted_candidate_deg": sample["predicted_candidate_deg"],
        "submitted_target_deg": actual.gripper_deg,
        "absolute_difference_deg": diff,
        "owner_status": status,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/b601_stage7_engineering/coordination_semantics.json"
    )
    args = parser.parse_args()
    contract = args.root / CONTRACT_PATH
    table = contract.parent / "semantics/conditions.parquet"
    examples = contract.parent / "condition_actions/interface_examples.json"
    published_actions = json.loads(examples.read_bytes())
    metadata = {ep["run_uid"]: ep for ep in json.loads(contract.read_bytes())["episodes"]}
    predictions = pd.read_parquet(table)
    records, actions, missing_control = [], [], None
    for episode in load_pilot_data(args.root):
        if episode.split != "dev":
            continue
        rows = predictions.loc[predictions.run_uid.eq(episode.run_uid)].sort_values("frame_index")
        if len(rows) != len(episode.ticks) or not rows.split.eq("dev").all():
            raise ValueError("Development episode is incomplete or has a different split")
        valid = rows.mode_valid & rows.condition_valid
        first = rows.iloc[0]
        first_grant = rows.loc[valid & rows.p_grasp.ge(0.5) & rows.p_release.lt(0.5)].iloc[0]
        for sample, name in ((first, "first_frame"), (first_grant, "first_predicted_grasp_without_release")):
            for kind in ("C1", "C2"):
                records.append(inspect_row(sample, episode, kind, name))
        if missing_control is None:
            changed = first_grant.copy()
            changed["mode_valid"] = False
            missing_control = inspect_row(changed, episode, "C2", "synthetic_mask_on_real_grant")
        manifest = metadata[episode.run_uid]["files"]["teacher_manifest"]
        manifest_path = args.root / manifest["path"]
        if sha256_file(manifest_path) != manifest["sha256"]:
            raise ValueError("Candidate safety configuration differs from frozen recording")
        limits = CoordinationLimits.from_run_config(
            json.loads(manifest_path.read_bytes())["provenance"]["run_config"]
        )
        for sample in published_actions:
            if sample["run_uid"] == episode.run_uid:
                actions.append(inspect_action(sample, episode, rows, limits))
    if len(records) != 8:
        raise ValueError("Expected two conditions on two frames of each of the two development episodes")
    if len(actions) != 4 or len({(a["run_uid"], a["model"]) for a in actions}) != 4:
        raise ValueError("Expected both published action heads on each development episode")
    report = {
        "interface_version": INTERFACE_VERSION,
        "contract_sha256": sha256_file(contract),
        "condition_export_sha256": sha256_file(table),
        "export_rows": len(predictions),
        "export_missing_mode": int((~predictions.mode_valid).sum()),
        "export_missing_condition": int((~predictions.condition_valid).sum()),
        "setup": "Each row starts an independent pre-contact Owner at zero simulated delivery delay; no actuator tick.",
        "rows": records,
        "missing_mode_control": missing_control,
        "action_examples_sha256": sha256_file(examples),
        "action_setup": "Each example starts from its published previous submitted angle. An earlier real condition, an independent artificial grant and two synthetic pre-contact/reset ticks establish hold. Sample-time state, tactile, intent and model delta are from the recording/export. The six-axis reference holds the measured pose.",
        "model_action_submissions": actions,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
