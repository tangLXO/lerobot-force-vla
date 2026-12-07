"""Replay separately attributed conditions and real adapter forecasts through a shared frozen S5 and Owner."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lerobot.force_control.async_plan import PERIOD_NS, ArmReply, Decision, Observation
from lerobot.force_student.multiscale_feedback import checkpoint_path, encode_feedback, load_real_policy
from lerobot.force_student.pilot_data import load_pilot_data
from lerobot.force_student.portable_feedback import FeedbackContract, PortableTask, predict_explicit_batch
from lerobot.force_student.task_condition import TaskCondition, TaskIntent
from lerobot.sensors.sensor import SensorSample

from ...force_student.stage8_multiscale import real_batch
from ..stage7.coordination import BrainChunk, CoordinationLimits
from ..stage7.local_runtime import MemoryActuator
from .adapters import AdapterChunk, MockDeltaAdapter
from .adapters_local import ROOT
from .adapters_replay import DEFAULT_OUT, array_hash, recorded
from .handover import HandoverCoordinator


def sha(path):
    """Hash local immutable research artifacts and implementation files."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stored_chunk(out, key, obs):
    """Reload the just-generated live output only against its byte-identical recorded input."""
    directory = out / key
    receipt = json.loads((directory / "receipt.json").read_bytes())
    sample = next(r for r in receipt["samples"] if r["frame"] == obs.source.sequence)
    identity = receipt["identity"]
    path = directory / f"frame_{obs.source.sequence:04d}.npz"
    assert sha(path) == sample["output_file_sha256"] and sample["source_ns"] == obs.source.captured_ns
    assert sample["language"] == obs.instruction and sample["measured_state_hash"] == array_hash(obs.state)
    assert sample["camera_rgb8_sha256"] == {k: array_hash(v) for k, v in obs.images.items()}
    with np.load(path, allow_pickle=False) as pack:
        np.testing.assert_array_equal(pack["measured_state_deg"], obs.state)
        gripper = tuple(pack["gripper_deg"].tolist())
        return AdapterChunk(
            obs.source,
            identity["model_id"],
            identity.get("weight_sha256", identity["version"]),
            pack["raw"],
            identity.get("encoding", "mock incremental radians"),
            tuple(map(tuple, pack["arm_deg"].tolist())),
            gripper or None,
            sample["period_ns"],
        )


class PairedFeedback:
    """One frozen S5 instance and one real native-tactile batch shared across all backbone trials."""

    def __init__(self, batch):
        """Bind one recorded causal batch to one native frozen model instance."""
        self.batch = batch
        self.model = load_real_policy(ROOT, "S5", 42)
        self.reset()

    def reset(self):
        """Reset task state between independent software cases."""
        self.message = None
        self.calls = []

    def predict(self, context):
        """Verify physical context before using the public force-conditioned inference path."""
        assert (
            self.message is not None
            and context.condition.target_force_N == self.message.condition.target_force_N
        )
        assert abs(context.gripper_deg * context.close_sign - self.batch.measured_close_deg[0]) < 1e-5
        assert abs(context.q_prev_sent_deg * context.close_sign - self.batch.prev_command_close_deg[0]) < 1e-5
        np.testing.assert_allclose(
            [context.current_force.left_N, context.current_force.right_N], self.batch.force_now[0]
        )
        action = predict_explicit_batch(
            self.model,
            "S5",
            self.batch,
            self.message,
            active=self.active,
            now_ns=context.now_ns,
            owner_feedback=context.phase == "force_feedback",
        )
        self.calls.append(action.delta_close_deg)
        return action


def condition_for(tick, row, attempt, kind, ttl):
    """Publish the numerical field only; the setup grip grant remains a separately identified fixture."""
    assert tick.run_uid == row.run_uid and tick.episode_uid == row.episode_uid
    assert tick.frame_index == row.frame_index and tick.decision_anchor_ns == row.source_ns
    if kind == "C0":
        goal, producer, attribution = (
            tick.force_target_effective_N,
            "recorded_teacher_oracle",
            "recorded_teacher_target",
        )
    else:
        assert row.condition_valid
        goal, producer, attribution = row.c1_force_N, row.producer, "stage7_numeric_regression"
    old = TaskIntent(
        attempt,
        int(tick.frame_index),
        int(row.source_ns),
        producer,
        TaskCondition(kind, float(goal)),
        None,
        None,
        None,
    )
    portable = PortableTask.from_stage7(old, valid_until_ns=old.source_ns + ttl, origin=attribution)
    return old, PortableTask.from_payload(portable.to_payload())


def trial(chunk, ticks, conditions, feedback, kind, controlled, early_mock=None):
    """Use two explicit simulated setup ticks and check which source actually reaches the single Owner."""
    source = chunk.source
    attempt = source.attempt
    ns = source.captured_ns
    arm = source.arm_deg
    limits = CoordinationLimits.recorded_b601()
    actuator = MemoryActuator()
    owner = HandoverCoordinator(
        feedback,
        limits=limits,
        on_fault=actuator.on_fault,
        feedback_contract=FeedbackContract("S5:B2_s42", "delta_deg_per_decision"),
    )
    previous = float(ticks[457].q_prev_sent_deg)
    origin = int(ticks[455].decision_anchor_ns)
    assert owner.activate(attempt, None, now_ns=min(origin, ns - 2 * PERIOD_NS)) == "activated"
    feedback.active = attempt
    early = Observation(attempt, 455, origin, arm)
    assert owner.observe(early, origin) == "registered"
    setup_arm = ArmReply(attempt, 455, origin, "absolute", (arm,) * 8)
    assert owner.offer(BrainChunk(setup_arm), origin)["arm"] == "accepted"
    mock_condition = kind == "mock_C1"
    if mock_condition:
        old = early_mock.model_intent
        assert old.source_ns == origin and old.sequence == 455 and old.attempt == attempt
    else:
        old, _ = condition_for(ticks[455], conditions[455], attempt, kind, limits.command_ttl_ns)
    assert owner.offer_intent(old, origin, oracle=kind == "C0")["intent"] == "accepted"
    if not mock_condition:
        assert owner.offer_permission(Decision(attempt, 455, "grasp", True), origin) == "accepted"
    for i, pressure in enumerate((0.0, 2 * limits.contact_force_threshold_N)):
        t = int(ticks[455 + i].decision_anchor_ns)
        sensor = SensorSample(t, i, {"left.normal_force": pressure, "right.normal_force": pressure}, t)
        result = owner.tick(
            t,
            scheduled_ns=ns - (2 - i) * PERIOD_NS,
            arm_deg=arm,
            gripper_deg=previous,
            feedback_ns=t,
            gripper_sequence=i,
            tactile=(sensor,),
            submit=actuator.submit,
        )
        assert result.submitted and result.source == ("position_wait", "contact_reset")[i], result
    assert owner.observe(source, ns) == "registered"
    own = chunk.portable_task(valid_until_ns=ns + limits.command_ttl_ns)
    if mock_condition:
        assert own.condition.kind == "C1" and own.stamp.producer == chunk.model_id
        feedback.message = external = own
    else:
        assert own.condition is None and own.grasp_probability is None and own.release_probability is None
        _, external = condition_for(ticks[457], conditions[457], attempt, kind, limits.command_ttl_ns)
        feedback.message = chunk.external_task(external, now_ns=ns)
    status = owner.offer_portable(external, ns, oracle=kind == "C0")
    assert status["intent"] == "accepted", status
    proposal = (
        BrainChunk(ArmReply(attempt, source.sequence, ns, "absolute", (arm,) * 8))
        if controlled
        else replace(chunk.to_brain_chunk(), intent=None)
    )
    offered = owner.offer(proposal, ns)
    tick = ticks[457]
    sensor = SensorSample(
        int(tick.force_timestamp_ns),
        int(tick.force_sequence),
        {"left.normal_force": float(tick.force_left_N), "right.normal_force": float(tick.force_right_N)},
        int(tick.force_arrival_timestamp_ns),
    )
    result = owner.tick(
        ns,
        scheduled_ns=ns,
        arm_deg=arm,
        gripper_deg=float(tick.q_measured_deg),
        feedback_ns=min(int(getattr(tick, f"arm_{i}_rx_ns")) for i in range(6)),
        gripper_feedback_ns=int(tick.grip_rx_ns),
        gripper_sequence=int(tick.grip_rx_seq),
        tactile=(sensor,),
        submit=actuator.submit,
    )
    if controlled:
        assert (
            offered["arm"] == "accepted"
            and result.submitted
            and result.source == "force_feedback"
            and len(feedback.calls) == 1
        ), (kind, offered, result, feedback.calls, owner.fault_reason)
    return {
        "model_id": chunk.model_id,
        "motion": "common_stationary_reference" if controlled else "actual_adapter_output",
        "semantic_source": external.stamp.producer,
        "condition_origin": external.condition.origin,
        "condition": kind,
        "target_N": external.condition.target_force_N,
        "mode_and_grant_source": "V2 simulated permission and contact fixture"
        if mock_condition
        else "independent simulated prior grant and contact fixture",
        "native_semantic_fields": own.to_payload(),
        "owner_condition_status": status["intent"],
        "arm_status": offered,
        "executed_source_sequence": owner.tracker.diagnostic.get("plan_sequence")
        if result.submitted
        else None,
        "feedback_computations": len(feedback.calls),
        "delta_close_deg": feedback.calls[-1] if feedback.calls else None,
        "owner_source": result.source,
        "owner_reason": result.reason,
        "submitted": result.submitted,
        "submitted_gripper_deg": result.gripper_deg,
        "fault": owner.fault_reason,
        "hardware_commands": 0,
    }


def check_physical_decoding(out):
    """Independently recompute the raw-to-physical mapping and verify source and Owner slot parity."""
    checks = []
    for obs in recorded():
        for backbone in ("V0", "V1", "V2"):
            chunk = stored_chunk(out, backbone, obs)
            directory = out / backbone
            meta = json.loads((directory / "receipt.json").read_bytes())["identity"]
            if backbone == "V0":
                standard = np.asarray(meta["std"], dtype=np.float32)
                mean = np.asarray(meta["mean"], dtype=np.float32)
                physical = chunk.raw * standard + mean + obs.state[:6]
            elif backbone == "V1":
                low, high = (np.asarray(meta[k], dtype=np.float32) for k in ("q01", "q99"))
                physical = (chunk.raw[:, :7] + 1) * (high - low) / 2 + low
            else:
                physical = np.cumsum(np.rad2deg(chunk.raw[::-1].T), axis=0) + obs.state[:6]
            emitted = np.asarray(chunk.arm_deg)
            if chunk.gripper_deg is not None:
                emitted = np.column_stack((emitted, chunk.gripper_deg))
            error = float(np.abs(physical - emitted).max())
            assert error <= 1e-4
            with np.load(directory / f"frame_{obs.source.sequence:04d}.npz") as pack:
                np.testing.assert_array_equal(pack["owner_arm_deg"], chunk.to_arm_reply().arm_deg)
            checks.append(
                {
                    "backbone": backbone,
                    "frame": obs.source.sequence,
                    "max_decode_error_deg": error,
                    "decoded_first_arm_to_measured_max_deg": float(
                        np.abs(emitted[0, :6] - obs.state[:6]).max()
                    ),
                }
            )
    return checks


def main(out=DEFAULT_OUT):
    """Check the current artifacts and run the agreed cross-backbone conditions."""
    torch.set_num_threads(1)
    decoding = check_physical_decoding(out)
    observation = next(o for o in recorded() if o.source.sequence == 457)
    src_uid = "59db3149-aa21-4f5c-bcf7-ed3586188990"
    ep = next(e for e in load_pilot_data(ROOT) if e.run_uid == src_uid)
    batch, table = real_batch(ep)
    batch = batch.take(np.flatnonzero(table.frame_index.to_numpy() == 457))
    assert len(batch.anchor_ns) == 1 and batch.anchor_ns[0] == observation.source.captured_ns
    ticks = {int(row.frame_index): row for row in ep.ticks.iloc[455:458].itertuples()}
    all_conditions = pd.read_parquet(ROOT / "outputs/b601_algorithm_stage7/semantics/conditions.parquet")
    rows = all_conditions[all_conditions.run_uid.eq(src_uid) & all_conditions.frame_index.isin(ticks)]
    conditions = {int(r.frame_index): r for r in rows.itertuples()}
    golden = json.loads((ROOT / "outputs/b601_algorithm_stage7/data/interface_c0.json").read_bytes())
    assert golden["run_uid"] == src_uid and golden["intent"]["attempt"]["grasp"] == ep.episode_uid
    assert (
        golden["intent"]["source_ns"] == observation.source.captured_ns
        and golden["intent"]["condition"]["target_force_N"] == ticks[457].force_target_effective_N
    )
    feedback = PairedFeedback(batch)
    checkpoint = checkpoint_path(ROOT, "S5", 42)
    files = {
        "weights": checkpoint,
        "contact_encoder": ROOT / "src/lerobot/force_student/multiscale_feedback.py",
        "weights_and_normalization_loader": ROOT / "src/lerobot/force_student/pilot_experiment.py",
        "portable_contract": ROOT / "src/lerobot/force_student/portable_feedback.py",
        "execution": Path(__file__).with_name("handover.py"),
        "base_owner": Path(__file__).parents[1] / "stage7/coordination.py",
    }
    hashes = {k: sha(v) for k, v in files.items()}
    trials = []
    missing_alignment = []
    for model in ("V0", "V1", "V2"):
        chunk = stored_chunk(out, model, observation)
        for artifact in ("actual_c1", "actual_c2", "synthetic_release"):
            task = PortableTask.from_payload(
                json.loads((ROOT / f"outputs/b601_stage8_algorithm/portable/{artifact}.json").read_bytes())
            )
            try:
                chunk.external_task(task, now_ns=observation.source.captured_ns)
            except ValueError:
                missing_alignment.append(
                    {"model": model, "example": artifact, "reason": "other source/grasp"}
                )
            else:
                raise AssertionError("A different observation's condition was accepted")
        for kind in ("C0", "C1"):
            for controlled in (True, False):
                trials.append(trial(chunk, ticks, conditions, feedback, kind, controlled))
        assert hashes == {k: sha(v) for k, v in files.items()}
    mock_adapter = MockDeltaAdapter(slots=7, predicted_target_N=4.5)
    native_mock = mock_adapter.predict(observation)
    early_mock = mock_adapter.predict(next(recorded((455,))))
    trials.append(trial(native_mock, ticks, conditions, feedback, "mock_C1", False, early_mock))
    for kind in ("C0", "C1"):
        deltas = [
            r["delta_close_deg"]
            for r in trials
            if r["condition"] == kind and r["motion"] == "common_stationary_reference"
        ]
        assert len(deltas) == 3 and len(set(deltas)) == 1
    raw_feature = encode_feedback(batch, "S5")
    receipt = {
        "physical_batch_frame": 457,
        "source_uid": src_uid,
        "split": ep.split,
        "bytes_sha256": hashes,
        "source_and_decoder_checks": decoding,
        "weight_path": str(checkpoint.resolve()),
        "models_loaded_for_feedback": 1,
        "local_input_shape": list(raw_feature.shape),
        "interface": "1.1.0",
        "legacy_input_interface": "1.0.0",
        "published_unrelated_samples_rejected": missing_alignment,
        "actual_external_c1_grasp_probability_not_used_as_setup_grant": float(conditions[457].p_grasp),
        "trials": trials,
        "hardware_commands": 0,
    }
    (out / "shared_feedback.json").write_text(
        json.dumps(receipt, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    print(
        [
            (
                r["model_id"],
                r["condition"],
                r["motion"],
                r["arm_status"],
                r["owner_source"],
                r["delta_close_deg"],
            )
            for r in trials
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    main(parser.parse_args().out)
