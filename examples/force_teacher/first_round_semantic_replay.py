"""Stateful, no-device handover replay on a continuous excerpt of one archived development grasp."""

from dataclasses import asdict, replace

import pandas as pd

from examples.force_teacher.stage7.coordination import BrainChunk
from examples.force_teacher.stage7.local_b2 import DEFAULT_FOLDER, WEIGHT_SHA, FrozenB2
from examples.force_teacher.stage7.local_runtime import MemoryActuator
from examples.force_teacher.stage8.handover import HandoverCoordinator
from lerobot.force_control.async_plan import PERIOD_NS, ArmReply, Attempt, Observation
from lerobot.force_student.portable_feedback import PortableTask, SourceStamp
from lerobot.policies.pi0.stage8_binding import mentions
from lerobot.sensors.sensor import SensorSample


def continuous_replay(engine, methods, spec, records, root, archive, *, guarded_methods=()):
    """Replay fresh semantic results, or an explicitly named missing-update counterexample."""
    from stage8_binding_cases import VOCAB

    from examples.force_teacher.semantic_release import held_packet
    from lerobot.policies.pi0.stage_binding_guard import constrain_stage, explicit_stage_slots

    delivery = spec.get("delivery", "fresh_hold_observations")
    if delivery not in {
        "fresh_hold_observations",
        "phase_edges_only",
        "repeat_old_packet",
        "every_observation",
    }:
        raise ValueError(f"Unknown replay delivery mode {delivery}")
    uid = spec["run_uid"]
    vision, ticks = records[uid]
    start, stop = spec["frame_range"]
    ep = str(vision.loc[start].episode_uid)
    sensor_path = (root / archive[uid]).parents[2] / "raw/sensors/gripper_force" / f"{ep}.parquet"
    raw = pd.read_parquet(sensor_path)
    text = spec["instruction"]
    refs = tuple(ref.name for ref in mentions(text, VOCAB))
    runs = {}
    for method, model_name in methods.items():
        memory = MemoryActuator()
        owner = HandoverCoordinator(FrozenB2(DEFAULT_FOLDER), on_fault=memory.on_fault)
        first_time = int(vision.loc[start].source_ns)
        obj = vision.loc[start].predicted_object
        scope = Attempt("archived_stage_transition", 0, uid, 0, obj)
        # Allow the original native samples already visible at the first frame into this diagnostic.
        owner.activate(scope, None, now_ns=first_time - PERIOD_NS)
        last = first_time - PERIOD_NS
        prior_mode = None
        last_packet = None
        accepted_stamp = None
        rows = []
        for frame in range(start, stop):
            source = vision.loc[frame]
            tick = ticks.loc[frame]
            now = int(source.source_ns)
            state = tick["observation.state"]
            arm = tuple(map(float, state[:6]))
            obs = Observation(owner.attempt, frame, now, arm)
            status = {"observe": owner.observe(obs, now)}
            mode = "hold" if source.p_feedback_intent >= 0.5 else "grasp"
            decision = engine.read(
                model_name,
                text,
                source.predicted_object,
                mode,
                float(source.p_grasp_observation_only),
                float(source.p_release_observation_only),
            )
            frozen_readout = decision
            if method in guarded_methods:
                decision = constrain_stage(
                    decision, explicit_stage_slots(text, VOCAB, source.predicted_object)
                )
            stamp = SourceStamp(owner.attempt, frame, now, now + owner.limits.command_ttl_ns, method)
            # Preserve the recorded approach grant schedule. During hold, a newly evaluated source
            # may replenish C1. An old decision, a local actuator tick or an arm packet cannot.
            cancel = frame == spec.get("operator_cancel_frame")
            outgoing = None
            refresh = delivery == "every_observation" or (
                delivery == "fresh_hold_observations" and owner.queue.phase == "hold"
            )
            if cancel:
                packet = PortableTask(stamp, None, "cancel", None, None, None, None)
                outgoing = packet
                status["semantic"] = owner.offer_portable(packet, now)
                if last_packet is not None:
                    status["old_packet_after_cancel"] = owner.offer_portable(last_packet, now)
            elif prior_mode != mode or refresh:
                packet = decision.to_portable(
                    stamp,
                    mode="position_follow"
                    if mode == "grasp" or decision.release_probability >= 0.5
                    else "force_feedback",
                )
                if owner.queue.phase == "hold" and delivery not in {"phase_edges_only", "repeat_old_packet"}:
                    packet, status["held_intent_adapter"] = held_packet(decision, stamp, text, refs)
                prior = owner.condition
                if (
                    owner.queue.phase == "hold"
                    and prior
                    and packet.condition
                    and prior != packet.condition
                    and packet.intent not in {"cancel", "release"}
                ):
                    changed = replace(owner.attempt, revision=owner.attempt.revision + 1)
                    revision = replace(
                        packet,
                        stamp=replace(stamp, attempt=changed),
                        intent="update_target",
                        mode="force_feedback",
                        grasp_probability=None,
                        release_probability=None,
                    )
                    history = tuple(owner.action_history)
                    status["revision"] = owner.update_target(revision, now_ns=now)
                    status["previous_commands_preserved"] = tuple(owner.action_history) == history
                    if status["revision"] == "target_updated":
                        status["superseded_packet"] = owner.offer_portable(last_packet, now)
                        obs = replace(obs, attempt=changed)
                        status["reobserve"] = owner.observe(obs, now)
                        packet = replace(packet, stamp=replace(stamp, attempt=changed))
                status["semantic"] = owner.offer_portable(packet, now)
                if packet.condition is not None and status["semantic"]["intent"] == "accepted":
                    accepted_stamp = packet.stamp
                last_packet = packet
                outgoing = packet
                prior_mode = mode
            elif delivery == "repeat_old_packet" and last_packet is not None:
                status["retransmission"] = owner.offer_portable(last_packet, now)
                outgoing = last_packet
            route = tuple(map(float, tick["action"][:6]))
            status["arm"] = owner.offer(
                BrainChunk(ArmReply(owner.attempt, frame, now, "absolute", (route,))), now
            )
            native = raw[
                (raw.arrival_timestamp_ns > last)
                & (raw.arrival_timestamp_ns <= now)
                & (raw.timestamp_ns <= now)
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
            # Schedule on the original 50 Hz grid; frames whose actual time misses a slot retain that result.
            scheduled = first_time + ((now - first_time) // PERIOD_NS) * PERIOD_NS
            condition_before_tick = owner.condition.target_force_N if owner.condition else None
            result = owner.tick(
                now,
                scheduled_ns=scheduled,
                arm_deg=arm,
                gripper_deg=float(state[-1]),
                feedback_ns=now,
                tactile=samples,
                observed_object=source.predicted_object,
                submit=memory.submit,
            )
            consumed = (
                owner.condition.target_force_N
                if owner.condition and result.submitted and result.source == "force_feedback"
                else None
            )
            rows.append(
                {
                    "frame": frame,
                    "source_ns": now,
                    "semantic_phase": mode,
                    "p_feedback_observed": float(source.p_feedback_intent),
                    "frozen_raw_readout": asdict(frozen_readout),
                    "raw_readout": asdict(decision),
                    "outgoing_packet": outgoing.to_payload() if outgoing is not None else None,
                    "last_accepted_condition_source_ns": accepted_stamp.source_ns if accepted_stamp else None,
                    "last_accepted_condition_expires_ns": accepted_stamp.valid_until_ns
                    if accepted_stamp
                    else None,
                    "owner_condition_n_before_tick": condition_before_tick,
                    "receipt": status,
                    "revision": owner.attempt.revision,
                    "owner_phase": owner.queue.phase,
                    "native_samples": len(samples),
                    "tick": asdict(result),
                    "consumed_feedback_target_n": consumed,
                    "teacher_force_pair_n": tick["observation.tactile"].tolist(),
                    "physical_force_of_prediction_n": None,
                }
            )
            last = now
            if owner.fault_reason:
                break
        runs[method] = {
            "rows": rows,
            "fault": owner.fault_reason,
            "memory_submissions": len(memory.submissions),
        }
    return {
        "scope": "recorded native force and joint replay; counterfactual language; memory actuator only",
        "run_uid": uid,
        "instruction": text,
        "delivery": delivery,
        "operator_cancel_frame": spec.get("operator_cancel_frame"),
        "sensor_path": str(sensor_path.relative_to(root)),
        "feedback_weight": WEIGHT_SHA,
        "methods": runs,
    }
