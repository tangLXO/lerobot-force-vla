"""Run source-bound gripper decisions through the B601 Handover Owner and a memory actuator."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter_ns

from examples.force_teacher.stage7.coordination import BrainChunk, PositionReference
from examples.force_teacher.stage7.local_b2 import DEFAULT_FOLDER, WEIGHT_SHA, FrozenB2
from examples.force_teacher.stage7.local_runtime import MemoryActuator
from examples.force_teacher.stage8.handover import HandoverCoordinator, route_gate
from examples.force_teacher.stage8.handover_replay import ARM
from lerobot.force_control.async_plan import PERIOD_NS, ArmReply, Attempt, Observation
from lerobot.force_student.portable_feedback import (
    FeedbackContract,
    OpeningReference,
    PortableTask,
    SourceStamp,
    SupportEvidence,
)
from lerobot.sensors.sensor import SensorSample

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/b601_gate_20261204/window1"


class ReplayFeedback(FrozenB2):
    """Timestamp the original numeric input immediately before the frozen model reads it."""

    consumed_at = None

    def input_for(self, ctx):
        features = super().input_for(ctx)
        self.consumed_at = (ctx.now_ns, perf_counter_ns(), float(features[0, self.slots.index("task_force")]))
        return features


class Replay:
    """Single scheduling thread. Observations, task proposals and successful writes keep separate identities."""

    def __init__(self, case, method, start, object_id="bottle"):
        self.case, self.method = case, method
        self.model = ReplayFeedback(DEFAULT_FOLDER)
        self.accepted_at = None
        self.memory = MemoryActuator()
        self.owner = HandoverCoordinator(
            self.model,
            feedback_contract=FeedbackContract("B2_s42", "delta_deg_per_decision"),
            on_fault=self.memory.on_fault,
        )
        self.owner.activate(Attempt(case, 0, case, 0, object_id), None, now_ns=start - PERIOD_NS)
        self.rows = []
        self.packet = None

    def step(
        self,
        frame,
        now,
        measured,
        samples,
        decision=None,
        *,
        arm=ARM,
        scheduled=None,
        observed_object=None,
        support=None,
        open_delta=None,
        follow=None,
        old=None,
        oracle=False,
        ttl=None,
        cancel=False,
        gripper_feedback_ns=None,
        arm_feedback_ns=None,
        route_arm=None,
        predicted_object=None,
    ):
        owner = self.owner
        obs = Observation(owner.attempt, frame, now, arm)
        status = {"observation": owner.observe(obs, now)}
        previous = owner.action_history[-1].gripper_deg if owner.action_history else measured
        stamp = SourceStamp(
            obs.attempt if predicted_object is None else replace(obs.attempt, object_id=predicted_object),
            frame,
            now,
            now + (owner.limits.command_ttl_ns if ttl is None else ttl),
            "execution_oracle" if oracle else self.method,
        )
        packet = None
        histories_preserved = None
        if cancel:
            packet = PortableTask(stamp, None, "cancel", None, None, None, None)
            status["decision"] = owner.offer_portable(packet, now)
        elif decision is not None:
            evidence = (
                SupportEvidence(replace(stamp, producer="independent_replay_support"), support)
                if support
                else None
            )
            anchor = owner.source_anchor(obs)
            opening = None
            if open_delta is not None and anchor is not None:
                opening = OpeningReference(
                    replace(stamp, producer="shared_replay_opening"),
                    anchor.gripper_deg,
                    anchor.gripper_deg + owner.limits.close_sign * open_delta,
                    owner.limits.close_sign,
                )
            packet = PortableTask.from_gate(
                stamp, **decision, support=evidence, opening=opening, oracle=oracle
            )
            history = tuple(owner.action_history), tuple(owner.gripper_history)
            status["decision"] = route_gate(owner, packet, now_ns=now, oracle=oracle)
            if packet.condition and (
                status["decision"].get("intent") == "accepted"
                or status["decision"].get("revision") == "target_updated"
            ):
                self.accepted_at = (now, perf_counter_ns())
            if status["decision"].get("revision") == "target_updated":
                histories_preserved = history == (tuple(owner.action_history), tuple(owner.gripper_history))
                obs = replace(obs, attempt=owner.attempt)
                status["reobserve"] = owner.observe(obs, now)
            self.packet = packet
        if old is not None:
            status["cached_decision"] = route_gate(owner, old, now_ns=now, oracle=oracle)
            old_arm = ArmReply(
                old.stamp.attempt, old.stamp.sequence, old.stamp.source_ns, "absolute", (arm,) * 8
            )
            status["cached_arm"] = owner.offer(BrainChunk(old_arm), now)
            status["cached_position"] = owner.offer_reference(
                PositionReference(
                    old.stamp.attempt, old.stamp.sequence, old.stamp.source_ns, (previous + 1,) * 8
                ),
                now,
            )
        reply = ArmReply(obs.attempt, frame, now, "absolute", (route_arm or arm,) * 8)
        status["arm"] = owner.offer(BrainChunk(reply), now)
        if follow is not None:
            status["follow"] = owner.offer_reference(
                PositionReference(obs.attempt, frame, now, (follow,) * 8), now
            )
        before = owner.execution_state(now)
        submitted_at = None

        def submit(axes, jaw, source):
            nonlocal submitted_at
            accepted = self.memory.submit(axes, jaw, source)
            submitted_at = perf_counter_ns()
            return accepted

        result = owner.tick(
            now,
            scheduled_ns=now if scheduled is None else scheduled,
            arm_deg=arm,
            gripper_deg=measured,
            feedback_ns=now if arm_feedback_ns is None else arm_feedback_ns,
            gripper_feedback_ns=gripper_feedback_ns,
            tactile=samples,
            observed_object=observed_object,
            submit=submit,
        )
        consumed = None
        accept_to_consume = consume_to_submit = accepted_source = None
        if self.model.consumed_at and self.model.consumed_at[0] == now:
            _, wall, consumed = self.model.consumed_at
            if self.accepted_at:
                accepted_source, accepted_wall = self.accepted_at
                accept_to_consume = (wall - accepted_wall) / 1e6
            if submitted_at is not None:
                consume_to_submit = (submitted_at - wall) / 1e6
        safety = owner.last_safety_decision
        latest = owner.measured_force[1] if owner.measured_force and owner.measured_force[0] == now else None
        row = {
            "case_id": self.case,
            "method": self.method,
            "frame": frame,
            "source_ns": now,
            "packet": packet.to_payload() if packet else None,
            "receipts": status,
            "before": before,
            "after": owner.execution_state(now),
            "selected_source": result.source,
            "result": asdict(result),
            "execution_channel": ("FORCE" if result.source == "force_feedback" else "POSITION")
            if result.submitted
            else None,
            "previous_submitted_or_initial_deg": previous,
            "position_reference_deg": follow,
            "release_qualified": owner.last_release_gate.get("now_ns") == now
            and owner.last_release_gate.get("reason") == "qualified_release",
            "measured_deg": measured,
            "measured_force_N": latest.mean_N if latest else None,
            "bc_input_target_N": consumed,
            "accepted_condition_source_ns": accepted_source,
            "accept_to_consume_replay_ms": (now - accepted_source) / 1e6
            if accepted_source is not None
            else None,
            "accept_to_consume_host_ms": accept_to_consume,
            "consume_to_memory_submit_host_ms": consume_to_submit,
            "safety": asdict(safety[1]) if safety and safety[0] == now else None,
            "histories_preserved_on_revision": histories_preserved,
            "release_gate": dict(owner.last_release_gate),
            "hardware_commands": 0,
        }
        self.rows.append(row)
        return row


def oracle_decision(intent, target=None, stage="approach", grasp=None, release=None):
    return {
        "gripper_intent": intent,
        "target_force_N": target,
        "target_valid": target is not None,
        "subtask_ref": stage,
        "grasp_probability": grasp,
        "release_probability": release,
        "origin": "execution_oracle",
    }


def oracle_runs():
    start = 1_000_000_000
    all_rows = []
    for case in (
        "cycle",
        "missing_sensor",
        "condition_expiry",
        "permit_expiry",
        "cancel",
        "cancel_before_contact",
        "missing_target",
        "withdraw_pending_release",
        "withdraw_at_contact",
        "lost_support",
        "release_write_expired",
        "decision_expired",
        "zero_tasks",
        "long_open",
        "invalid_sensor",
    ):
        rig = Replay(case, "execution_oracle", start)

        def run(frame, measured, force, decision=None, *, rig=rig, **kwargs):
            now = start + frame * PERIOD_NS
            samples = (
                ()
                if force is None
                else (
                    SensorSample(now, frame, {"left.normal_force": force, "right.normal_force": force}, now),
                )
            )
            return rig.step(frame, now, measured, samples, decision, oracle=True, **kwargs)

        pos = oracle_decision("POSITION")
        grip = oracle_decision("GRIP", 3.0, "grasp", grasp=1.0)
        release = oracle_decision("RELEASE", stage="put_down", release=1.0)
        run(0, -120.0, 0.0, pos)
        if case == "zero_tasks":
            for value, valid, expected in (
                (0.0, False, "An invalid target must be null"),
                (0.0, True, "explicit_zero_force_task_unsupported"),
            ):
                try:
                    run(
                        1 if not valid else 2,
                        -120.0,
                        0.0,
                        {**grip, "target_force_N": value, "target_valid": valid},
                    )
                except ValueError as exc:
                    assert str(exc) == expected and len(rig.memory.submissions) == 1
                    rig.rows[-1].setdefault("rejected_inputs", []).append(
                        {"target_force_N": value, "target_valid": valid, "reason": str(exc)}
                    )
                else:
                    raise AssertionError("Zero incorrectly accepted as a grip target")
        elif case == "cancel_before_contact":
            run(1, -120.0, 0.0, grip)
            row = run(2, -120.0, 0.0, cancel=True, old=rig.packet)
            assert row["result"]["reason"] == "task_cancelled" and not row["result"]["submitted"]
        elif case == "withdraw_at_contact":
            run(1, -120.0, 0.0, grip)
            row = run(2, -120.0, 0.4, release)
            assert row["before"]["release_requested"] and not row["before"]["grasp_permit_live"]
            assert not row["result"]["submitted"] and not row["after"]["feedback_active"]
        elif case == "missing_target":
            row = run(1, -120.0, 0.0, oracle_decision("GRIP", grasp=1.0), follow=-119.0)
            assert row["selected_source"] == "position_wait" and not row["before"]["target_valid"]
        elif case == "permit_expiry":
            run(1, -120.0, 0.0, grip, ttl=1)
            row = run(2, -120.0, 0.4, old=rig.packet)
            assert not row["result"]["submitted"] and "authorization" in row["result"]["reason"]
        else:
            row = run(1, -120.0, 0.0, grip, follow=-119.0)
            assert (
                row["selected_source"] == "position"
                and row["before"]["target_valid"]
                and not row["before"]["feedback_active"]
            )
            # The jaw has moved ahead of the successful command. Keep the command reference.
            q = row["result"]["gripper_deg"]
            row = run(2, q + 0.75, 0.4)
            assert (
                row["selected_source"] == "contact_reset"
                and row["result"]["gripper_deg"] == q
                and row["measured_deg"] != q
            )
            row = run(3, q, 0.6, grip)
            assert row["bc_input_target_N"] == 3.0
            if case == "invalid_sensor":
                t = start + 4 * PERIOD_NS
                sample = SensorSample(t, 4, {"left.normal_force": float("nan")}, t)
                row = rig.step(4, t, q, (sample,), grip, oracle=True)
                assert row["result"]["reason"] == "invalid_tactile" and row["measured_force_N"] is None
            elif case == "long_open":
                initial = rig.owner.action_history[-1].gripper_deg
                endpoint = initial - 30.0
                for frame in range(4, 26):
                    prev = rig.owner.action_history[-1].gripper_deg
                    row = run(
                        frame,
                        prev,
                        0.4 if prev != endpoint else 0.0,
                        release,
                        support="supported",
                        open_delta=endpoint - prev,
                    )
                    if row["after"]["release_completed_ns"]:
                        break
                assert (
                    frame > 14
                    and row["after"]["release_completed_ns"]
                    and row["result"]["gripper_deg"] == endpoint
                )
            elif case == "missing_sensor":
                row = run(4, q, None, grip)
                assert row["result"]["reason"] == "missing_tactile" and not row["result"]["submitted"]
            elif case == "condition_expiry":
                old = rig.packet
                for frame in range(4, 15):
                    row = run(frame, q, 0.4, old=old)
                    if rig.owner.fault_reason:
                        break
                assert (
                    frame == 14
                    and row["result"]["reason"] == "task_condition_expired"
                    and not row["result"]["submitted"]
                )
            elif case == "cancel":
                row = run(4, q, 0.4, cancel=True, old=rig.packet)
                assert not row["result"]["submitted"] and row["result"]["reason"] == "task_cancelled"
            elif case == "withdraw_pending_release":
                run(4, q, 0.4, release, support="unsupported", open_delta=-3.0)
                row = run(5, q, 0.4, oracle_decision("GRIP", release=0.0), support="supported")
                assert (
                    row["execution_channel"] == "FORCE"
                    and not row["before"]["release_requested"]
                    and row["accepted_condition_source_ns"] == start + 3 * PERIOD_NS
                )
                row = run(6, q, 0.4, pos, support="supported")
                assert row["execution_channel"] == "FORCE" and row["bc_input_target_N"] == 3
            elif case == "lost_support":
                run(4, q, 0.4, release, support="supported", open_delta=-4.0)
                row = run(5, q, 0.4, grip, support="unsupported")
                assert (
                    not row["result"]["submitted"]
                    and row["result"]["reason"] == "support_lost_during_release"
                )
            elif case in ("release_write_expired", "decision_expired"):
                t = start + 4 * PERIOD_NS
                if case == "release_write_expired":
                    clock = iter((t, t + 2, t + 3))
                    rig.owner.clock_ns = lambda clock=clock: next(clock)
                    row = run(4, q, 0.4, release, support="supported", open_delta=-3.0, ttl=1)
                    assert row["result"]["reason"] == "position_reference_expired_before_submit"
                else:
                    rig.owner.clock_ns = lambda t=t: t + PERIOD_NS
                    row = run(4, q, 0.4, grip)
                    assert "expired" in row["result"]["reason"] or "stale" in row["result"]["reason"]
                assert not row["result"]["submitted"]
            else:
                early = rig.packet
                for frame, target in enumerate((5.0, 3.0, 5.0, 3.0), 4):
                    decision = oracle_decision("GRIP", target, f"hold_{frame}", grasp=0.8)
                    row = run(frame, q, 0.0 if frame == 5 else 0.4, decision, old=early)
                    assert row["bc_input_target_N"] == target and row["histories_preserved_on_revision"]
                    assert row["receipts"]["cached_arm"]["arm"] == "wrong_attempt"
                    repack = replace(early, stamp=replace(rig.packet.stamp, attempt=rig.owner.attempt))
                    status = route_gate(rig.owner, repack, now_ns=row["source_ns"], oracle=True)
                    row["receipts"]["repackaged_old_source"] = status
                    assert status["intent"] == "retarget_source_already_consumed"
                    q = row["result"]["gripper_deg"]
                hold = oracle_decision("GRIP", 3.0, "hold_7", release=0.95)
                row = run(8, q, 0.4, hold, support="supported", open_delta=-3.0)
                assert row["execution_channel"] == "FORCE" and not row["before"]["release_permit_live"]
                late = rig.packet
                row = run(9, q, 0.4, release, support="unsupported", open_delta=-3.0)
                assert row["before"]["release_requested"] and row["selected_source"] == "force_feedback"
                q = row["result"]["gripper_deg"]
                row = run(10, q, 0.4, release, support="supported", open_delta=-3.0)
                assert (
                    row["selected_source"] == "release"
                    and row["after"]["open_submitted_ns"]
                    and row["after"]["release_completed_ns"] is None
                )
                assert (
                    row["result"]["gripper_deg"] < row["previous_submitted_or_initial_deg"]
                    and not row["after"]["target_valid"]
                )
                row = run(11, q, 0.4, release, support="supported", open_delta=-3.0, old=late)
                assert (
                    row["selected_source"] == "release"
                    and row["receipts"]["cached_decision"]["intent"] != "accepted"
                )
                row = run(12, row["result"]["gripper_deg"], 0.0)
                assert (
                    row["selected_source"] == "release_wait"
                    and row["after"]["release_completed_ns"] == row["source_ns"]
                )
        all_rows.extend(rig.rows)
    return all_rows


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")


def write_event_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = None
        for row in rows:
            packet = row["packet"] or {}
            decision = row["receipts"].get("decision", {})
            state = row["before"]
            data = {
                "case": row["case_id"],
                "schedule": row.get("schedule", "oracle_fixture"),
                "method": row["method"],
                "frame": row["frame"],
                "source_ns": row["source_ns"],
                "predicted_intent": row.get("proposed_intent", packet.get("gripper_intent")),
                "sent_intent": packet.get("gripper_intent") or packet.get("intent"),
                "sent_target_N": (packet.get("condition") or {}).get("target_force_N"),
                "sent_target_valid": packet.get("target_valid"),
                "accepted_status": decision.get("revision", decision.get("intent")),
                "owner_revision": state["revision"],
                "owner_grip_stage": state["grip_stage"],
                "owner_target_N": state["target_force_N"],
                "condition_live": state["condition_live"],
                "force_active_before": state["feedback_active"],
                "grasp_permit_live": state["grasp_permit_live"],
                "release_requested": state["release_requested"],
                "release_permit_live": state["release_permit_live"],
                "release_qualified": row["release_qualified"],
                "source": row["selected_source"],
                "applied_channel": row["execution_channel"],
                "consumed_N": row["bc_input_target_N"],
                "measured_N": row["measured_force_N"],
                "previous_deg": row["previous_submitted_or_initial_deg"],
                "measured_deg": row["measured_deg"],
                "submitted_deg": row["result"]["gripper_deg"],
                "submitted": row["result"]["submitted"],
                "reason": row["result"]["reason"],
                "clip_flags": ",".join((row["safety"] or {}).get("clip_flags", [])),
                "open_submitted_ns": row["after"]["open_submitted_ns"],
                "release_completed_ns": row["after"]["release_completed_ns"],
            }
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(data))
                writer.writeheader()
            writer.writerow({k: "null" if v is None else v for k, v in data.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--semantic-events",
        type=Path,
        help="Window 2 predictions JSONL; runs all three methods and the oracle",
    )
    args = parser.parse_args()
    rows = oracle_runs()
    write_rows(args.out / "oracle_events.jsonl", rows)
    print(f"{len(rows)} Owner ticks; frozen B2_s42 {WEIGHT_SHA}; actuator=memory")
    if args.semantic_events:
        from examples.force_teacher.gate_recorded_replay import recorded_runs, summarize

        recorded = recorded_runs(args.semantic_events)
        write_rows(args.out / "recorded_events.jsonl", recorded)
        (args.out / "recorded_summary.json").write_text(
            json.dumps(summarize(recorded), allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{len(recorded)} compared ticks")
        write_event_table(args.out / "events.csv", [*rows, *recorded])


if __name__ == "__main__":
    main()
