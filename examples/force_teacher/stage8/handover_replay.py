"""No-device checks of the v1.1 handoff with an action-responsive plant and published messages."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from examples.force_student.stage8_feedback_protocol import PROFILES
from examples.force_teacher.stage7.coordination import BrainChunk, PositionReference
from examples.force_teacher.stage7.local_b2 import DEFAULT_FOLDER, WEIGHT_SHA, FrozenB2
from lerobot.force_control.async_plan import PERIOD_NS, ArmReply, Attempt, Observation
from lerobot.force_student.contact_simulation import RAW_NS, ContactBatch, SimSettings, Trial
from lerobot.force_student.portable_feedback import (
    FORCE_DEFINITION,
    FeedbackContract,
    OpeningReference,
    PortableCondition,
    PortableTask,
    SourceStamp,
    SupportEvidence,
)
from lerobot.force_student.task_condition import FeedbackAction, TaskCondition
from lerobot.sensors.sensor import SensorSample

from .handover import HandoverCoordinator

ROOT = Path(__file__).resolve().parents[3]
ARM = (0.0, -60.0, -75.0, 0.0, 0.0, 0.0)


class LoggedFeedback:
    def __init__(self, inner=None):
        self.inner = inner
        self.reset_count = 0
        self.contexts = []

    def reset(self):
        self.reset_count += 1
        if self.inner is not None:
            self.inner.reset()

    def observe(self, context):
        self.contexts.append(context)
        if self.inner is not None:
            self.inner.observe(context)

    def predict(self, context):
        return self.inner.predict(context) if self.inner is not None else FeedbackAction(0.0)


def register(owner, seq, now, *, plan=True):
    obs = Observation(owner.attempt, seq, now, ARM)
    if owner.observe(obs, now) != "registered":
        raise ValueError("Could not register local observation")
    if plan:
        status = owner.offer(BrainChunk(ArmReply(obs.attempt, seq, now, "absolute", (ARM,) * 50)), now)
        if status["arm"] != "accepted":
            raise ValueError(status)
    return obs


def stamp(obs, producer, ttl=200_000_000):
    return SourceStamp(obs.attempt, obs.sequence, obs.captured_ns, obs.captured_ns + ttl, producer)


def message(
    obs,
    *,
    intent=None,
    mode=None,
    grasp=None,
    release=None,
    condition=None,
    support=None,
    opening=None,
    ttl=200_000_000,
):
    return PortableTask(
        stamp(obs, "scripted_intent", ttl),
        "exercise",
        intent,
        mode,
        grasp,
        release,
        condition,
        support,
        opening,
    )


def grasp_plant(kind):
    profile = next(p for p in PROFILES if p.name == "dev_firm")
    plant = ContactBatch([Trial(profile, 3.0, 0, 17)], SimSettings(ticks=75), initial_gap_deg=1.0)
    model = LoggedFeedback(FrozenB2(DEFAULT_FOLDER))
    owner = HandoverCoordinator(model, feedback_contract=FeedbackContract("B2_s42", "delta_deg_per_decision"))
    scope = Attempt("simulated_transfer", 1, "trial-1", 0, "simulated_object")
    initial = int(plant.observation().anchor_ns[0]) - PERIOD_NS
    owner.activate(scope, None, now_ns=initial)
    target = 3.0
    held = 0
    changed = False
    open_count = 0
    rows = []
    for frame in range(70):
        batch = plant.observation()
        ns = int(batch.anchor_ns[0])
        condition = PortableCondition("C1", "scripted_force", target, FORCE_DEFINITION)
        obs = register(owner, frame, ns)
        phase = owner.queue.phase
        relative = False
        status = {}
        if phase == "hold" and held == 5 and not changed:
            revised = replace(scope, revision=2)
            target = 4.0
            condition = replace(condition, target_force_N=target)
            revision = message(obs, intent="update_target", condition=condition)
            revision = replace(revision, stamp=replace(revision.stamp, attempt=revised))
            status["revision"] = owner.update_target(revision, now_ns=ns)
            if status["revision"] != "target_updated":
                raise ValueError(status)
            scope = revised
            obs = register(owner, frame, ns)
            changed = True
        if phase == "approach":
            status.update(
                owner.offer_portable(
                    message(obs, intent="grasp", mode="position_follow", grasp=1.0, condition=condition), ns
                )
            )
            ref = PositionReference(scope, frame, ns, (float(plant.reference[0]) + 0.6,) * 6)
            status["reference"] = owner.offer_reference(ref, ns)
        elif phase == "hold" and held < 10:
            status.update(
                owner.offer_portable(
                    message(obs, intent="hold", mode="force_feedback", condition=condition), ns
                )
            )
        elif phase == "hold" and held in (10, 11):
            anchor = owner.source_anchor(obs)
            if anchor is None:
                raise ValueError("Missing actual reference")
            evidence = SupportEvidence(stamp(obs, "simulated_table_event"), "supported")
            opening = None
            if held == 10 or kind == "absolute":
                end = anchor.gripper_deg + (2.0 if held == 10 else -4.0)
                opening = OpeningReference(
                    stamp(obs, "scripted_position_provider"), anchor.gripper_deg, end, 1
                )
            status.update(
                owner.offer_portable(
                    message(
                        obs,
                        intent="release",
                        mode="position_follow",
                        release=1.0,
                        support=evidence,
                        opening=opening,
                    ),
                    ns,
                )
            )
            relative = held == 11 and kind == "relative"
            if relative:
                status["relative_action"] = owner.offer_relative_open(
                    stamp(obs, "scripted_increment_provider"),
                    delta_close_deg=-4.0,
                    anchor_submit_ns=anchor.now_ns,
                    anchor_gripper_deg=anchor.gripper_deg,
                    now_ns=ns,
                )
        raw = [
            SensorSample(
                int(t),
                int(t) // RAW_NS,
                {"left.normal_force": float(pair[0]), "right.normal_force": float(pair[1])},
                int(arr),
            )
            for pair, t, arr, ok in zip(
                batch.force[0],
                batch.force_time_ns[0],
                batch.force_arrival_ns[0],
                batch.force_mask[0],
                strict=True,
            )
            if ok
        ]
        before_q = float(plant.q[0])
        receipt = {}

        def submit(_arm, q, source, *, receipt=receipt):
            accepted = plant.advance(np.array([q - plant.reference[0]]))
            receipt.update(
                requested_deg=q,
                actual_deg=float(accepted["reference"][0]),
                source=source,
                simulated_q_deg=float(accepted["q"][0]),
                simulated_force_n=float(accepted["force"][0]),
            )
            return bool(
                accepted["active"][0]
                and not accepted["clipped"][0]
                and abs(receipt["actual_deg"] - q) < 1e-10
            )

        result = owner.tick(
            ns,
            scheduled_ns=ns,
            arm_deg=ARM,
            gripper_deg=float(batch.measured_close_deg[0]),
            feedback_ns=ns - 1_000_000,
            gripper_feedback_ns=int(batch.position_time_ns[0, -1]),
            tactile=raw,
            submit=submit,
        )
        rows.append(
            {
                "tick": frame,
                "before": phase,
                "source": result.source,
                "result": result.reason,
                "revision": scope.revision,
                "target_n": target,
                "measured_before_deg": before_q,
                "state_before_n": float(batch.force_now[0].mean()),
                "status": status,
                "receipt": receipt,
                "gate": dict(owner.last_release_gate) if phase in ("hold", "released") else None,
            }
        )
        if not result.submitted:
            break
        held += int(phase == "hold")
        open_count += int(phase == "released")
        if open_count >= 5:
            break
    return {
        "setup": "B601 limits and 50 Hz memory submissions to A ContactBatch; support and action sources are independent explicit fixtures.",
        "profile": asdict(profile),
        "seed": 17,
        "feedback_checkpoint": WEIGHT_SHA,
        "representation": kind,
        "source_counts": dict(Counter(x["source"] for x in rows)),
        "fault": owner.fault_reason,
        "ticks": rows,
    }


def published(directory):
    records = []
    for name in ("actual_c1", "actual_c2", "synthetic_release"):
        task = PortableTask.from_payload(json.loads((directory / f"{name}.json").read_bytes()))
        scope = task.stamp.attempt
        c = task.condition
        model = LoggedFeedback()
        owner = HandoverCoordinator(
            model,
            feedback_contract=FeedbackContract(
                "input_fixture", "delta_deg_per_decision", c.space if c else None
            ),
        )
        ns = task.stamp.source_ns
        owner.activate(
            scope,
            TaskCondition("C0", 3.0) if name == "synthetic_release" else None,
            now_ns=ns - 3 * PERIOD_NS,
        )

        def tick(t, force, q, *, owner=owner):
            sensor = SensorSample(t, t, {"left.normal_force": force, "right.normal_force": force}, t)
            return owner.tick(
                t,
                scheduled_ns=t,
                arm_deg=ARM,
                gripper_deg=q,
                feedback_ns=t,
                tactile=(sensor,),
                submit=lambda *_: True,
            )

        if name == "synthetic_release":
            first = register(owner, task.stamp.sequence - 2, ns - 3 * PERIOD_NS)
            owner.offer_portable(
                message(first, intent="grasp", mode="position_follow", grasp=1.0), first.captured_ns
            )
            tick(first.captured_ns, 0.0, task.opening.anchor_submitted_deg)
            tick(ns - 2 * PERIOD_NS, 0.3, task.opening.anchor_submitted_deg)
            tick(ns - PERIOD_NS, 0.3, task.opening.anchor_submitted_deg)
        register(owner, task.stamp.sequence, ns)
        status = owner.offer_portable(task, ns)
        result = tick(
            ns,
            0.3 if name == "synthetic_release" else 0.0,
            task.opening.anchor_submitted_deg if task.opening else -125.0,
        )
        records.append(
            {
                "sample": name,
                "version": task.interface_version,
                "status": status,
                "mode": task.mode,
                "intent": task.intent,
                "condition_origin": c.origin if c else None,
                "latent_space": asdict(c.space) if c and c.space else None,
                "grasp_probability": task.grasp_probability,
                "release_probability": task.release_probability,
                "source": result.source,
                "submitted": result.submitted,
                "target_deg": result.gripper_deg,
                "gate": owner.last_release_gate,
                "setup_grant_and_contact": name == "synthetic_release",
            }
        )
    return records


def stage7_replay_evidence():
    folder = ROOT / "outputs/b601_stage7_engineering/deployment/b2_shared"
    bottle_path, toy_path = folder / "b2_7816e7b8.json", folder / "b2_9d6d8602.json"
    bottle = json.loads(bottle_path.read_bytes())
    toy = json.loads(toy_path.read_bytes())
    permit = next(p for p in bottle["network"] if p["status"].get("release") == "accepted")
    tick = next(
        t
        for t in bottle["ticks"]
        if t["start_ns"] <= permit["consumed_ns"] <= t["start_ns"] + t["loop_ms"] * 1e6
    )
    fault = next(t for t in toy["ticks"] if t["reason"] == "command_tracking_error")
    return {
        "bottle": {
            "receipt_sha256": hashlib.sha256(bottle_path.read_bytes()).hexdigest(),
            "slot": tick["slot"],
            "source_sequence": permit["sequence"],
            "absolute_reference_deg": permit["reference_at_delivery_deg"],
            "previous_submitted_deg": tick["previous_submitted_deg"],
            "close_positive_difference_deg": permit["reference_at_delivery_deg"]
            - tick["previous_submitted_deg"],
            "actually_submitted_source": tick["source"],
        },
        "toy": {
            "receipt_sha256": hashlib.sha256(toy_path.read_bytes()).hexdigest(),
            "slot": fault["slot"],
            "previous_submitted_deg": fault["previous_submitted_deg"],
            "recorded_measured_deg": fault["gripper_measured_deg"],
            "tracking_error_deg": abs(fault["previous_submitted_deg"] - fault["gripper_measured_deg"]),
            "tracking_limit_deg": toy["summary"]["tracking_error_limit_deg"],
            "submitted": fault["submitted"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/b601_stage8_engineering/handover/results.json"
    )
    args = parser.parse_args()
    simulations = [grasp_plant(kind) for kind in ("relative", "absolute")]
    examples = published(ROOT / "outputs/b601_stage8_algorithm/portable")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "prior_recorded_evidence": stage7_replay_evidence(),
                "published": examples,
                "response_simulations": simulations,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf8",
    )
    for s in simulations:
        print(s["representation"], s["source_counts"], s["fault"])
    print([(s["sample"], s["status"], s["source"]) for s in examples])


if __name__ == "__main__":
    main()
