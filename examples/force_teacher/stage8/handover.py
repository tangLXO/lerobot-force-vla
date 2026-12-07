"""Local B601 Owner extensions for supported release and force-only revisions of a held grasp."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from examples.force_teacher.stage7.coordination import Coordinator, PositionReference, SubmittedAction
from examples.force_teacher.stage7.local_runtime import LocalRuntime, NativeTactileRing
from lerobot.force_control.async_plan import CHUNK_SIZE, PERIOD_NS, Observation
from lerobot.force_student.portable_feedback import (
    FeedbackContract,
    OpeningReference,
    PortableTask,
    SourceStamp,
    SupportEvidence,
    history_reset,
)
from lerobot.force_student.task_condition import TaskIntent


@dataclass(frozen=True)
class _ReleaseReference(PositionReference):
    """All four release inputs must remain fresh until the actual submission."""

    deadline_ns: int = 0
    verified_permission_sequence: int = -1

    def covers_permission(self, sequence):
        return self.verified_permission_sequence == sequence

    def at(self, now_ns, ttl_ns):
        return super().at(now_ns, ttl_ns) if now_ns <= self.deadline_ns else None


@dataclass(frozen=True)
class _Action:
    observation: Observation
    producer: str
    kind: str
    value_deg: float
    source_anchor: SubmittedAction
    deadline_ns: int


def route_gate(owner, message: PortableTask, *, now_ns, oracle=False, update_target=None):
    """Route a decision bound to its ORIGINAL observation. Only the local Owner creates revisions.

    After a successful revision the caller supplies a fresh arm plan scoped to the returned revision.
    A runtime with a native tactile ring supplies its own update_target callback on the scheduling thread.
    """
    if message.gripper_intent is None:
        raise ValueError("Expected an exclusive gate proposal")
    receipt = owner.offer_portable(message, now_ns, oracle=oracle)
    if receipt.get("intent") == "condition_revision_required" and message.gripper_intent == "GRIP":
        revised = replace(owner.attempt, revision=owner.attempt.revision + 1)
        packet = replace(message, stamp=replace(message.stamp, attempt=revised), support=None, opening=None)
        update = owner.update_target if update_target is None else update_target
        receipt["revision"] = update(packet, now_ns=now_ns, oracle=oracle)
    return receipt


class HandoverCoordinator(Coordinator):
    """Only this simulated Owner submits. Measurements and completed writes retain their physical grasp scope."""

    def __init__(self, feedback, *, feedback_contract: FeedbackContract | None = None, **kwargs):
        super().__init__(feedback, **kwargs)
        self.feedback_contract = feedback_contract
        self._revision_ns = self._physical_history_start = -1
        self._retarget = None
        self.measured_force = None
        self._clear_release()

    def _clear_release(self):
        self._release_submitted_ns = None
        self._release_start_measured_deg = None
        self.release_completed_ns = None
        self._grip_stage = None
        self._mode = self._support = self._action = self._endpoint = None
        self._grant_producer = None
        self._explicit_release = self._mode_stamp = self._grant_stamp = self._grasp_stamp = None
        self._portable = self._condition_stamp = None
        self._anchors = {}
        self.last_release_gate = {}

    def execution_state(self, now_ns):
        """Snapshot of the current Owner state. Reading it cannot renew a lease."""
        phase = self.queue.phase if self.queue else None
        target = self.condition.target_force_N if self.condition else None
        grant = self._sources.get(self._release_seq)
        return {
            "revision": self.attempt.revision if self.attempt else None,
            "grip_stage": self._grip_stage,
            "target_force_N": target,
            "target_valid": target is not None,
            "condition_live": self._condition_stamp is not None
            and self._stamp_live(self._condition_stamp, now_ns),
            "feedback_active": phase == "hold",
            "grasp_permit_live": phase == "approach"
            and self.queue.grasp_allowed(now_ns)
            and (self._grasp_stamp is None or self._stamp_live(self._grasp_stamp, now_ns)),
            "release_permit_live": phase in ("hold", "released")
            and grant is not None
            and now_ns <= grant.captured_ns + self.limits.command_ttl_ns
            and (self._grant_stamp is None or self._stamp_live(self._grant_stamp, now_ns)),
            "release_requested": self._explicit_release is not None
            and self._stamp_live(self._explicit_release, now_ns),
            "open_submitted_ns": self._release_submitted_ns,
            "release_completed_ns": self.release_completed_ns,
        }

    def activate(self, attempt, condition, *, now_ns, cycle=0, issued_ns=None):
        if (
            issued_ns is not None
            and isinstance(issued_ns, int)
            and issued_ns < getattr(self, "_revision_ns", -1)
        ):
            return "expired_task"
        if (
            self.attempt is not None
            and self.queue is not None
            and self.queue.phase == "hold"
            and attempt.revision > self.attempt.revision
            and replace(attempt, revision=self.attempt.revision) == self.attempt
        ):
            return "use_target_update_for_same_grasp"
        if (
            self.attempt is not None
            and attempt != self.attempt
            and attempt.owner_epoch == self.attempt.owner_epoch
            and attempt.grasp == self.attempt.grasp
            and (attempt.object_id != self.attempt.object_id or self.queue.phase in ("released", "closed"))
        ):
            return "new_grasp_id_required"
        result = super().activate(attempt, condition, now_ns=now_ns, cycle=cycle, issued_ns=issued_ns)
        if result == "activated":
            self._revision_ns = now_ns
            self._retarget = None
            self._physical_history_start = now_ns
            self._clear_release()
        return result

    def fault(self, reason, now_ns):
        self._clear_release()
        self.condition = self.condition_producer = None
        return super().fault(reason, now_ns)

    def observe(self, observation, now_ns):
        if observation.attempt == self.attempt and observation.captured_ns < self._revision_ns:
            return "prior_revision_observation"
        result = super().observe(observation, now_ns)
        if result == "registered":
            self._anchors = {seq: a for seq, a in self._anchors.items() if seq in self._sources}
            # The source may arrive at the worker after another control tick has already submitted.
            self._anchors[observation.sequence] = next(
                (a for a in reversed(self.action_history) if a.now_ns <= observation.captured_ns), None
            )
        return result

    def source_anchor(self, observation):
        if self._sources.get(observation.sequence) != observation:
            return None
        return self._anchors.get(observation.sequence)

    def _apply_intent(self, intent, now_ns):
        if self._release_submitted_ns is not None:
            if intent.source_ns <= self._release_submitted_ns:
                result = {"intent": "pre_release_source"}
                if intent.release_probability is not None and intent.release_probability < 0.5:
                    result["release"] = self.revoke("release", now_ns)
                return result
            if intent.condition is not None:
                intent = replace(intent, condition=None)
        outcome = super()._apply_intent(intent, now_ns)
        if not self.fault_reason and intent.mode is not None:
            self._mode = intent
            self._mode_stamp = None
            if intent.mode == "force_feedback":
                self._action = self._endpoint = None
        return outcome

    def offer_permission(self, decision, now_ns, *, producer=None):
        if self._release_submitted_ns is not None and decision.allowed and decision.attempt == self.attempt:
            source = self._sources.get(decision.sequence)
            if source and source.captured_ns <= self._release_submitted_ns:
                self._clock(now_ns)
                return "pre_release_source"
        if (
            decision.channel == "release"
            and producer is None
            and getattr(self, "latest_intent", None) is not None
            and self.latest_intent.sequence == decision.sequence
            and self.latest_intent.release_probability is not None
        ):
            producer = self.latest_intent.producer
        if (
            decision.channel == "release"
            and decision.allowed
            and not (isinstance(producer, str) and producer.strip())
        ):
            self._clock(now_ns)
            return "release_permission_producer_required"
        status = super().offer_permission(decision, now_ns)
        if decision.channel == "grasp" and status == "accepted":
            self._grasp_stamp = None
        if decision.channel == "release" and status in ("accepted", "already_released"):
            self._grant_producer = producer if decision.allowed else None
            self._grant_stamp = None
            if status == "already_released":
                self._release_seq = decision.sequence
            if not decision.allowed:
                self._action = self._endpoint = None
        return status

    def revoke(self, channel, now_ns):
        result = super().revoke(channel, now_ns)
        if channel == "release":
            self._grant_producer = self._grant_stamp = self._action = self._endpoint = None
        return result

    def offer_reference(self, reference, now_ns):
        if reference.purpose == "release" and reference.attempt == self.attempt and not self.fault_reason:
            self._clock(now_ns)
            return "release_source_and_anchor_required"
        return super().offer_reference(reference, now_ns)

    def _source_status(self, observation, producer, expires_ns, now_ns):
        self._clock(now_ns)
        if self.fault_reason or observation.attempt != self.attempt:
            return "wrong_attempt"
        if self._sources.get(observation.sequence) != observation:
            return "unknown_or_retimed_source"
        if not isinstance(producer, str) or not producer.strip():
            return "missing_producer"
        ns = observation.captured_ns
        if self._release_submitted_ns is not None and ns <= self._release_submitted_ns:
            return "pre_release_source"
        if type(expires_ns) is not int or not ns <= expires_ns <= ns + self.limits.command_ttl_ns:
            return "invalid_lifetime"
        if now_ns > expires_ns:
            return "expired"
        if self.queue is None or self.queue.phase not in ("hold", "released") or ns <= self._contact_ns:
            return "not_post_contact"
        return None

    def _deadline(self, stamp):
        return min(stamp.valid_until_ns, stamp.source_ns + self.limits.command_ttl_ns)

    def _stamp_live(self, stamp, now_ns):
        return stamp.valid_at(now_ns, self.attempt) and now_ns <= self._deadline(stamp)

    def offer_support(self, support: SupportEvidence, now_ns):
        """The support observer has its own sequence and source timestamp, independent of the VLA RPC."""
        self._clock(now_ns)
        stamp = support.stamp
        if self.fault_reason or stamp.attempt != self.attempt:
            return "wrong_attempt"
        if not self._stamp_live(stamp, now_ns):
            return "expired_or_invalid_support"
        if (
            self._contact_ns is None
            or stamp.source_ns <= self._contact_ns
            or stamp.source_ns < self._revision_ns
        ):
            return "not_post_contact"
        old = self._support
        if old is not None:
            if support == old:
                return "duplicate_support"
            if stamp.source_ns < old.stamp.source_ns or (
                stamp.producer == old.stamp.producer and stamp.sequence < old.stamp.sequence
            ):
                return "superseded_support"
            if stamp.producer == old.stamp.producer and stamp.sequence == old.stamp.sequence:
                return self.fault("conflicting_support_evidence", now_ns).reason
        self._support = support
        if support.state == "unsupported" and self.queue.phase == "released":
            return self.fault("support_lost_during_release", now_ns).reason
        return "accepted"

    def offer_opening(self, opening: OpeningReference, now_ns):
        stamp = opening.stamp
        obs = self._sources.get(stamp.sequence)
        if (
            obs is None
            or obs.attempt != stamp.attempt
            or obs.captured_ns != stamp.source_ns
            or not self._stamp_live(stamp, now_ns)
        ):
            return "unknown_or_stale_opening_source"
        anchor = self.source_anchor(obs)
        if (
            anchor is None
            or type(opening.close_sign) is not int
            or opening.close_sign != self.limits.close_sign
        ):
            return "unknown_release_anchor"
        return self.offer_release_action(
            obs,
            producer=stamp.producer,
            kind="absolute",
            value_deg=opening.target_deg,
            anchor_submit_ns=anchor.now_ns,
            anchor_gripper_deg=opening.anchor_submitted_deg,
            expires_ns=self._deadline(stamp),
            now_ns=now_ns,
        )

    def offer_relative_open(
        self, stamp: SourceStamp, *, delta_close_deg, anchor_submit_ns, anchor_gripper_deg, now_ns
    ):
        """Engineering action provider explicitly supplies a negative delta, never inferred from an absolute target."""
        obs = self._sources.get(stamp.sequence)
        if (
            obs is None
            or obs.attempt != stamp.attempt
            or obs.captured_ns != stamp.source_ns
            or not self._stamp_live(stamp, now_ns)
        ):
            return "unknown_or_stale_opening_source"
        return self.offer_release_action(
            obs,
            producer=stamp.producer,
            kind="relative_open",
            value_deg=delta_close_deg,
            anchor_submit_ns=anchor_submit_ns,
            anchor_gripper_deg=anchor_gripper_deg,
            expires_ns=self._deadline(stamp),
            now_ns=now_ns,
        )

    def offer_portable(self, message: PortableTask, now_ns, *, oracle=False):
        """Consume one source-bound semantic decision on the Owner thread."""
        self._clock(now_ns)
        stamp = message.stamp
        if self.fault_reason or stamp.attempt != self.attempt:
            return {"intent": "wrong_attempt"}
        obs = self._sources.get(stamp.sequence)
        if obs is None or obs.captured_ns != stamp.source_ns or not self._stamp_live(stamp, now_ns):
            return {"intent": "unknown_or_stale_source"}
        if self._portable is not None and stamp.sequence <= self._portable.stamp.sequence:
            if stamp.sequence < self._portable.stamp.sequence:
                return {"intent": "superseded"}
            return {
                "intent": "duplicate_portable" if message == self._portable else "intent_sequence_conflict"
            }
        if message.intent == "cancel":
            return {"intent": self.fault("task_cancelled", now_ns).reason}
        gate = message.gripper_intent
        if gate and self._retarget is not None and stamp.source_ns <= self._retarget.stamp.source_ns:
            return {"intent": "retarget_source_already_consumed"}
        if self._release_submitted_ns is not None and stamp.source_ns <= self._release_submitted_ns:
            # Late pre-release requests cannot start a second stroke. Independent loss of support
            # and an explicit withdrawal still stop a stroke already in progress.
            result = {"intent": "pre_release_source"}
            if message.support and message.support.state == "unsupported":
                result["support"] = self.offer_support(message.support, now_ns)
            if (
                not self.fault_reason
                and gate in (None, "RELEASE")
                and message.release_probability is not None
                and message.release_probability < 0.5
            ):
                result["release"] = self.revoke("release", now_ns)
            return result
        if gate and self._release_submitted_ns is not None and gate != "RELEASE":
            if message.support and message.support.state == "unsupported":
                self.offer_support(message.support, now_ns)
            if not self.fault_reason:
                self.revoke("release", now_ns)
            return {"intent": "grasp_already_released", "release": self.fault_reason}
        c = message.condition
        if gate == "GRIP" and c and self._grip_stage not in (None, message.subtask_ref):
            return {"intent": "condition_revision_required"}
        if c is not None:
            if c.kind == "C0" and not oracle:
                return {"intent": "truth_condition_on_prediction_channel"}
            if (
                c.kind != "C2"
                and not self.limits.target_min_N <= c.target_force_N <= self.limits.target_max_N
            ):
                return {"intent": "invalid_condition"}
            if c.kind == "C2" and self.feedback_contract is None:
                return {"intent": "unbound_latent_space"}
            if self.feedback_contract is not None:
                try:
                    self.feedback_contract.input_value(c)
                except ValueError:
                    return {"intent": "incompatible_feedback_contract"}
            previous = self.condition
            if previous is not None and (
                previous.kind != c.kind
                or previous.target_force_N != c.target_force_N
                or (self.condition_producer is not None and stamp.producer != self.condition_producer)
                or (getattr(previous, "origin", c.origin) != c.origin)
            ):
                return {"intent": "condition_revision_required"}
        if message.intent == "release" and message.mode == "force_feedback":
            return {"intent": "conflicting_release_intent"}
        # Legacy queue processes probabilities only; the original portable condition and semantic intent stay intact.
        mode = message.mode
        grasp, release = message.grasp_probability, message.release_probability
        if gate is not None:
            mode = "force_feedback" if gate == "GRIP" and self.queue.phase == "hold" else "position_follow"
            if gate == "RELEASE" or (gate == "GRIP" and not message.target_valid):
                grasp = 0.0
            if gate != "RELEASE":
                release = 0.0
            elif self.queue.phase == "approach":
                # Record the request and withdraw closing authority immediately.
                # No pre-contact release grant may survive into a future hold.
                release = None
        old = TaskIntent(
            stamp.attempt,
            stamp.sequence,
            stamp.source_ns,
            stamp.producer,
            None,
            mode,
            grasp,
            release,
        )
        result = self.offer_intent(old, now_ns)
        if result.get("intent") != "accepted" or self.fault_reason:
            return result
        self._portable = message
        if gate == "GRIP" and self.queue.phase == "hold" and c is None:
            result["condition"] = "missing_hold_target_not_renewed"
        if mode is not None:
            self._mode_stamp = stamp
        if c is not None and self._release_submitted_ns is None:
            self.condition, self.condition_producer, self._condition_stamp = c, stamp.producer, stamp
            self._grip_stage = message.subtask_ref if gate else None
        elif gate in ("POSITION", "RELEASE") and self.queue.phase == "approach":
            self.condition = self.condition_producer = self._condition_stamp = self._grip_stage = None
        if gate:
            self._explicit_release = stamp if gate == "RELEASE" else None
        if message.intent is not None:
            self._explicit_release = stamp if message.intent == "release" else None
        if message.mode == "force_feedback":
            self._explicit_release = None
        if grasp is not None and result.get("grasp") == "accepted":
            self._grasp_stamp = stamp if grasp >= 0.5 else None
        if release is not None and result.get("release") in (
            "accepted",
            "already_released",
        ):
            self._grant_stamp = stamp if release >= 0.5 else None
        if message.support is not None:
            result["support"] = self.offer_support(message.support, now_ns)
        if message.opening is not None and not self.fault_reason:
            result["opening"] = self.offer_opening(message.opening, now_ns)
        return result

    def offer_release_action(
        self,
        observation,
        *,
        producer,
        kind,
        value_deg,
        anchor_submit_ns,
        anchor_gripper_deg,
        expires_ns,
        now_ns,
    ):
        """Accept a named provider's explicit open delta or newly generated absolute reference."""
        error = self._source_status(observation, producer, expires_ns, now_ns)
        if error:
            return error
        if (
            kind not in ("relative_open", "absolute")
            or type(value_deg) not in (float, int)
            or not math.isfinite(value_deg)
        ):
            return "invalid_release_action"
        if kind == "relative_open" and value_deg >= 0:
            return "delta_must_be_opening"
        anchor = self.source_anchor(observation)
        if (
            anchor is None
            or type(anchor_submit_ns) is not int
            or anchor.now_ns != anchor_submit_ns
            or type(anchor_gripper_deg) not in (float, int)
            or anchor.gripper_deg != anchor_gripper_deg
        ):
            return "unknown_release_anchor"
        action = _Action(observation, producer, kind, float(value_deg), anchor, expires_ns)
        old = self._action
        if old is not None:
            if action == old:
                return "duplicate_release_action"
            if observation.sequence < old.observation.sequence:
                return "superseded_release_action"
            if observation.sequence == old.observation.sequence:
                return self.fault("conflicting_release_actions", now_ns).reason
        continuing = (
            self._release_submitted_ns is not None
            and self._portable
            and self._portable.gripper_intent == "RELEASE"
        )
        if continuing:
            # Fresh authority may renew this fixed stroke. A new relative request must not extend it.
            endpoint = (
                value_deg if kind == "absolute" else anchor.gripper_deg + self.limits.close_sign * value_deg
            )
            if endpoint != self._endpoint or self.release_completed_ns is not None:
                return "release_endpoint_locked"
            if self.limits.close_sign * (endpoint - anchor.gripper_deg) >= 0:
                return "release_endpoint_reached"
            action = replace(action, kind="absolute", value_deg=endpoint)
        else:
            self._endpoint = None
        self._action = action
        return "accepted"

    def _release_goal(self, inputs):
        now, prev = inputs.now_ns, inputs.q_prev_sent_deg
        action, support, mode = self._action, self._support, self._mode
        grant_source = self._sources.get(self._release_seq)
        self.last_release_gate = {
            "now_ns": now,
            "previous_deg": prev,
            "intent_producer": mode.producer if mode else None,
            "permission_producer": self._grant_producer,
            "support_producer": support.stamp.producer if support else None,
            "action_producer": action.producer if action else None,
        }
        if (
            self._explicit_release is None
            or not self._stamp_live(self._explicit_release, now)
            or mode is None
            or mode.mode != "position_follow"
            or mode.source_ns <= self._contact_ns
            or now > mode.source_ns + self.limits.command_ttl_ns
            or (self._mode_stamp is not None and not self._stamp_live(self._mode_stamp, now))
        ):
            return "missing_current_release_intent"
        if (
            grant_source is None
            or self._grant_producer is None
            or now > grant_source.captured_ns + self.limits.command_ttl_ns
            or (self._grant_stamp is not None and not self._stamp_live(self._grant_stamp, now))
        ):
            return "missing_current_release_permission"
        if support is None or support.state != "supported" or not self._stamp_live(support.stamp, now):
            return "missing_current_support"
        continuing = (
            self._release_submitted_ns is not None
            and self._portable
            and self._portable.gripper_intent == "RELEASE"
        )
        if (
            action is None
            or now > action.deadline_ns
            or (action.observation.sequence < self._release_seq and not continuing)
        ):
            return "missing_current_release_action"
        if self._endpoint is None:
            goal = (
                prev + self.limits.close_sign * action.value_deg
                if action.kind == "relative_open"
                else action.value_deg
            )
        else:
            goal = self._endpoint
        self.last_release_gate.update(
            kind=action.kind,
            source_anchor_ns=action.source_anchor.now_ns,
            source_anchor_deg=action.source_anchor.gripper_deg,
            goal_deg=goal,
            opening_at_source=(
                action.kind == "relative_open"
                or self.limits.close_sign * (goal - action.source_anchor.gripper_deg) < 0
            ),
            opening_at_consumption=self.limits.close_sign * (goal - prev) < 0,
        )
        if not self.last_release_gate["opening_at_source"]:
            return "release_target_not_opening"
        if self.limits.close_sign * (goal - prev) >= 0:
            return "release_target_not_opening" if self._endpoint is None else "release_endpoint_reached"
        cfg = self.limits.safety
        low, high = self.limits.gripper_range
        if cfg.soft_q_min_deg is not None:
            low, high = max(low, cfg.soft_q_min_deg), min(high, cfg.soft_q_max_deg)
        if not low <= goal <= high:
            return "release_target_outside_working_range"
        # Resolve once against the actual submission at first eligible consumption; subsequent ticks track one endpoint.
        self._endpoint = goal
        deadline = min(
            action.deadline_ns,
            self._deadline(support.stamp),
            grant_source.captured_ns + self.limits.command_ttl_ns,
            mode.source_ns + self.limits.command_ttl_ns,
            self._deadline(self._explicit_release),
        )
        if self._grant_stamp is not None:
            deadline = min(deadline, self._deadline(self._grant_stamp))
        if self._mode_stamp is not None:
            deadline = min(deadline, self._deadline(self._mode_stamp))
        self._references["release"] = _ReleaseReference(
            self.attempt,
            action.observation.sequence,
            action.observation.captured_ns,
            (goal,) * CHUNK_SIZE,
            "release",
            "independent",
            deadline,
            self._release_seq,
        )
        return "qualified_release"

    def _approach_close_allowed(self, now_ns):
        if self._portable and self._portable.gripper_intent == "POSITION":
            return self._stamp_live(self._portable.stamp, now_ns) and self.queue.grasp_allowed(now_ns)
        if self._portable and self._portable.gripper_intent and not self._portable.target_valid:
            return False
        return super()._approach_close_allowed(now_ns)

    def _candidate(self, inputs, edge_ns, observed_object):
        if (
            self.queue.phase == "approach"
            and self._portable
            and self._portable.gripper_intent
            and not self._portable.target_valid
            and (edge_ns is not None or inputs.force.mean_N >= self.limits.contact_force_threshold_N)
        ):
            return None, None, "contact_without_live_authorization_or_condition"
        if (
            self.queue.phase == "approach"
            and self._grasp_stamp is not None
            and not self._stamp_live(self._grasp_stamp, inputs.now_ns)
        ):
            self.queue.revoke("grasp", inputs.now_ns)
        if self.queue.phase in ("hold", "released"):
            self._references.pop("release", None)
            self.last_release_gate["reason"] = self._release_goal(inputs)
        source, goal, error = super()._candidate(inputs, edge_ns, observed_object)
        if source == "position" and self._portable and self._portable.gripper_intent == "RELEASE":
            return "position_wait", inputs.q_prev_sent_deg, None
        return source, goal, error

    def update_target(self, message: PortableTask, *, now_ns: int, oracle: bool = False):
        """A local supervisor accepts an explicit force-only revision of the same ongoing physical grasp."""
        self._clock(now_ns)
        if self.fault_reason or self.queue is None or self.queue.phase != "hold":
            return "not_holding"
        if message == self._retarget:
            return "duplicate_target_update"
        stamp, condition = message.stamp, message.condition
        revised = stamp.attempt
        boundary = history_reset(self.attempt, revised)
        if (
            type(revised.revision) is not int
            or not boundary.semantic
            or boundary.contact
            or boundary.command
            or revised.revision <= self.attempt.revision
            or replace(revised, revision=self.attempt.revision) != self.attempt
        ):
            return "not_same_grasp_new_revision"
        source = self._sources.get(stamp.sequence)
        if source is None or source.captured_ns != stamp.source_ns:
            return "unknown_target_update_source"
        if (
            message.gripper_intent
            and self._retarget is not None
            and stamp.source_ns <= self._retarget.stamp.source_ns
        ):
            return "retarget_source_already_consumed"
        if self._portable is not None and stamp.sequence < self._portable.stamp.sequence:
            return "superseded_target_update"
        if not stamp.valid_at(now_ns, revised) or now_ns > self._deadline(stamp):
            return "expired_target_update"
        if (
            condition is None
            or (condition.kind == "C0" and not oracle)
            or (
                condition.kind != "C2"
                and not self.limits.target_min_N <= condition.target_force_N <= self.limits.target_max_N
            )
            or (condition.kind == "C2" and self.feedback_contract is None)
            or message.gripper_intent not in (None, "GRIP")
            or message.intent not in (None, "update_target")
            or message.mode not in (None, "force_feedback")
            or any(
                v is not None
                for v in (
                    message.support,
                    message.opening,
                    message.grasp_probability if not message.gripper_intent else None,
                    message.release_probability if not message.gripper_intent else None,
                )
            )
        ):
            return "invalid_force_only_update"
        if self.feedback_contract is not None:
            try:
                self.feedback_contract.input_value(condition)
            except ValueError:
                return "incompatible_feedback_contract"
        previous = self.condition
        self.queue = self.queue.continue_hold(revised, now_ns)
        self.tracker.queue = self.queue
        self.tracker.pending = None
        self.attempt, self.condition, self.condition_producer = revised, condition, stamp.producer
        self._activation_condition, self._retarget, self._revision_ns = condition, message, now_ns
        self.latest_intent = None
        self._last_arm_sequence = self._release_seq = self._last_release_update = -1
        self._permission_updates.clear()
        self._revoked_ns = {"grasp": -1, "release": -1}
        self._sources.clear()
        self._references.clear()
        self._last_observation = None
        self._had_plan = False
        self._clear_release()
        self._condition_stamp = stamp
        if message.gripper_intent:
            self._grip_stage = message.subtask_ref
        try:
            reset_condition = getattr(self.feedback, "on_target_update", None)
            if reset_condition is None and not message.gripper_intent:
                self.feedback.reset()
            elif reset_condition is not None:
                reset_condition(previous, self.condition)
        except Exception as exc:
            return self.fault(f"target_condition_reset_failed:{type(exc).__name__}", now_ns).reason
        return "target_updated"

    def tick(self, now_ns, **kwargs):
        if (
            self.queue is not None
            and self._retarget is not None
            and not self._had_plan
            and not self.fault_reason
            and now_ns - self._revision_ns > self.limits.command_ttl_ns
        ):
            return self.fault("revised_arm_plan_timeout", now_ns)
        if (
            self.queue is not None
            and self.queue.phase == "hold"
            and self._condition_stamp is not None
            and not self._stamp_live(self._condition_stamp, now_ns)
        ):
            return self.fault("task_condition_expired", now_ns)
        before = self.queue.phase if self.queue else None
        submit = kwargs.pop("submit")

        def authorized_submit(arm, gripper, source):
            actual = self.clock_ns() if self.clock_ns else now_ns
            schedule = self._last_scheduled_ns
            if actual >= schedule + PERIOD_NS:
                self.fault("scheduled_tick_expired_before_submit", actual)
                return False
            if not self.tracker.valid_for_submit(self.tracker.pending, actual, self._last_arm_feedback):
                self.fault("expired_before_submit", actual)
                return False
            if source in ("release", "position"):
                ref = self._references.get("release" if source == "release" else "follow")
                if (
                    ref is None
                    or ref.at(actual, self.limits.command_ttl_ns) is None
                    or ((now_ns - ref.source_ns) // PERIOD_NS != (actual - ref.source_ns) // PERIOD_NS)
                ):
                    self.fault("position_reference_expired_before_submit", actual)
                    return False
            previous = self.action_history[-1].gripper_deg if self.action_history else kwargs["gripper_deg"]
            closing_position = source == "position" and self.limits.close_sign * (gripper - previous) > 0
            if source == "release" and self.limits.close_sign * (gripper - previous) >= 0:
                self.fault("release_not_opening_after_safety", actual)
                return False
            if (
                closing_position
                and self._portable
                and self._portable.gripper_intent == "POSITION"
                and not self._stamp_live(self._portable.stamp, actual)
            ):
                self.fault("position_intent_expired_before_submit", actual)
                return False
            if (
                (source == "contact_reset" or closing_position)
                and self._grasp_stamp is not None
                and not self._stamp_live(self._grasp_stamp, actual)
            ):
                self.fault("grasp_permission_expired_before_submit", actual)
                return False
            if (
                (source in ("contact_reset", "force_feedback") or closing_position)
                and self._condition_stamp is not None
                and not self._stamp_live(self._condition_stamp, actual)
            ):
                self.fault("task_condition_expired_before_submit", actual)
                return False
            return submit(arm, gripper, source)

        result = super().tick(now_ns, submit=authorized_submit, **kwargs)
        if before == "hold" and result.source == "release" and result.reason == "submitted_to_simulator":
            self._release_submitted_ns = self.action_history[-1].now_ns
            self._release_start_measured_deg = kwargs["gripper_deg"]
            reset = history_reset(self.attempt, self.attempt, released=True)
            if reset.semantic:
                self.condition = self.condition_producer = self._condition_stamp = self._grasp_stamp = None
                self._grip_stage = None
            if reset.contact:
                self._physical_history_start = now_ns
                self.gripper_history.clear()
            if reset.command:
                first_position_action = self.action_history[-1]
                self.action_history.clear()
                self.action_history.append(first_position_action)
            try:
                self.feedback.reset()
            except Exception as exc:
                self.fault(f"post_release_feedback_reset_failed:{type(exc).__name__}", self._now)
        if (
            self._release_submitted_ns is not None
            and self.release_completed_ns is None
            and result.submitted
            and self._endpoint is not None
            and self._support is not None
            and self._support.state == "supported"
            and self._stamp_live(self._support.stamp, now_ns)
        ):
            # Independent readback after opening. A submitted endpoint alone proves only a command.
            measured_ns = kwargs.get("gripper_feedback_ns")
            if measured_ns is None:
                measured_ns = kwargs["feedback_ns"]
            current = self.measured_force[1]
            if (
                result.gripper_deg == self._endpoint
                and measured_ns > self._release_submitted_ns
                and current is not None
                and current.timestamp_ns > self._release_submitted_ns
                and self.limits.close_sign * (kwargs["gripper_deg"] - self._release_start_measured_deg) < 0
                and self.limits.close_sign * (kwargs["gripper_deg"] - self._endpoint) <= 0
                and max(current.left_N, current.right_N) < self.limits.contact_force_threshold_N
            ):
                self.release_completed_ns = now_ns
        return result

    def _tactile(self, samples, now_ns):
        result = super()._tactile(
            (
                s
                for s in samples
                if min(s.timestamp_ns, s.arrival_timestamp_ns) >= self._physical_history_start
            ),
            now_ns,
        )
        self.measured_force = (now_ns, result[2])
        return result


class HandoverTactileRing(NativeTactileRing):
    def _publishing_scope_matches(self, attempt):
        current = self.attempt
        # Local native samples describe the physical grasp. A same-grasp force change cannot invalidate
        # a still-causal sample acquired just before the change. The original start_ns still applies.
        return (
            current is not None
            and attempt.revision <= current.revision
            and replace(attempt, revision=current.revision) == current
        )

    def discard_before(self, cutoff):
        with self.lock:
            self.start_ns = max(self.start_ns, cutoff)
            retained = tuple(
                s
                for s in self.buffer.snapshot()
                if min(s.timestamp_ns, s.arrival_timestamp_ns) >= self.start_ns
            )
            self.buffer.clear()
            self.buffer.extend(retained)


class HandoverRuntime(LocalRuntime):
    """Use the existing transport and scheduler; a force-only revision rebinds the original native ring."""

    coordinator_class = HandoverCoordinator
    ring_class = HandoverTactileRing

    def __init__(self, *args, feedback_contract=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.owner.feedback_contract = feedback_contract

    def offer_portable(self, message, *, oracle=False):
        if message.gripper_intent:
            return self.route_gate(message, oracle=oracle)
        return self.owner.offer_portable(message, self.clock(), oracle=oracle)

    def route_gate(self, message, *, oracle=False):
        return route_gate(
            self.owner, message, now_ns=self.clock(), oracle=oracle, update_target=self.update_target
        )

    def tick(self, measured, **kwargs):
        before = self.owner.queue.phase if self.owner.queue else None
        result = super().tick(measured, **kwargs)
        if self.owner.fault_reason and self.ring.attempt is not None:
            self.ring.activate(None, self.owner._now)
        elif before == "hold" and result.submitted and result.source == "release":
            HandoverTactileRing.discard_before(self.ring, self.owner._physical_history_start)
        return result

    def update_target(self, message: PortableTask, *, now_ns, oracle=False):
        with self.ring.lock:
            if self.ring.attempt != self.owner.attempt:
                return self.owner.fault("tactile_scope_mismatch", now_ns).reason
            result = self.owner.update_target(message, now_ns=now_ns, oracle=oracle)
            if result == "target_updated":
                self.ring.attempt = self.owner.attempt
                self.sequence = 0
                self.last_accepted_sequence = -1
                self.last_progress_ns = now_ns
                self.waiting_for_link = False
        return result
