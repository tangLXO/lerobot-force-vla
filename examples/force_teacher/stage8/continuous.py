"""Schedule canonical six-axis chunks on the Owner clock. Permissions are delivered on arrival."""

from __future__ import annotations

import math
from collections.abc import Mapping, Set
from dataclasses import dataclass
from numbers import Real

from lerobot.force_control.async_plan import CHUNK_SIZE, PERIOD_NS, ArmReply, ArmSlot, Attempt, Observation

VALID_PLAN_RESULTS = frozenset(("staged", "duplicate", "out_of_order", "expired"))


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _ordered(values):
    return not isinstance(values, (str, bytes, bytearray, Mapping, Set)) and hasattr(values, "__getitem__")


def _axes(row):
    return _numbers(row, 6)


def _numbers(values, count):
    try:
        return _ordered(values) and len(values) == count and all(_number(x) for x in values)
    except TypeError:
        return False


def valid_arm_rows(rows):
    try:
        return _ordered(rows) and 0 < len(rows) <= CHUNK_SIZE and all(_axes(row) for row in rows)
    except TypeError:
        return False


def _valid_reference(reference, arm_rows):
    if reference is None:
        return True
    try:
        return _numbers(reference, len(arm_rows))
    except TypeError:
        return False


def commit_local_arm(tracker, command, feedback, *, scheduled_ns, submit_ns):
    """Commit a software arm proposal only inside both the real local tick and its original plan slot."""
    if (
        type(scheduled_ns) is not int
        or type(submit_ns) is not int
        or not 0 <= scheduled_ns <= submit_ns < scheduled_ns + PERIOD_NS
    ):
        return "outside_local_tick"
    if not tracker.valid_for_submit(command, submit_ns, feedback):
        return "local_candidate_expired"
    return "submitted" if tracker.finish(command, command.positions, submit_ns) else "local_candidate_expired"


@dataclass(frozen=True)
class Plan:
    source: Observation
    actions: tuple[tuple[float, ...], ...]

    @property
    def end(self):
        return self.source.captured_ns + len(self.actions) * PERIOD_NS

    def slot(self, now):
        i = (now - self.source.captured_ns) // PERIOD_NS
        if 0 <= i < len(self.actions):
            return ArmSlot(self.source, i, self.source.captured_ns + i * PERIOD_NS, self.actions[i])
        return None

    def reply(self):
        return ArmReply(
            self.source.attempt, self.source.sequence, self.source.captured_ns, "absolute", self.actions
        )


class ContinuousChunks:
    """D0 requests on exhaustion. D1/D2 prefetch. D2 also checks the current overlap and measured state."""

    def __init__(self, method: str, attempt: Attempt, *, prefetch_ns=300_000_000):
        if (
            method not in ("D0", "D1", "D2")
            or type(prefetch_ns) is not int
            or not 0 < prefetch_ns < CHUNK_SIZE * PERIOD_NS
        ):
            raise ValueError("Expected D0, D1 or D2 and a finite prefetch horizon")
        self.method = method
        self.lead = 0 if method == "D0" else prefetch_ns
        self.reset(attempt)

    def reset(self, attempt):
        self.attempt = attempt
        self.active = self.staged = None
        self.staged_blocked = False
        self.sources = {}
        self.inflight = set()
        self.last_response = self.last_source = self.last_capture = -1
        self.closed = False

    def cancel(self):
        self.reset(self.attempt)
        self.closed = True

    def link_error(self, source):
        """Only a still-pending, current RPC can fail this attempt. Use its retained local identity."""
        if (
            self.closed
            or not isinstance(source, Observation)
            or source.attempt != self.attempt
            or type(source.sequence) is not int
            or self.sources.get(source.sequence) != source
            or source.sequence not in self.inflight
        ):
            return "previous_or_superseded_request"
        self.inflight.discard(source.sequence)
        if source.sequence < self.last_source:
            return "previous_or_superseded_request"
        self.cancel()
        return "link_failed"

    def wants_observation(self, now):
        # An expired possible trajectory permits an offer. The actual worker still owns the RPC until
        # its terminal receipt or an accepted replacement; a busy worker may decline every offer.
        if self.closed or any(
            now < self.sources[seq].captured_ns + CHUNK_SIZE * PERIOD_NS for seq in self.inflight
        ):
            return False
        if self.staged is not None and self.staged.end > now and not self.staged_blocked:
            return False
        return self.active is None or self.active.end - now <= self.lead

    def sent(self, source, now):
        if (
            self.closed
            or source.attempt != self.attempt
            or type(now) is not int
            or type(source.sequence) is not int
            or type(source.captured_ns) is not int
            or source.sequence <= self.last_source
            or not self.last_capture < source.captured_ns <= now
            or not _axes(source.arm_deg)
        ):
            raise ValueError("Observation is outside the scoped local source order")
        oldest = now - CHUNK_SIZE * PERIOD_NS
        self.sources = {k: v for k, v in self.sources.items() if v.captured_ns >= oldest}
        self.inflight.intersection_update(k for k, v in self.sources.items() if v.captured_ns > oldest)
        self.sources[source.sequence] = source
        self.inflight.add(source.sequence)
        self.last_source, self.last_capture = source.sequence, source.captured_ns

    def delivery(self, reply: ArmReply, now: int, *, request_source: Observation | None = None):
        """Complete the RPC identified by its local worker, never another live RPC named by a corrupt echo."""
        if request_source is not None:
            if (
                self.closed
                or not isinstance(request_source, Observation)
                or request_source.attempt != self.attempt
                or type(request_source.sequence) is not int
                or self.sources.get(request_source.sequence) != request_source
            ):
                return "wrong_attempt"
            self.inflight.discard(request_source.sequence)
            if not isinstance(reply, ArmReply):
                return "invalid_plan"
            if (reply.attempt, reply.sequence, reply.plan_start_ns) != (
                request_source.attempt,
                request_source.sequence,
                request_source.captured_ns,
            ):
                return "unknown_or_retimed_source"
        if not isinstance(reply, ArmReply):
            return "invalid_plan"
        if self.closed or reply.attempt != self.attempt:
            return "wrong_attempt"
        if type(reply.sequence) is not int:
            return "unknown_or_retimed_source"
        source = self.sources.get(reply.sequence)
        if source is None:
            return "unknown_or_retimed_source"
        self.inflight.discard(reply.sequence)
        if (
            type(reply.plan_start_ns) is not int
            or reply.plan_start_ns != source.captured_ns
            or type(now) is not int
            or now < source.captured_ns
        ):
            return "unknown_or_retimed_source"
        rows = reply.arm_deg
        if not valid_arm_rows(rows):
            return "invalid_plan"
        rows = tuple(tuple(float(x) for x in row) for row in rows)
        if reply.representation == "source_delta":
            rows = tuple(tuple(a + d for a, d in zip(source.arm_deg, v, strict=True)) for v in rows)
        elif reply.representation != "absolute":
            return "unsupported_representation"
        if not all(math.isfinite(v) for row in rows for v in row):
            return "invalid_plan"
        if reply.sequence <= self.last_response:
            return "duplicate" if reply.sequence == self.last_response else "out_of_order"
        plan = Plan(source, rows)
        if now >= plan.end:
            return "expired"
        self.last_response = reply.sequence
        self.staged = plan
        self.staged_blocked = False
        return "staged"

    def receive_chunk(self, chunk, now, owner, *, reference_handler=None):
        """A legitimate, fresh semantic proposal has its own source ordering and expiry, even on an overtaken arm.

        An arm-only packet cannot revoke an earlier semantic proposal. Older semantics cannot undo a newer
        decision or an explicit local withdrawal. Neither arrival nor later arm installation renews a grant.
        """
        arm = chunk.arm
        if not isinstance(arm, ArmReply):
            return {"plan": "invalid_plan"}
        invalid = None
        if not _valid_reference(chunk.gripper_deg, arm.arm_deg):
            invalid = "invalid_position_reference"
        elif chunk.intent is not None and (
            chunk.intent.attempt,
            chunk.intent.sequence,
            chunk.intent.source_ns,
        ) != (arm.attempt, arm.sequence, arm.plan_start_ns):
            invalid = "mismatched_intent_source"
        if invalid:
            if arm.attempt == self.attempt and type(arm.sequence) is int:
                self.inflight.discard(arm.sequence)
            return {"plan": invalid}
        status = self.delivery(arm, now)
        result = {"plan": status}
        if status not in VALID_PLAN_RESULTS:
            return result
        retained = self.sources[arm.sequence]
        if chunk.intent is not None:
            result.update(owner.offer_intent(chunk.intent, now))
            if owner.fault_reason:
                self.cancel()
                return {**result, "plan": "closed"}
        if chunk.gripper_deg is not None:
            result["position"] = (
                "missing_reference_provider"
                if reference_handler is None
                else reference_handler(chunk, retained, now)
            )
        if chunk.grasp is not None or chunk.release is not None:
            result["legacy_flags"] = "requires_versioned_intent"
        return result

    def receive_adapter(self, packet, now, owner, *, portable=None, oracle=False, position_handler=None):
        """Consume a B1 adapter and, independently, its own or identified external A4 semantic packet."""
        source = packet.source
        if (
            self.closed
            or source.attempt != self.attempt
            or type(source.sequence) is not int
            or self.sources.get(source.sequence) != source
        ):
            return {"plan": "wrong_or_unregistered_attempt"}
        if not _valid_reference(packet.gripper_deg, packet.arm_deg):
            self.inflight.discard(source.sequence)
            return {"plan": "invalid_position_reference"}
        try:
            arm = packet.to_arm_reply()
        except (TypeError, ValueError, OverflowError):
            self.inflight.discard(source.sequence)
            return {"plan": "invalid_plan"}
        status = self.delivery(arm, now, request_source=source)
        if status not in VALID_PLAN_RESULTS:
            return {"plan": status}
        if portable is None:
            try:
                message = packet.portable_task(
                    valid_until_ns=source.captured_ns + owner.limits.command_ttl_ns
                )
            except (TypeError, ValueError):
                return {"intent": "invalid_model_condition", "plan": status}
        else:
            try:
                message = packet.external_task(portable, now_ns=now)
            except ValueError:
                return {"intent": "external_condition_mismatch_or_expired", "plan": status}
        # A cancellation or fault immediately closes the scoped scheduler, including any staged arm tail.
        meaningful = any(
            getattr(message, name, None) is not None
            for name in (
                "subtask_ref",
                "intent",
                "mode",
                "grasp_probability",
                "release_probability",
                "condition",
                "support",
                "opening",
            )
        )
        result = (
            owner.offer_portable(message, now, oracle=oracle) if meaningful else {"intent": "not_provided"}
        )
        if owner.fault_reason:
            self.cancel()
            return {**result, "plan": "closed"}
        if packet.gripper_deg is not None:
            result["position"] = (
                "missing_reference_provider"
                if position_handler is None
                else position_handler(packet, source, now)
            )
        result["plan"] = status
        return result

    def advance(self, now, feedback, tracker, install):
        """Select one validated replacement. The Owner still checks every actual submission."""
        new = self.staged
        if new is None:
            return "unchanged", None
        slot = new.slot(now)
        if slot is None:
            self.staged = None
            return "expired_while_waiting", None
        old_slot = self.active.slot(now) if self.active is not None else None
        jump = (
            None
            if old_slot is None
            else max(abs(a - b) for a, b in zip(old_slot.arm_deg, slot.arm_deg, strict=True))
        )
        if self.method == "D2":
            veto = tracker.replacement_check(now, feedback)(slot, new.actions[0])
            if veto:
                self.staged_blocked = True
                return "guard_" + veto, jump
            if (
                old_slot is not None
                and jump > tracker.speed * PERIOD_NS / 1e9
                and self.active.end - now > PERIOD_NS
            ):
                return "waiting_for_continuity", jump
        status = install(new.reply(), now)
        self.staged = None
        if status == "accepted":
            self.active = new
            return "installed", jump
        return status, jump
