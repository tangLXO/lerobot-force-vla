"""Offline B601 candidate. The Owner thread calls these methods in local monotonic time.

The network worker returns the request identity and outputs; the Owner retains the
source observation, six-axis anchor and nominal 50 Hz grid. No device IO is performed.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from numbers import Real
from typing import Literal

PERIOD_NS = 20_000_000
CHUNK_SIZE = 50


@dataclass(frozen=True)
class Attempt:
    """Task and Owner identity shared by one grasp and all its requests."""

    task: str
    revision: int
    grasp: str
    owner_epoch: int
    object_id: str


@dataclass(frozen=True)
class Observation:
    """Local measurement retained when sending a request to the policy."""

    attempt: Attempt
    sequence: int
    captured_ns: int
    arm_deg: tuple[float, ...]


@dataclass(frozen=True)
class ArmReply:
    """Six-axis targets or deltas at consecutive source-relative 50 Hz slots."""

    attempt: Attempt
    sequence: int
    plan_start_ns: int
    representation: Literal["absolute", "source_delta"]
    arm_deg: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class ArmSlot:
    """One selected proposal with the local observation used to decode it."""

    source: Observation
    slot: int
    planned_ns: int
    arm_deg: tuple[float, ...]

    def within_age_and_slot(self, now_ns: int, command_ttl_ns: int) -> bool:
        """Test time eligibility for this slot, independent of cancellation."""
        return (
            self.planned_ns <= now_ns < self.planned_ns + PERIOD_NS
            and 0 <= now_ns - self.source.captured_ns <= command_ttl_ns
        )


@dataclass(frozen=True)
class Decision:
    """A current decision on one channel. A false release value withdraws permission."""

    attempt: Attempt
    sequence: int
    channel: Literal["grasp", "release"]
    allowed: bool


def _arm(values: tuple[float, ...]) -> bool:
    return len(values) == 6 and all(
        isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v) for v in values
    )


class AsyncExecution:
    """Single-writer state for one attempt. An Owner switch creates a new attempt."""

    def __init__(self, attempt: Attempt, *, grant_age_ns: int, release_age_ns: int):
        """Start an approach with empty permissions and explicit event lifetimes."""
        if min(grant_age_ns, release_age_ns) <= 0:
            raise ValueError("Event lifetimes must be positive")
        self.attempt = attempt
        self.phase = "approach"
        self.grant_age_ns = grant_age_ns
        self.release_age_ns = release_age_ns
        self._sources: dict[int, Observation] = {}
        self._latest_source: Observation | None = None
        self._plan: tuple[Observation, tuple[tuple[float, ...], ...]] | None = None
        self._arm_sequence = -1
        self._last_tick_ns = -1
        self._decision_sequence = {"grasp": -1, "release": -1}
        self._revoked_ns = {"grasp": -1, "release": -1}
        self._permissions: dict[str, Observation] = {}
        self._contact_ns: int | None = None
        self._grant_received_ns: int | None = None
        self._last_now_ns = -1

    def _advance_clock(self, now_ns: int) -> None:
        if now_ns < self._last_now_ns or now_ns < 0:
            raise ValueError("Owner monotonic clock moved backwards")
        self._last_now_ns = now_ns

    def observe(self, source: Observation, now_ns: int) -> None:
        """Register a local request and keep its original anchor available for replies."""
        self._advance_clock(now_ns)
        if self.phase == "closed" or self.attempt != source.attempt:
            raise ValueError("Observation does not belong to the active attempt")
        if not (0 <= source.captured_ns <= now_ns and source.sequence >= 0 and _arm(source.arm_deg)):
            raise ValueError("Invalid source observation")
        if self._latest_source is not None and (
            source.sequence <= self._latest_source.sequence
            or source.captured_ns <= self._latest_source.captured_ns
        ):
            raise ValueError("Observation sequence and capture time must increase")
        lifetime = max(CHUNK_SIZE * PERIOD_NS, self.grant_age_ns, self.release_age_ns)
        self._sources = {
            seq: obs for seq, obs in self._sources.items() if now_ns - obs.captured_ns <= lifetime
        }
        source = Observation(source.attempt, source.sequence, source.captured_ns, tuple(source.arm_deg))
        self._sources[source.sequence] = source
        self._latest_source = source

    def offer_arm(
        self,
        reply: ArmReply,
        now_ns: int,
        *,
        check_replacement: Callable[[ArmSlot, tuple[float, ...]], str | None] | None = None,
    ) -> str:
        """Install a newer valid plan and preserve the current one on rejection."""
        self._advance_clock(now_ns)
        source = self._sources.get(reply.sequence)
        if self.phase == "closed" or reply.attempt != self.attempt or source is None:
            return "unknown_source"
        if reply.sequence <= self._arm_sequence:
            return "superseded"
        if reply.plan_start_ns != source.captured_ns:
            return "wrong_plan_clock"
        if not 1 <= len(reply.arm_deg) <= CHUNK_SIZE or not all(_arm(row) for row in reply.arm_deg):
            return "invalid_plan"
        if now_ns >= source.captured_ns + len(reply.arm_deg) * PERIOD_NS:
            return "expired"
        if reply.representation == "source_delta":
            actions = tuple(
                tuple(a + d for a, d in zip(source.arm_deg, row, strict=True)) for row in reply.arm_deg
            )
            if not all(_arm(row) for row in actions):
                return "invalid_plan"
        elif reply.representation == "absolute":
            actions = tuple(tuple(row) for row in reply.arm_deg)
        else:
            return "invalid_representation"
        self._arm_sequence = reply.sequence
        if check_replacement is not None:
            k = (now_ns - source.captured_ns) // PERIOD_NS
            slot = ArmSlot(source, k, source.captured_ns + k * PERIOD_NS, actions[k])
            reason = check_replacement(slot, actions[0])
            if reason is not None:
                return reason
        self._plan = source, actions
        return "accepted"

    def arm_at(self, now_ns: int) -> ArmSlot | None:
        """At most one proposal per local 50 Hz tick, for the slot covering that time."""
        self._advance_clock(now_ns)
        if self._plan is None:
            return None
        source, actions = self._plan
        slot = (now_ns - source.captured_ns) // PERIOD_NS
        if not 0 <= slot < len(actions):
            return None
        planned_ns = source.captured_ns + slot * PERIOD_NS
        if now_ns == self._last_tick_ns:
            return None
        self._last_tick_ns = now_ns
        return ArmSlot(source, slot, planned_ns, actions[slot])

    def arm_admissible(self, slot: ArmSlot, now_ns: int, command_ttl_ns: int) -> bool:
        """Recheck this queue immediately before an Owner submission, including after invalidation."""
        return self.plan_current(slot, now_ns) and slot.within_age_and_slot(now_ns, command_ttl_ns)

    def plan_current(self, slot: ArmSlot, now_ns: int) -> bool:
        """Check plan identity and execution interval; direct remote commands additionally require their TTL."""
        self._advance_clock(now_ns)
        if self._plan is None or not slot.planned_ns <= now_ns < slot.planned_ns + PERIOD_NS:
            return False
        source, actions = self._plan
        return (
            slot.source == source
            and 0 <= slot.slot < len(actions)
            and slot.planned_ns == source.captured_ns + slot.slot * PERIOD_NS
            and slot.arm_deg == actions[slot.slot]
        )

    def reference_start(self, slot: ArmSlot) -> tuple[float, ...]:
        """Return slot zero of the same decoded source plan, even after the executing clock skips it."""
        if self._plan is None or self._plan[0] != slot.source:
            raise ValueError("Superseded plan")
        return self._plan[1][0]

    def next_boundary(self, now_ns: int) -> int | None:
        """Next real slot boundary, only when both slots belong to the currently installed plan."""
        self._advance_clock(now_ns)
        if self._plan is None:
            return None
        source, actions = self._plan
        slot = (now_ns - source.captured_ns) // PERIOD_NS
        if 0 <= slot < len(actions) - 1:
            return source.captured_ns + (slot + 1) * PERIOD_NS
        return None

    def grasp_allowed(self, now_ns: int) -> bool:
        """Whether a live approach permission currently exists, prior to one-shot contact consumption."""
        self._advance_clock(now_ns)
        grant = self._permissions.get("grasp")
        return (
            self.phase == "approach" and grant is not None and now_ns - grant.captured_ns <= self.grant_age_ns
        )

    def revoke(self, channel: Literal["grasp", "release"], now_ns: int) -> None:
        """An observed local withdrawal invalidates replies based on observations up to this instant."""
        self._advance_clock(now_ns)
        if channel not in self._revoked_ns:
            raise ValueError("Unknown permission channel")
        self._permissions.pop(channel, None)
        self._revoked_ns[channel] = now_ns

    def offer_decision(self, decision: Decision, now_ns: int) -> str:
        """Update a single permission from a fresh, correctly scoped source."""
        self._advance_clock(now_ns)
        source = self._sources.get(decision.sequence)
        if self.phase == "closed" or self.attempt != decision.attempt or source is None:
            return "unknown_source"
        channel = decision.channel
        if channel not in self._decision_sequence or type(decision.allowed) is not bool:
            return "invalid_decision"
        if source.captured_ns <= self._revoked_ns[channel]:
            return "revoked"
        if decision.sequence <= self._decision_sequence[channel]:
            return "superseded"
        if channel == "grasp" and self.phase != "approach":
            return "wrong_phase"
        if channel == "release" and (
            self.phase != "hold" or self._contact_ns is None or source.captured_ns <= self._contact_ns
        ):
            return "wrong_phase"
        age_limit = self.grant_age_ns if channel == "grasp" else self.release_age_ns
        self._decision_sequence[channel] = decision.sequence
        previous = self._permissions.pop(channel, None)
        if now_ns - source.captured_ns > age_limit:
            return "expired"
        if decision.allowed:
            self._permissions[channel] = source
            if channel == "grasp" and (previous is None or now_ns - previous.captured_ns > age_limit):
                self._grant_received_ns = now_ns
        return "accepted"

    def contact(self, now_ns: int, *, observed_object: str | None = None, edge_ns: int | None = None) -> bool:
        """Owner calls once on the validated contact edge. A late grant cannot backdate it."""
        self._advance_clock(now_ns)
        if self.phase != "approach":
            return False
        grant = self._permissions.pop("grasp", None)
        edge = now_ns if edge_ns is None else edge_ns
        if (
            grant is None
            or self._grant_received_ns is None
            or not 0 <= edge <= now_ns
            or self._grant_received_ns >= edge
            or now_ns - grant.captured_ns > self.grant_age_ns
            or (observed_object is not None and observed_object != self.attempt.object_id)
        ):
            self.invalidate()
            return False
        self._contact_ns = now_ns
        self.phase = "reset_pending"
        return True

    def reset_result(self, *, submitted: bool) -> None:
        """Allow local force feedback only after the Owner confirms its contact reset."""
        if self.phase != "reset_pending":
            raise ValueError("No contact reset pending")
        if submitted:
            self.phase = "hold"
        else:
            self.invalidate()

    def take_release(self, now_ns: int) -> bool:
        """Consume one fresh permission while holding the same object."""
        self._advance_clock(now_ns)
        release = self._permissions.pop("release", None)
        if self.phase != "hold" or release is None or now_ns - release.captured_ns > self.release_age_ns:
            return False
        self.phase = "released"
        return True

    def continue_hold(self, attempt: Attempt, now_ns: int) -> AsyncExecution:
        """Start a force-only task revision without inventing a new contact or extending any plan slot."""
        self._advance_clock(now_ns)
        if (
            self.phase != "hold"
            or self._contact_ns is None
            or type(attempt.revision) is not int
            or attempt.revision <= self.attempt.revision
            or replace(attempt, revision=self.attempt.revision) != self.attempt
        ):
            raise ValueError("Only a newer force-only revision of the currently held object may continue")
        revised = AsyncExecution(attempt, grant_age_ns=self.grant_age_ns, release_age_ns=self.release_age_ns)
        revised.phase = "hold"
        revised._contact_ns = self._contact_ns
        revised._advance_clock(now_ns)
        self.invalidate()
        return revised

    def invalidate(self) -> None:
        """Local cancellation, new revision, fault or link loss terminates this instance."""
        self.phase = "closed"
        self._permissions.clear()
        self._plan = None
        self._sources.clear()
