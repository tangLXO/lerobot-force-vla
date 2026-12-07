"""Native tactile ingestion, learned local feedback and a single-writer 50 Hz replay scheduler."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

from lerobot.force_control.async_plan import PERIOD_NS, Observation
from lerobot.sensors.buffer import HistoryBuffer
from lerobot.sensors.synchronization import causal_samples_in_interval

from .brain_service import CLOCK
from .coordination import Coordinator
from .transport import FaultInjection, Request


class NativeTactileRing:
    """Keep native SensorSamples in arrival order with both a time horizon and a hard memory bound."""

    def __init__(self, duration_s=1.5, max_samples=None):
        self.buffer = HistoryBuffer(duration_s)
        self.max_samples = math.ceil(duration_s * 400 * 2) + 1 if max_samples is None else max_samples
        if type(self.max_samples) is not int or self.max_samples < 2:
            raise ValueError("At least two native samples required")
        self.lock = threading.Lock()
        self.activate(None, 0)

    def activate(self, attempt, start_ns):
        with self.lock:
            self.attempt, self.start_ns = attempt, start_ns
            self.buffer.clear()
            self.previous_sequence = None
            self.sequence_gaps = self.capacity_drops = self.published = 0

    def publish(self, attempt, sample):
        with self.lock:
            if attempt is None or not self._publishing_scope_matches(attempt):
                return False
            if min(sample.timestamp_ns, sample.arrival_timestamp_ns) < self.start_ns:
                return False
            if self.previous_sequence is not None and sample.sequence <= self.previous_sequence:
                return False
            # The sensor framework handles decreasing measurement time and increasing arrival time.
            self.buffer.append(sample)
            if self.previous_sequence is not None:
                self.sequence_gaps += max(0, sample.sequence - self.previous_sequence - 1)
            self.previous_sequence = sample.sequence
            self.published += 1
            if len(self.buffer) > self.max_samples:
                kept = self.buffer.snapshot()[-(self.max_samples // 2) :]
                self.capacity_drops += len(self.buffer) - len(kept)
                self.buffer.clear()
                self.buffer.extend(kept)
            return True

    def _publishing_scope_matches(self, attempt):
        return attempt == self.attempt

    def window(self, attempt, now_ns):
        with self.lock:
            if attempt != self.attempt:
                return ()
            start = max(self.start_ns - 1, now_ns - self.buffer.duration_ns)
            return causal_samples_in_interval(self.buffer.snapshot(), start, now_ns)


class FrozenGRU:
    """Adapter for the existing 20-control-tick regression model and its audited feature normalization."""

    def __init__(self, path, limits):
        from lerobot.force_student.causal import CONTRACT
        from lerobot.force_student.inference import load_inference

        self.inference = load_inference(path, history_contract=CONTRACT, device="cpu")
        self.limits = limits
        self.reset()

    def reset(self):
        self.inference.reset("stage7_grasp_boundary")
        self.tick_id = 0
        self.window = self.anchor = None

    def observe(self, context):
        from lerobot.force_student.causal import FEATURE_INDICES, ObservationPacket
        from lerobot.force_student.data import observation

        self.tick_id += 1
        self.anchor = context.now_ns
        condition = context.condition
        if context.phase == "release" or condition is None or condition.kind not in {"C0", "C1"}:
            self.inference.observer.reset("outside_explicit_force_condition")
            self.window = None
            return
        f = context.current_force
        row = {
            "force_valid": f.is_valid,
            "feedback_valid": True,
            "decision_anchor_ns": context.now_ns,
            "force_timestamp_ns": f.timestamp_ns,
            "force_arrival_timestamp_ns": f.arrival_timestamp_ns,
            "feedback_received_ns": context.feedback_ns,
            "force_left_N": f.left_N,
            "force_right_N": f.right_N,
            "force_target_effective_N": condition.target_force_N,
            "q_measured_deg": context.gripper_deg,
            "q_prev_sent_deg": context.q_prev_sent_deg,
            "dt_control_s": context.dt_s,
            "close_sign": context.close_sign,
            "contact_force_threshold_N": context.contact_force_threshold_N,
            "force_max_age_ms": self.limits.safety.force_max_age_ms,
            "joint_feedback_max_age_ms": self.limits.safety.joint_feedback_max_age_ms,
        }
        features = observation(row)
        packet = ObservationPacket(
            tick=self.tick_id,
            anchor_ns=context.now_ns,
            dt_s=context.dt_s,
            force_ns=f.timestamp_ns,
            feedback_ns=context.feedback_ns,
            identity=(condition,),
            role=context.phase,
            event=None,
            reference_reset=False,
            eligible=True,
            features=None if features is None else tuple(features[i] for i in FEATURE_INDICES),
            max_gap_ns=round(self.limits.safety.max_dt_s * 1e9),
        )
        self.window, _ = self.inference.observer.observe(packet)

    def predict(self, context):
        if self.anchor != context.now_ns or self.window is None:
            raise ValueError("Frozen GRU requires a valid current C0 or C1 observation")
        rate, _ = self.inference._forward(self.window)
        return rate


class ScriptedFeedback:
    """Deterministic output for scheduling and ownership tests."""

    def reset(self):
        pass

    def predict(self, context):
        return 0.0


class MemoryActuator:
    """Only records the selected commands and the episode's requested fault disposition."""

    def __init__(self):
        self.submissions = []
        self.faults = []

    def submit(self, arm_deg, gripper_deg, source):
        self.submissions.append((CLOCK(), arm_deg, gripper_deg, source))
        return True

    def on_fault(self, reason, action, joints):
        self.faults.append((CLOCK(), reason, action, tuple(joints)))


@dataclass(frozen=True)
class MeasuredState:
    arm_deg: tuple
    gripper_deg: float
    feedback_ns: int
    gripper_feedback_ns: int | None = None


class LocalRuntime:
    """One scheduling thread owns the queue, task transitions, fault decisions and simulated submissions."""

    coordinator_class = Coordinator
    ring_class = NativeTactileRing

    def __init__(self, link, feedback, actuator, *, limits, ring=None, clock=CLOCK, link_timeout_s=1.0):
        if not math.isfinite(link_timeout_s) or link_timeout_s <= 0:
            raise ValueError("A finite positive link timeout is required")
        self.clock, self.link, self.actuator = clock, link, actuator
        self.ring = self.ring_class() if ring is None else ring
        self.owner = self.coordinator_class(
            feedback, limits=limits, clock_ns=clock, on_fault=actuator.on_fault
        )
        self.link_timeout_ns = round(link_timeout_s * 1e9)
        self.receipts = []
        self.last_progress_ns = self.sequence = 0
        self.last_accepted_sequence = -1
        self.waiting_for_link = False

    def activate(self, attempt, condition, *, now_ns, cycle=0, issued_ns=None):
        result = self.owner.activate(attempt, condition, now_ns=now_ns, cycle=cycle, issued_ns=issued_ns)
        if result == "activated":
            self.ring.activate(attempt, now_ns)
            self.last_progress_ns = now_ns
            self.sequence = 0
            self.last_accepted_sequence = -1
            self.waiting_for_link = False
        return result

    def request(self, measured, images, instruction, *, source_ns, mock_phase=None, fault=FaultInjection()):
        gripper_ns = (
            measured.feedback_ns if measured.gripper_feedback_ns is None else measured.gripper_feedback_ns
        )
        if not (0 <= measured.feedback_ns <= source_ns and 0 <= gripper_ns <= source_ns):
            return False
        source = Observation(self.owner.attempt, self.sequence, source_ns, measured.arm_deg)
        if self.owner.observe(source, self.clock()) != "registered":
            return False
        self.sequence += 1
        if not self.waiting_for_link:
            self.last_progress_ns = self.clock()
            self.waiting_for_link = True
        return self.link.offer(
            Request(source, measured.gripper_deg, images, instruction, mock_phase), fault=fault
        )

    def tick(self, measured, *, scheduled_ns=None, observed_object=None):
        for delivery in self.link.drain():
            now = self.clock()
            source = delivery.source
            arrived = delivery.timing["delivered_ns"]
            if source.attempt != self.owner.attempt:
                status = {"arm": "previous_attempt"}
            elif self.owner.fault_reason:
                status = {"arm": "closed_attempt"}
            elif self.waiting_for_link and arrived - self.last_progress_ns > self.link_timeout_ns:
                self.owner.fault("link_watchdog_timeout", now)
                status = {"link": "link_watchdog_timeout"}
            elif delivery.error and source.sequence < self.last_accepted_sequence:
                status = {"link": "superseded_error"}
            elif delivery.error:
                self.owner.fault("link_" + delivery.error, now)
                status = {"link": delivery.error}
            else:
                try:
                    chunk = delivery.chunk()
                except (KeyError, TypeError, ValueError):
                    self.owner.fault("invalid_brain_reply", now)
                    status = {"link": "invalid_brain_reply"}
                else:
                    status = self.owner.offer(chunk, now)
                    if status.get("arm") == "accepted":
                        self.last_progress_ns = max(self.last_progress_ns, arrived)
                        self.last_accepted_sequence = source.sequence
            packet_reference = (delivery.response or {}).get("gripper_deg")
            slot = (now - source.captured_ns) // PERIOD_NS
            reference = None
            if isinstance(packet_reference, (list, tuple)) and 0 <= slot < len(packet_reference):
                candidate = packet_reference[slot]
                if type(candidate) in (float, int) and math.isfinite(candidate):
                    reference = candidate
            self.receipts.append(
                dict(
                    sequence=source.sequence,
                    status=status,
                    consumed_ns=now,
                    reference_at_delivery_deg=reference,
                    source_to_poll_ms=(now - source.captured_ns) / 1e6,
                    **delivery.timing,
                )
            )
        now = self.clock()
        if self.waiting_for_link and now - self.last_progress_ns > self.link_timeout_ns:
            self.owner.fault("link_watchdog_timeout", now)
        tactile = self.ring.window(self.owner.attempt, now)
        return self.owner.tick(
            now,
            arm_deg=measured.arm_deg,
            gripper_deg=measured.gripper_deg,
            feedback_ns=measured.feedback_ns,
            gripper_feedback_ns=measured.gripper_feedback_ns,
            tactile=tactile,
            submit=self.actuator.submit,
            scheduled_ns=scheduled_ns,
            observed_object=observed_object,
        )


def ticks(start_ns, count, *, period_ns=PERIOD_NS, clock=CLOCK, sleep=time.sleep):
    """Wait on absolute deadlines. Overrun drops old slots and never issues catch-up bursts."""
    i = 0
    while i < count:
        deadline = start_ns + i * period_ns
        now = clock()
        while now < deadline:
            sleep((deadline - now) / 1e9)
            now = clock()
        slot = (now - start_ns) // period_ns
        if slot >= count:
            return
        yield slot, start_ns + slot * period_ns, slot - i
        i = slot + 1
