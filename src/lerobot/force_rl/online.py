"""RL action source for the single, gripper-only ForceRuntime Owner."""

import math
import time
from collections import deque
from dataclasses import asdict, dataclass, replace

import torch

from lerobot.force_control.types import ControlPhase, ForceObservation

from .model import predict_speed
from .observations import DecisionState, Observation, ObservationBuilder
from .replay import Transition
from .reward import RewardAudit, RewardTracker

COMMANDS = frozenset(
    (
        "ip",
        "shadow",
        "shadow_bc",
        "shadow_training",
        "bc",
        "train",
        "enable_actor",
        "pause",
        "finish",
        "deploy",
        "evaluate_ip",
        "evaluate_adaptive_ip",
        "evaluate_bc",
        "evaluate_sac",
        "evaluate_student",
        "mark_disturbance",
    )
)
EVAL = {"evaluate_ip", "evaluate_adaptive_ip", "evaluate_bc", "evaluate_sac", "evaluate_student"}
LEARN = {"bc", "train"}
PHYSICAL_TERMINALS = {
    "rl_contact_lost",
    "left_force_hard_limit",
    "right_force_hard_limit",
    "measured_position_outside_limits",
    "command_tracking_error",
}
PLANNED_STOPS = {"user_stop", "user_stop_before_send", "owner_teardown_while_active", "run_time_exhausted"}
NOMINAL_PERIOD_S = 0.02
MAX_LEARNED_PERIOD_S = 0.03


def _fault_outcome(reason, row, normal_stop):
    if normal_stop:
        return "planned_truncation"
    if reason == "rl_contact_lost":
        return "physical_contact_loss"
    if reason in PHYSICAL_TERMINALS or reason in {"travel_budget_exhausted", "incompatible_command_limits"}:
        return "safety_termination"
    if (
        "deadline" in reason
        or "period" in reason
        or reason in {"decision_expired", "dt_out_of_budget", "frozen_decision_expired"}
    ):
        return "timing_failure"
    if (
        row.get("send_status") == "unknown"
        or reason.startswith("intertick_io:")
        or reason
        in {
            "send_failed_or_unknown",
            "force_sensor_disconnected",
            "device_io_evidence_incomplete",
        }
    ):
        return "communication_failure"
    if "force" in reason or "feedback" in reason:
        return "missing_measurement"
    return "runtime_failure"


@dataclass
class Action:
    """One attributed policy proposal and its optional wire submission."""

    observation: Observation
    speed: float
    start_ns: int
    target: tuple[float, int, int]
    stage: str
    submitted: float | None = None
    limited: bool = False
    previous: float = 0.0
    send_start_ns: int | None = None
    model_version: str | None = None
    residual: bool = False


class OnlineControl:
    """Owner-side inference, segment scheduling and evidence attribution."""

    def __init__(
        self,
        config,
        bc_policy,
        deployment,
        learner,
        object_id,
        *,
        exploration_policy=None,
        adaptive=None,
        has_student=False,
    ):
        """Start with I-P and an empty history and action reference."""
        self.config = config
        self.settings = config.session
        self.bc = bc_policy
        self.deployment = deployment
        self.active_policy = bc_policy
        self.exploration_policy = exploration_policy or bc_policy
        self.adaptive = adaptive
        self.has_student = has_student
        self.actor_updates_enabled = False
        self.staged_policy = None
        self.learner = learner
        self.object_id = object_id
        self.builder = ObservationBuilder(config.observation)
        self.reward = RewardTracker(config.reward)
        self.raw = deque()
        self.stage = "ip"
        self.request_error = None
        self.target = None
        self.effective_target = None
        self.target_changed_ns = None
        self.reward_target = None
        self.contact_since = None
        self.loss_since = None
        self.previous_speed = 0.0
        self.pending = None
        self.current = None
        self.observation = None
        self.shadow_verified = set()
        self.shadow_policy = deployment
        self.bc_submitted = False
        self.evaluation = None
        self.eval_index = 0
        self.disturbance_mark_ns = None
        self.eval_resume = False
        self.finished = False
        self.save_requested = False
        self.fault_seen = False
        self.rng = torch.Generator(device="cpu")
        self.progress = {
            "contact_s": 0.0,
            "evaluation_index": 0,
            "target_index": 0,
            "exploration_actions": 0,
            **learner.progress,
        }
        self.audit = RewardAudit(config.reward.version)
        self.in_contact = False
        self.history_copy_ns = 0
        self.train_started_ns = None
        self.interaction_steps = 0
        self.session_motor_s = 0.0
        self.completed_evaluation = False
        self.finish_reported = False
        self.disturbance_active = False
        self.last_decision_ns = None
        self.decision_period_s = None
        self.pilot_preload = None

    def observe_raw(self, sample):
        """Consume one native sample from the Owner's peak-check subscription."""
        started = time.perf_counter_ns()
        self.builder.append(sample)
        horizon_ns = max(100_000_000, 2 * self.config.reward.sample_lookback_ns)
        while self.raw and sample.arrival_timestamp_ns - self.raw[0].arrival_timestamp_ns > horizon_ns:
            self.raw.popleft()
        self.raw.append(sample)
        self.history_copy_ns += time.perf_counter_ns() - started

    def reset_reference(self, now, reason):
        """Drop rollout state at a physical reference reset."""
        if self.pilot_preload is not None:
            self.pilot_preload.reset()
        self.builder.reset(now, reason)
        self.raw.clear()
        self.target = self.reward_target = self.contact_since = self.loss_since = None
        self.effective_target = None
        self.target_changed_ns = now
        self.previous_speed = 0.0
        self.pending = self.current = self.observation = None
        self.reward.reset_episode()
        self.fault_seen = False
        self.shadow_verified.clear()
        self.bc_submitted = False
        self.stage = "ip"
        self.in_contact = False
        self.disturbance_mark_ns = None
        self.actor_updates_enabled = False
        self.train_started_ns = None
        self.disturbance_active = False
        self.last_decision_ns = None
        self.decision_period_s = None
        if self.adaptive is not None:
            self.adaptive.reset()

    def _shadow_verified(self, policy):
        return policy is not None and policy.version in self.shadow_verified

    def learned_period(self, inputs):
        """Supply the motion integration period while retaining actual input timing."""
        if max(inputs.dt_control_s, self.decision_period_s or 0.0) > MAX_LEARNED_PERIOD_S:
            raise RuntimeError("rl_decision_period_out_of_budget")
        return min(inputs.dt_control_s, NOMINAL_PERIOD_S)

    def request(self, command, *, row=None):
        """Reject inadmissible requests without altering the current motion source."""
        self.request_error = None
        if command not in COMMANDS:
            self.request_error = "Unknown RL action"
        elif self.pilot_preload is not None and (
            command in {"bc", "deploy"}
            or (command in EVAL | {"shadow", "shadow_bc"} and not self.pilot_preload.permits(row))
        ):
            self.request_error = "Pilot requires uninterrupted measured preload before takeover"
        elif self.config.stage10 and command in EVAL and not self.settings.frozen_only:
            self.request_error = "Start a separate frozen session and a fresh grasp for evaluation"
        elif self.settings.frozen_only and command in {"train", "enable_actor", "pause"}:
            self.request_error = "Frozen evaluation has no learner"
        elif self.finished and command in LEARN | {"pause", "finish"}:
            self.request_error = "Start a new session or resume from the saved checkpoint"
        elif (
            self.config.stage10
            and (self.stage == "train" or self.evaluation is not None)
            and command
            not in {
                "finish",
                "pause",
                "enable_actor",
                "mark_disturbance",
            }
        ):
            self.request_error = "Finish this segment before switching feedback methods"
        elif command in {"bc", "shadow_bc", "evaluate_bc"} and self.bc is None:
            self.request_error = "Select a BC checkpoint for this method"
        elif command in {"shadow", "deploy", "evaluate_sac"} and self.deployment is None:
            self.request_error = "Select a deployment checkpoint for this method"
        elif command == "shadow_training" and not self._training_shadow_required():
            self.request_error = "No separate training Actor needs Shadow in this session"
        elif command == "evaluate_adaptive_ip" and self.adaptive is None:
            self.request_error = "Load the measured adaptive I-P calibration first"
        elif command == "evaluate_student" and not self.has_student:
            self.request_error = "Select the supervised Student checkpoint first"
        elif command in {"bc", "deploy"} and (
            not self._shadow_verified(self.bc if command == "bc" else self.deployment)
            or self.contact_since is None
        ):
            self.request_error = "Observe valid Shadow inference for this checkpoint before takeover"
        elif command == "train" and self.config.stage10 and self.settings.proposal_limit_deg_s is None:
            self.request_error = "Set the reviewed learned proposal speed limit before training"
        elif command == "train" and (not self.bc_submitted or self.stage not in {"bc", "pause", "train"}):
            self.request_error = "Confirm successful deterministic BC takeover first"
        elif (
            command == "train"
            and self._training_shadow_required()
            and not self._shadow_verified(self.exploration_policy)
        ):
            self.request_error = "Verify Shadow for the pinned training Actor before BC takeover and training"
        elif command == "enable_actor":
            if self.finished or self.stage != "train" or self.learner.status.get("warmup", True):
                self.request_error = (
                    "Collect online experience and finish critic warmup before enabling Actor updates"
                )
            else:
                self.actor_updates_enabled = True
        elif command == "pause" and self.stage not in LEARN:
            self.request_error = "BC or SAC is not currently in control"
        elif command == "evaluate_sac" and (
            (not self.settings.frozen_only and not self.bc_submitted) or self._evaluation_sac_policy() is None
        ):
            self.request_error = "Confirm BC takeover and use a trained or Shadow-verified SAC snapshot"
        elif command == "evaluate_bc" and not (
            self._shadow_verified(self.bc) if self.settings.frozen_only else self.bc_submitted
        ):
            self.request_error = "Confirm successful deterministic BC takeover first"
        elif command in EVAL and self.contact_since is None:
            self.request_error = "Wait for supported object contact"
        elif command == "mark_disturbance":
            if self.evaluation is None and not (self.config.stage10 and self.stage == "train"):
                self.request_error = (
                    "Disturbance markers require an active training block or frozen evaluation"
                )
            elif self.config.stage10:
                self.disturbance_active = not self.disturbance_active
        else:
            self.eval_resume = False
            if self.pilot_preload is not None:
                self.pilot_preload.reset()
            if command in EVAL:
                self._start_eval(command)
            elif command == "finish" or command == "pause" and self.config.stage10:
                self._finish()
            else:
                self.stage = "shadow" if command in {"shadow_bc", "shadow_training"} else command
                if self.stage == "shadow":
                    self.shadow_policy = {
                        "shadow_bc": self.bc,
                        "shadow_training": self.exploration_policy,
                        "shadow": self.deployment,
                    }[command]
                self.evaluation = None
                if command == "bc":
                    self.active_policy = self.bc
                    self.actor_updates_enabled = False
                elif command == "ip":
                    self.actor_updates_enabled = False
                elif command == "train" and not self.actor_updates_enabled:
                    self.active_policy = self.exploration_policy
        return self.request_error

    def _finish(self):
        self.stage = "finished"
        self.finished = True
        self.save_requested = not self.settings.frozen_only
        self.evaluation = None

    def _start_eval(self, command, *, policy=None):
        self.stage = command
        self.evaluation = self.settings.evaluation_targets_N * self.settings.evaluation_rounds
        self.eval_index = 0
        self.eval_target_ns = None
        self.disturbance_active = False
        if self.adaptive is not None:
            self.adaptive.reset()
        self.eval_policy = (policy or self._evaluation_sac_policy()) if command == "evaluate_sac" else self.bc

    def _evaluation_sac_policy(self, *, include_deployment=True):
        if self.config.stage10:
            policies = (self.deployment,) if include_deployment else ()
        else:
            policies = (self.staged_policy, self.deployment) if include_deployment else (self.staged_policy,)
        for policy in policies:
            if policy is None or (policy is self.deployment and policy.version not in self.shadow_verified):
                continue
            updates, warmup = policy.contract.get("sac_updates"), policy.contract.get("warmup_updates")
            actor_updates = policy.contract.get(
                "sac_actor_updates", updates - warmup if type(updates) is int and type(warmup) is int else 0
            )
            if type(actor_updates) is int and actor_updates > 0:
                return policy
        return None

    def _training_shadow_required(self):
        return (
            self.config.stage10
            and self.staged_policy is not None
            and self.staged_policy is self.exploration_policy
        )

    def _policy(self):
        if self.stage == "bc":
            return self.bc
        if self.stage == "train":
            return self.active_policy if self.actor_updates_enabled else self.exploration_policy
        if self.stage in {"evaluate_bc", "evaluate_sac"}:
            return self.eval_policy
        if self.stage == "deploy":
            return self.deployment
        return None

    def before_proposal(self, runtime, anchor, force):
        """Activate targets on the decision clock and keep the existing Safety envelope."""
        self.current = self.observation = None
        if runtime.event == "contact_change_recovery":
            self.disturbance_mark_ns = anchor
        teacher = runtime.controller
        configured_target = teacher.config.force_target_N
        if self.effective_target != configured_target or runtime.event == "target":
            if self.effective_target is not None or self.target_changed_ns is None:
                self.target_changed_ns = anchor
            self.effective_target = configured_target
        force_valid = getattr(force, "is_valid", True)
        contact = force_valid and force.mean_N >= teacher.config.contact_force_threshold_N
        self.in_contact = contact
        if (
            self.contact_since is None
            and contact
            and teacher.phase
            in {
                ControlPhase.APPROACH,
                ControlPhase.FORCE_TRACK,
            }
        ):
            self.contact_since = anchor
        if self.contact_since is None:
            return
        if self.stage == "train":
            if self.train_started_ns is None:
                self.train_started_ns = anchor
            used_s = (
                (anchor - self.train_started_ns) / 1e9 if self.config.stage10 else self.progress["contact_s"]
            )
            if used_s >= self.settings.training_budget_s:
                self._finish()
        auto_policy = None if self.config.stage10 else self._evaluation_sac_policy(include_deployment=False)
        if (
            self.stage == "train"
            and self.actor_updates_enabled
            and auto_policy is not None
            and self.progress["contact_s"]
            >= (self.progress["evaluation_index"] + 1) * self.settings.evaluation_interval_s
        ):
            self.progress["evaluation_index"] += 1
            self._start_eval("evaluate_sac", policy=auto_policy)
            self.eval_resume = True
        force_new_segment = self.target is None
        target = teacher.config.force_target_N
        if self.evaluation is not None:
            if self.eval_target_ns is not None and anchor - self.eval_target_ns >= (
                self.settings.evaluation_hold_s * 1e9
            ):
                self.eval_index += 1
                self.eval_target_ns = None
            if self.eval_index == len(self.evaluation):
                if self.config.stage10:
                    self.completed_evaluation = True
                    self._finish()
                else:
                    self.stage = "train" if self.eval_resume else "ip"
                    self.evaluation = None
                    self.eval_resume = False
            elif self.eval_target_ns is None:
                target = self.evaluation[self.eval_index]
                self.eval_target_ns = anchor
                force_new_segment = True
        elif (
            self.stage == "train"
            and self.target is not None
            and anchor - self.target[1] >= self.settings.target_hold_s * 1e9
        ):
            # Repeated targets define the descending steps as well as the ascending steps.
            schedule = self.settings.evaluation_targets_N
            index = self.progress["target_index"]
            target = schedule[index % len(schedule)]
            self.progress["target_index"] = index + 1
            force_new_segment = True
        if force_new_segment or target != self.target[0] or runtime.event == "target":
            delta = target - (force.mean_N if self.target is None else self.target[0])
            self.target = (target, anchor, (delta > 0) - (delta < 0))
            if target != teacher.config.force_target_N:
                teacher.set_target(target)
                runtime.event = "target"
                self.effective_target = target
                self.target_changed_ns = anchor
            if (
                not self.config.stage10
                and self.stage == "train"
                and self.actor_updates_enabled
                and self.staged_policy is not None
            ):
                self.active_policy = self.staged_policy
        if teacher.phase == ControlPhase.FORCE_TRACK:
            if not force_valid or force.mean_N >= self.settings.contact_loss_threshold_N:
                self.loss_since = None
            elif self.loss_since is None:
                self.loss_since = anchor
            elif anchor - self.loss_since >= self.settings.contact_loss_s * 1e9:
                raise RuntimeError("rl_contact_lost")

    def propose(self, row, proposal, aligned):
        """Build the same causal window as BC and optionally replace the I-P candidate."""
        inputs = proposal.inputs
        anchor = inputs.now_ns
        if self.last_decision_ns is not None:
            self.decision_period_s = (anchor - self.last_decision_ns) / 1e9
        self.last_decision_ns = anchor
        if self.config.stage10:
            row["rl_decision_period_s"] = self.decision_period_s
        capture_start = time.perf_counter_ns()
        try:
            self.observation = self.builder.build(
                DecisionState(
                    anchor_ns=anchor,
                    target_N=proposal.target_N,
                    q_measured_deg=inputs.q_measured_deg,
                    q_prev_sent_deg=inputs.q_prev_sent_deg,
                    previous_speed_deg_s=self.previous_speed,
                    dt_s=inputs.dt_control_s,
                    target_changed_ns=anchor if self.target_changed_ns is None else self.target_changed_ns,
                    close_sign=row["close_sign"],
                    in_contact=self.in_contact,
                    feedback_received_ns=inputs.joint_received_ns,
                    feedback_max_age_ms=row["joint_feedback_max_age_ms"],
                    force_max_age_ms=row["force_max_age_ms"],
                )
            )
        except ValueError as exc:
            row["rl_input_error"] = str(exc)
            if self.pilot_preload is not None and self.stage == "shadow":
                self.shadow_verified.discard(self.shadow_policy.version)
            if aligned and self._policy() is not None:
                raise RuntimeError(f"rl_input_invalid: {exc}") from exc
            return proposal
        observation = self.observation
        row["rl_window"] = {
            "start_ns": observation.window_start_ns,
            "count": observation.window_count,
            "first_seq": int(observation.sequences.min()),
            "last_seq": int(observation.sequences.max()),
            "covered_s": float(observation.state[7]),
            "valid_fraction": float(observation.state[8]),
            "latest_age_s": observation.latest_valid_age_s,
            "reset": observation.reset_reason,
            "pack_ns": time.perf_counter_ns() - capture_start,
        }
        if not aligned or self.contact_since is None:
            return proposal
        if self.stage == "evaluate_adaptive_ip":
            return self.adaptive.propose(row, proposal, observation)
        policy = self.shadow_policy if self.stage == "shadow" else self._policy()
        if policy is None:
            return proposal
        dt = inputs.dt_control_s
        if self.config.stage10:
            try:
                dt = self.learned_period(inputs)
            except RuntimeError as exc:
                if self.stage != "shadow":
                    raise
                self.shadow_verified.discard(policy.version)
                row["rl_input_error"] = f"Shadow timing: {exc}"
                return proposal
        stochastic = self.stage == "train"
        if stochastic:
            self.rng.manual_seed((self.config.sac.seed + self.progress["exploration_actions"]) % (2**63))
        start = time.perf_counter_ns()
        try:
            speed = predict_speed(
                policy.actor,
                observation,
                policy.normalization,
                policy.scale,
                deterministic=not stochastic,
                generator=self.rng,
            )
            residual = policy.contract.get("policy_kind") == "residual" if self.config.stage10 else False
            baseline_speed = None
            if residual:
                baseline_speed = predict_speed(
                    self.bc.actor, observation, self.bc.normalization, self.bc.scale
                )
        except (RuntimeError, ValueError) as exc:
            if self.stage != "shadow":
                raise
            self.shadow_verified.discard(policy.version)
            row["rl_input_error"] = f"Shadow inference: {exc}"
            return proposal
        total_speed = speed if baseline_speed is None else speed + baseline_speed
        if not math.isfinite(total_speed):
            raise RuntimeError("rl_nonfinite_policy_output")
        row["rl_prediction"] = {
            "speed_deg_s": total_speed,
            "actor_proposal_deg_s": speed,
            "bc_baseline_deg_s": baseline_speed,
            "model": policy.version,
            "inference_ns": time.perf_counter_ns() - start,
        }
        if self.stage == "shadow":
            return proposal
        limit = self.settings.proposal_limit_deg_s
        projected_speed = total_speed if limit is None else min(limit, max(-limit, total_speed))
        delta = projected_speed * dt
        candidate_speed = delta / inputs.dt_control_s
        candidate = inputs.q_prev_sent_deg + row["close_sign"] * delta
        self.current = Action(
            observation,
            speed,
            anchor,
            self.target,
            self.stage,
            previous=self.previous_speed,
            model_version=policy.version,
            residual=residual,
            limited=projected_speed != total_speed,
        )
        row["rl_prediction"].update(
            requested_reference_deg=candidate,
            pre_safety_speed_deg_s=candidate_speed,
            integration_s=dt,
            proposal_projected=self.current.limited,
        )
        row.update(
            gripper_action_source="force_rl",
            candidate_source=policy.version,
            controller_algorithm="force_rl",
            teacher_active=False,
            q_candidate_deg=candidate,
            u_raw_deg_s=candidate_speed,
            delta_raw_deg=delta,
            delta_i_deg=0.0,
            delta_p_deg=0.0,
            delta_setpoint_deg=0.0,
            p_force_N=None,
            p_filter_active=False,
            setpoint_reference_N=None,
            delta_student_deg=delta,
            tracking_tag="force_rl",
        )
        return replace(
            proposal,
            q_candidate_deg=candidate,
            u_raw_deg_s=candidate_speed,
            delta_raw_deg=delta,
            delta_i_deg=0.0,
            delta_p_deg=0.0,
            delta_setpoint_deg=0.0,
            p_force_N=None,
            p_filter_active=False,
            setpoint_reference_N=None,
            teacher_feedback_active=False,
            delta_student_deg=delta,
            tracking_tag="force_rl",
        )

    def _normalize(self, speed):
        scale = self.config.action
        return speed / (scale.closing_deg_s if speed >= 0 else scale.opening_deg_s)

    def _points(self, start, end):
        cutoff = start - self.config.reward.sample_lookback_ns
        return (
            ForceObservation(
                sample.values.get("left.normal_force", 0.0),
                sample.values.get("right.normal_force", 0.0),
                sample.timestamp_ns,
                sample.arrival_timestamp_ns,
                sample.sequence,
                sample.is_valid,
                sample.status,
            )
            for sample in self.raw
            if cutoff <= sample.timestamp_ns <= end
        )

    def _score(self, action, end, next_observation, *, fault=None, truncated=False):
        if action.target != self.reward_target:
            self.reward.start_segment(*action.target)
            self.reward_target = action.target
        result = self.reward.score(
            action.start_ns,
            end,
            self._points(action.start_ns, end),
            applied_action=None if action.submitted is None else self._normalize(action.submitted),
            previous_action=self._normalize(action.previous),
            safety_intervened=action.limited,
            fault_reason=fault,
            fault_timestamp_ns=None if fault is None else end,
            truncated=truncated,
            observation_available=next_observation is not None,
        )
        if result is None:
            return None, None
        self.audit.add(result)
        transition = None
        records_experience = action.stage == "train" if self.config.stage10 else action.stage in LEARN
        if result.reward is not None and records_experience and not self.settings.frozen_only:
            action_scale = self.config.learner_action if action.residual else self.config.action
            transition = Transition(
                observation=action.observation,
                action=action_scale.normalize(action.speed)
                if self.config.stage10
                else self._normalize(action.speed),
                reward=result.reward,
                next_observation=None if result.terminated else next_observation,
                terminated=result.terminated,
                truncated=result.truncated,
                object_id=self.object_id,
                reward_version=result.reward_version,
                submitted_speed_deg_s=action.submitted,
                action_ns=action.start_ns,
                fault_kind=result.fault_reason,
                model_version=action.model_version,
                reward_end_ns=end if self.config.stage10 else None,
                successor_ns=next_observation.anchor_ns if self.config.stage10 and result.bootstrap else None,
                action_kind=("residual" if action.residual else "full") if self.config.stage10 else None,
            )
            if (
                action.stage == "train"
                and result.bootstrap
                and action.observation.state[6] > 0.5
                and next_observation.state[6] > 0.5
            ):
                self.progress["contact_s"] += (end - action.start_ns) / 1e9
        record = asdict(result)
        record["evidence"] = {
            "segment_start_ns": action.target[1],
            "direction": action.target[2],
            "applied_action": None if action.submitted is None else self._normalize(action.submitted),
            "previous_action": self._normalize(action.previous),
            "safety_intervened": action.limited,
            "observation_available": next_observation is not None,
            "attributed": True,
        }
        if self.config.reward.interval_clock != "send_v1":
            record["evidence"]["send_start_ns"] = action.send_start_ns
        if self.config.stage10:
            record["evidence"].update(
                model_version=action.model_version,
                actor_proposal_deg_s=action.speed,
                action_kind="residual" if action.residual else "full",
                successor_ns=None if next_observation is None else next_observation.anchor_ns,
            )
        return record, transition

    def finish_tick(self, row, now, fault_time, fault_reason):
        """Associate each reward with one proposed action and commit only accepted submissions."""
        if row.get("communication_only") and not fault_reason:
            return []
        self.builder.advance(now)
        current, self.current = self.current, None
        observation, self.observation = self.observation, None
        pending, self.pending = self.pending, None
        records, outgoing = [], []
        successful = row.get("send_status") == "submitted" and row.get("u_label_deg_s") is not None
        decision_clock = self.config.reward.interval_clock != "send_v1"
        if current is not None:
            current.send_start_ns = row.get("send_start_ns")
            if not decision_clock and current.send_start_ns is not None:
                current.start_ns = current.send_start_ns
        if successful:
            self.previous_speed = row["u_label_deg_s"]
            if self.stage == "evaluate_adaptive_ip" and not fault_reason:
                self.adaptive.commit(row["send_end_ns"], row["q_sent_deg"])
            if row.get("rl_prediction") and self.stage == "shadow" and not fault_reason:
                self.shadow_verified.add(self.shadow_policy.version)
            if current is not None:
                current.submitted = self.previous_speed
                current.limited |= bool(row.get("clip_flags") or row.get("safety_override"))
                self.bc_submitted |= self.stage == "bc" and fault_reason is None
                if self.stage == "train":
                    self.progress["exploration_actions"] += 1
                    self.interaction_steps += 1
                    self.session_motor_s += row.get("dt_control_s", 0.0)
        if self.fault_seen:
            current = pending = None
        # A rejected or attempted proposal owns its own failure. An inter-tick
        # failure belongs to the last action that was actually submitted.
        attributed = current is not None and (
            row.get("send_start_ns") is not None or row.get("rl_safety_rejection")
        )
        normal_stop = fault_reason in PLANNED_STOPS
        physical = fault_reason in PHYSICAL_TERMINALS
        if self.config.stage10:
            # Raw limits observed before the next command describe the prior exposure.
            # During/after an uncertain write they cannot be credited to either proposal.
            attributed = False
            if fault_reason and (not physical or row.get("send_start_ns") is not None) and not normal_stop:
                observation = None
                physical = False
        if pending is not None:
            transfer = (
                fault_reason and not attributed and not normal_stop and (physical or not self.config.stage10)
            )
            boundary = row["decision_anchor_ns"]
            if not decision_clock:
                boundary = row.get("send_start_ns") or boundary
            end = fault_time if transfer else boundary
            if end > pending.start_ns or transfer and end == pending.start_ns:
                record, transition = self._score(
                    pending,
                    end,
                    None if transfer else observation,
                    fault=fault_reason if transfer else None,
                    truncated=not transfer
                    and (normal_stop or self.stage != pending.stage and {self.stage, pending.stage} != LEARN),
                )
                if record is not None:
                    records.append(record)
                if transition is not None:
                    outgoing.append(("transition", (transition, self.stage == "train", self.progress.copy())))
        if fault_reason and not self.fault_seen:
            self.fault_seen = True
            if attributed and not normal_stop and current.start_ns <= fault_time:
                record, transition = self._score(current, fault_time, None, fault=fault_reason)
                if record is not None:
                    records.append(record)
                if transition is not None:
                    outgoing.append(("transition", (transition, False, self.progress.copy())))
            if not any(item["terminated"] for item in records):
                row["rl_fault_diagnostic"] = {
                    "reason": fault_reason,
                    "timestamp_ns": fault_time,
                    "attributed": False,
                    "operator_stop": normal_stop,
                }
            if self.config.stage10:
                row["rl_outcome"] = _fault_outcome(fault_reason, row, normal_stop)
        elif successful and current is not None:
            self.pending = current
        if self.config.stage10 and self.finished and not fault_reason and not self.finish_reported:
            row["rl_outcome"] = "planned_truncation"
            self.finish_reported = True
        if self.save_requested:
            outgoing.append(("save", self.progress.copy()))
            self.save_requested = False
        self.learner.learning.value = self.stage == "train" and not fault_reason
        self.learner.actor_learning.value = bool(self.learner.learning.value and self.actor_updates_enabled)
        if records:
            row["rl_reward"] = records
        row["rl_history_copy_ns"], self.history_copy_ns = self.history_copy_ns, 0
        row["rl"] = {
            "stage": "critic_warmup"
            if self.stage == "train" and not self.actor_updates_enabled
            else self.stage,
            "requested_stage": self.stage,
            "request_error": self.request_error,
            "contact_s": self.progress["contact_s"],
            "model": row.get("rl_prediction", {}).get("model"),
            "shadow_verified": self._shadow_verified(self.shadow_policy),
            "shadow_bc_verified": self._shadow_verified(self.bc),
            "shadow_deployment_verified": self._shadow_verified(self.deployment),
            "training_shadow_required": self._training_shadow_required(),
            "training_shadow_verified": self._shadow_verified(self.exploration_policy),
            "bc_submitted": self.bc_submitted,
            "actor_updates_enabled": self.actor_updates_enabled,
            "critic_ready": not self.learner.status.get("warmup", True),
            "sac_evaluation_ready": (self.settings.frozen_only or self.bc_submitted)
            and self._evaluation_sac_policy() is not None,
            "target_segment_ns": None if self.target is None else self.target[1],
            "contact_detected_ns": self.contact_since,
            "target_direction": None if self.target is None else self.target[2],
            "evaluation_index": self.eval_index if self.evaluation is not None else None,
            "disturbance_mark_ns": self.disturbance_mark_ns,
            "evaluation_round": self.eval_index // len(self.settings.evaluation_targets_N) + 1
            if self.evaluation is not None
            else None,
            "learner": self.learner.status,
            "saved": self.learner.saved,
            "reward_totals": {**self.audit.contributions, "reward": self.audit.cumulative_reward},
            "reward_clip_rate": self.audit.normal_clip_rate,
            "interaction_steps": self.interaction_steps,
            "submitted_control_s": self.session_motor_s,
            "evaluation_completed": self.completed_evaluation,
            "disturbance_active": self.disturbance_active,
            "frozen_only": self.settings.frozen_only,
            "reward_version": self.config.reward.version,
        }
        if self.pilot_preload is not None:
            if self.stage == "ip" or (self.stage == "shadow" and row["rl"]["shadow_verified"]):
                row["rl"]["preload_since_ns"] = self.pilot_preload.observe(row)
            else:
                self.pilot_preload.reset()
        return outgoing
