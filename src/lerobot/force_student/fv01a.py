"""01-A uses the single-gripper Teacher profile and its existing Owner commands."""

from __future__ import annotations

import math
from dataclasses import replace

from lerobot.force_control.config import validate_motion_request
from lerobot.force_control.opening import FirstPosition, OpeningGuard, OpeningPosition
from lerobot.force_control.tuning import FIELD_PAGES, OPTIONAL_GROUPS, build_config, read_settings
from lerobot.force_control.types import ControlPhase, FeedbackStage
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration

NS = 1_000_000_000
FIXED_FIELDS = {"close_sign", "control_hz", "target_min_N", "start_feedback_max_age_ms"}
LINKED_FIELDS = {"kp_deg_per_N", "ki_deg_per_N_s", "target_N", "position_target_deg", "position_speed_deg_s"}
TUNABLE = {k for k, page in FIELD_PAGES.items() if page == "gripper"} - FIXED_FIELDS - LINKED_FIELDS


def position_limits(goal_deg, speed_deg_s):
    """Initial positioning and return use the same user-selected speed."""
    if not math.isfinite(goal_deg) or not math.isfinite(speed_deg_s) or speed_deg_s <= 0:
        raise ValueError("开位须为有限值，定位和回开速度须为有限正数")
    return {
        "goal_deg": goal_deg,
        "speed_deg_s": speed_deg_s,
        "unloaded_n": 0.10,
        "tolerance_deg": 1.0,
        "max_seconds": None,
        "max_travel_deg": None,
    }


def profile(settings, folder, plan):
    """Validate the whole plan before opening either transport."""
    values, _, path = read_settings(settings)
    calibration = B601GripperCalibration.load(path)
    switches = plan["enabled"]
    if (
        not plan["tuning"].keys() <= TUNABLE
        or switches.keys() != OPTIONAL_GROUPS.keys()
        or any(type(v) is not bool for v in switches.values())
        or not switches["soft_limits"]
    ):
        raise ValueError("夹爪参数范围或保护开关不符")
    effective = {
        **values,
        **plan["tuning"],
        "target_N": str(plan["order"][0]["target_N"]),
        "kp_deg_per_N": str(plan["kp"]),
        "ki_deg_per_N_s": str(plan["ki"]),
        "object_id": plan["object"],
        "contact_condition_id": plan["placement"],
    }
    for key in (
        "hard_force_left_kg",
        "hard_force_right_kg",
        "target_max_N",
        "max_close_speed_deg_s",
        "max_open_speed_deg_s",
        "max_relative_target_deg",
        "max_command_tracking_error_deg",
        "force_max_age_ms",
        "joint_feedback_max_age_ms",
        "decision_max_age_ms",
        "max_dt_s",
        "drive_percent",
        "watchdog_ticks",
    ):
        if float(effective[key]) > float(values[key]):
            raise ValueError(f"{key} 不得超过配置的原保护值 {values[key]}")
    limits = plan["return_limits"]
    cfg = build_config(effective, switches, calibration, folder / "trace")
    cfg = replace(
        cfg,
        initial_mode="position",
        initial_position_deg=limits["goal_deg"],
        initial_position_speed_deg_s=limits["speed_deg_s"],
    )
    cfg.validate()
    validate_motion_request(cfg.teacher, cfg.safety, "approach")
    for value in (plan["low"], plan["high"]):
        cfg.teacher.validate_target(value)
    if not cfg.safety.soft_q_min_deg < limits["goal_deg"] < cfg.safety.soft_q_max_deg:
        raise ValueError("开位须在夹爪工作范围内")
    if limits["speed_deg_s"] > cfg.safety.max_open_speed_deg_s:
        raise ValueError("回开速度超过最大张开位置变化率")
    if (
        cfg.runtime.joint_names != ("gripper",)
        or cfg.runtime.control_hz != 50
        or cfg.sensors[cfg.runtime.force_instance].sample_rate_hz != 400
        or cfg.close_sign != 1
        or cfg.b601.control.profiles[0].mode != "force_pos"
        or not cfg.explicit_arm
        or not cfg.b601.preflight_report(cfg.safety, cfg.runtime)["configuration_valid"]
    ):
        raise ValueError("01-A 需要单夹爪 FORCE_POS、50 Hz 控制和 400 Hz 双指力")
    return cfg, calibration


def shutdown_confirmed(shutdown, backend):
    """A software DISABLED phase alone does not establish the motor state."""
    disposition = (shutdown or {}).get("fault_disposition") or {}
    return (
        (shutdown or {}).get("transport_closed") is True
        and disposition.get("status") == "submitted"
        and not disposition.get("error")
        and disposition.get("reason") == "capture_complete"
        and (backend != "b601" or disposition.get("disabled_feedback_observed") is True)
    )


def scheduled_goals(plan, item):
    """Validate every segment, including later setpoints."""
    goals = item.get("targets_N", [item["target_N"]])
    if (
        not goals
        or len(goals) != plan["targets_per_grasp"]
        or goals[0] != item["target_N"]
        or any(not plan["low"] <= v <= plan["high"] or v != round(v, 1) for v in goals)
    ):
        raise ValueError("本抓目标力序列与采集计划不一致")
    return goals


class _InitialPosition(FirstPosition):
    """A continuous run may already be at its unloaded starting angle."""

    def valid_start(self, q):
        return math.isfinite(q)


class GripperSequence:
    """Select only position, approach and target intents on fresh Owner ticks. Never do I/O here."""

    def __init__(self, plan, stop):
        """Keep motion state private to one batch and one Owner."""
        self.plan = plan
        self.limits = plan["return_limits"]
        self.stop = stop
        self.stroke = OpeningGuard(_InitialPosition(measured_deg=self.limits["goal_deg"], **self.limits))
        self.stroke.stop = stop
        self.index = self.segment = 0
        self.stage = "initial"
        self.finish_requested = False
        self.hold_ns = round(plan["hold_s"] * NS)
        self.start_ns = self.low_since = self.ready_ns = None
        self.goals = scheduled_goals(plan, plan["order"][0])

    def start(self, owner, measured, now):
        """Check the real disabled pose, then let B601 verify its ordinary same-position preload."""
        safety = owner.safety.config
        if not safety.soft_q_min_deg <= measured <= safety.soft_q_max_deg or self.stroke.confirmed < 5:
            raise RuntimeError("首抓定位前未确认开位范围或双指空载")
        self.stroke.limits = replace(self.stroke.limits, measured_deg=measured)
        self.stroke.start(measured, now)

    def observe(self, sample, owner):
        """Monitor every native pair, including preload, inter-tick peaks and the interval."""
        left, right = self.stroke.observe(
            sample, owner, require_unloaded=self.stage in ("initial", "interval")
        )
        # Keep the bilateral loss protection, but debounce it across two complete
        # control periods. A threshold dip never restarts APPROACH or resets I-P.
        lost = (left + right) / 2 < owner.controller.config.contact_force_threshold_N or min(left, right) <= 0
        if self.stage != "hold" or not lost:
            self.low_since = None
        elif self.low_since is None:
            self.low_since = sample.timestamp_ns
        elif sample.timestamp_ns - self.low_since >= 2 * NS // owner.config.control_hz:
            raise RuntimeError("持续失去接触，停止采集")

    def advance(self, owner, row, force):
        """Apply at most one mode/reference change at this decision anchor."""
        now = row["decision_anchor_ns"]
        measured = row["q_measured_deg"]
        teacher = owner.controller.config
        if self.stage in ("initial", "interval"):
            if not self.stroke.reached:
                return None
            if (
                abs(measured - self.limits["goal_deg"]) > self.limits["tolerance_deg"]
                or self.stroke.confirmed < 5
            ):
                raise RuntimeError("开位或空载状态发生变化")
            if self.stage == "interval":
                if self.finish_requested:
                    return "disable", None
                if self.ready_ns is None or now < self.ready_ns:
                    return None
                self.ready_ns = None
                self.index += 1
                self.segment = 0
                self.goals = scheduled_goals(self.plan, self.plan["order"][self.index])
                self.stage = "initial"
                return "target", self.goals[0]
            if max(abs(force.left_N), abs(force.right_N)) >= min(
                teacher.contact_force_threshold_N, self.limits["unloaded_n"]
            ):
                raise RuntimeError("接近前检测到接触")
            self.stage, self.start_ns = "approach", now
            return "approach", {
                "gripper_follow_speed_deg_s": teacher.gripper_follow_speed_deg_s,
                "contact_force_threshold_N": teacher.contact_force_threshold_N,
            }
        if self.stage == "approach":
            if now - self.start_ns >= 6 * NS:
                raise RuntimeError("接近超时，未确认接触")
        elif (
            self.stage == "hold"
            and now - self.start_ns >= self.hold_ns
            and owner.latest_row.get("feedback_stage") == FeedbackStage.FORCE_FEEDBACK
        ):
            if self.segment + 1 < len(self.goals):
                self.segment += 1
                self.start_ns = now
                return "target", self.goals[self.segment]
            # Change mode while retaining the actual last wire command and all safety budgets.
            move = OpeningPosition(measured_deg=measured, **self.limits)
            stroke = OpeningGuard(move)
            stroke.stop = self.stop
            stroke.stall_timeout_s = owner.safety.config.stall_timeout_s
            stroke.next_seq, stroke.last_time = self.stroke.next_seq, self.stroke.last_time
            stroke.start(measured, now)
            self.stroke, self.stage = stroke, "return"
            return "position", {"position_deg": move.goal_deg, "position_speed_deg_s": move.speed_deg_s}
        return None

    def before_send(self, row, inputs, proposal, decision):
        """Verify the limited position and annotate the actual decision before submission."""
        if proposal.phase == ControlPhase.POSITION_HOLD:
            self.stroke.before_send(inputs, proposal, decision, inputs.joint_received_ns)
            if self.stage == "return" and self.stroke.reached:
                self.stage = "interval"
            row["unloaded_pairs"] = self.stroke.confirmed
            row["position_reached"] = self.stroke.reached
        elif proposal.feedback_stage == FeedbackStage.RESET:
            self.stage, self.start_ns = "hold", inputs.now_ns
        row["grasp_number"] = self.index + 1
        row["target_segment"] = self.segment
        row["grasp_stage"] = self.stage
        if self.stage == "hold":
            row["target_effective_ns"] = self.start_ns
