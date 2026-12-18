"""01-A fixed I-P profile and checks for the existing attended FV04 Owner claims."""

from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

from lerobot.force_control.tuning import FIELD_PAGES, OPTIONAL_GROUPS, build_config, read_settings
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration
from lerobot.sensors.x518 import X518Sensor, X518SensorConfig

from .fv04_online import ClassicalFeedback, TeacherApproachWindow
from .fv04_scoring import CaptureScore, CaptureSequence, Window
from .fv04_station import (
    RETURN_LIMITS,
    check_opening_start,
    check_return_read,
    digest,
    opening_manifest,
    read_bound,
    return_limits,
)
from .pilot_data import sha256_file

# Same installed calibration and communication, drive, sensor and safety settings as the
# reviewed static station. Neither the previous study's target nor its gains are pinned.
CALIBRATION = "25a43aeec278b2c4333188cf4d8b75297173f19c5c8cd7978072e8abf9234ec8"
SETTINGS = "acc70212a596a16841e64de09cfe3f6dcfa2ad0d8c9cbc58507b9730545b744a"
NS = 1_000_000_000
# Values owned by the grasp schedule, by the dedicated outward move, or by the calibrated station.
FIXED_FIELDS = {"close_sign", "control_hz", "target_min_N", "start_feedback_max_age_ms"}
LINKED_FIELDS = {"kp_deg_per_N", "ki_deg_per_N_s", "target_N", "position_target_deg", "position_speed_deg_s"}
TUNABLE = {k for k, page in FIELD_PAGES.items() if page == "gripper"} - FIXED_FIELDS - LINKED_FIELDS


class BatchForce:
    """One X518 transport for the batch, with an exclusive recorder lease per read or motion."""

    def __init__(self, config, joint_age_ms):
        """Prepare the shared stream without opening a transport."""
        if not isinstance(config, X518SensorConfig) or not config.required or config.sample_rate_hz != 400:
            raise ValueError("01-A 需要原工位的 400 Hz 双指力配置")
        self.sensor = X518Sensor(config)
        self.joint_age_ns = int(joint_age_ms * 1e6)
        self.gripper = None
        self.protection = self.stage = None
        self.closing = False

    @property
    def has_resources(self):
        """Whether the current stage still owns its part of the stream."""
        return self.stage is not None

    def connect(self):
        """Called only at the existing authorized sensor-connect point."""
        if self.closing or self.stage is not None:
            raise RuntimeError("01-A 测力会话尚未交接")
        if self.protection is None:
            self.sensor.connect()
            self.protection = self.sensor.acquire_recorder()
        self.stage = self.sensor.acquire_recorder()

    def disconnect(self):
        """Release only after this stage's native subscriptions have drained."""
        if self.sensor.subscriber_count:
            raise RuntimeError("01-A 测力记录尚未关闭")
        self.sensor.release_recorder(self.stage)
        self.stage = None
        if self.closing:
            self.close()
        else:
            self.sensor._check_recorder_fault()

    def close(self):
        """Release the batch lease before disconnecting the transport."""
        self.closing = True
        if self.has_resources:
            # A retained bench still owns the stream. Its deferred disconnect will finish cleanup.
            raise RuntimeError("01-A 记录尚未退出，保留测力连接等待清理")
        if self.protection is not None:
            self.sensor.release_recorder(self.protection)
            self.protection = None
        if self.sensor.has_resources:
            self.sensor.disconnect()


def position_limits(goal_deg, speed_deg_s=RETURN_LIMITS["speed_deg_s"]):
    """Bind 01-A positioning to the measured start and the chosen opening."""
    if goal_deg is None:
        raise ValueError("未设置开位")
    if type(speed_deg_s) not in (int, float) or not math.isfinite(speed_deg_s) or speed_deg_s <= 0:
        raise ValueError("定位或回开速度必须是有限正数")
    return {
        **return_limits(goal_deg),
        "speed_deg_s": speed_deg_s,
        "max_seconds": None,
        "max_travel_deg": None,
    }


def capture_return(plan, *, replay=False):
    """Only old receipts may carry the original fixed travel and time budgets."""
    limits = plan["return_limits"]
    goal, speed = limits["goal_deg"], limits["speed_deg_s"]
    expected = position_limits(goal, speed)
    if replay and limits["max_seconds"] is not None:
        expected = {**return_limits(goal), "speed_deg_s": speed}
    if limits != expected:
        raise ValueError("回开参数与 01-A 工位不一致")
    return limits


@dataclass(frozen=True)
class CaptureWindow(TeacherApproachWindow):
    """Use the existing native loss guard, including before the first feedback write."""

    stop_on_loss: bool = True
    start_deg: float = RETURN_LIMITS["goal_deg"]
    start_tolerance_deg: float = RETURN_LIMITS["tolerance_deg"]
    cycle: CaptureSequence | None = None


def profile(settings, folder, plan, item):
    """Reuse the batch profile, checking live file identities and the current target."""
    fixed = {k: v for k, v in plan.items() if k not in ("order", "safety", "calibration_sha256")}
    cfg = _batch_profile(settings, json.dumps(fixed, sort_keys=True, allow_nan=False))
    if (
        sha256_file(settings) != plan["settings_sha256"]
        or sha256_file(Path(cfg.b601.control.calibration_file)) != CALIBRATION
    ):
        raise ValueError("工位参数或标定文件已变化")
    target = item["target_N"]
    cfg.teacher.validate_target(target)
    if not plan["low"] <= target <= plan["high"] or target != round(target, 1):
        raise ValueError("01-A 目标力不在计划范围内")
    # Each Owner receives a private configuration.
    return replace(
        deepcopy(cfg), trace_root=folder / "trace", teacher=replace(cfg.teacher, force_target_N=target)
    )


@lru_cache(maxsize=1)
def _batch_profile(settings, snapshot):
    """Build and validate only the invariant configuration of this one batch."""
    plan = json.loads(snapshot)
    overrides = {
        "target_N": str(plan["low"]),
        "kp_deg_per_N": str(plan["kp"]),
        "ki_deg_per_N_s": str(plan["ki"]),
        "object_id": plan["object"],
        "contact_condition_id": plan["placement"],
    }
    raw = json.loads(settings.read_bytes())
    values, enabled, calibration = read_settings(settings)
    if (
        digest([{k: v for k, v in raw["values"].items() if k not in overrides}, enabled]) != SETTINGS
        or sha256_file(settings) != plan["settings_sha256"]
        or sha256_file(calibration) != CALIBRATION
    ):
        raise ValueError("工位通信、保护参数或标定与已核验版本不符")
    limits = capture_return(plan)
    tuning = plan["tuning"]
    switches = plan["enabled"]
    if (
        not tuning.keys() <= TUNABLE
        or switches.keys() != OPTIONAL_GROUPS.keys()
        or any(type(v) is not bool for v in switches.values())
        or not switches["soft_limits"]
    ):
        raise ValueError("夹爪参数范围或保护开关不符")
    n = plan.get("targets_per_grasp", 1)
    if type(n) is not int or n <= 0:
        raise ValueError("每抓目标力个数须为正整数")
    hold, interval = plan["hold_s"], plan["interval_s"]
    if not math.isfinite(hold) or hold < 0.4 or not math.isfinite(interval) or interval < 0:
        raise ValueError("控力时长须至少 0.4 秒以覆盖稳态评分窗，抓间隔须为非负数")
    effective = {**values, **tuning, **overrides}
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
            raise ValueError(f"{key} 不得超过工位原保护值 {values[key]}")
    cfg = build_config(
        effective,
        switches,
        B601GripperCalibration.load(calibration),
        Path("trace"),
        initial_mode="approach",
    )
    # Six-second approach, requested hold, original one-second runner margin.
    total_hold = hold * n
    cfg = replace(cfg, duration_s=7.0 + total_hold)
    if not cfg.safety.soft_q_min_deg < limits["goal_deg"] < cfg.safety.soft_q_max_deg:
        raise ValueError("开位须在夹爪工作范围内")
    if limits["speed_deg_s"] > cfg.safety.max_open_speed_deg_s:
        raise ValueError("回开速度超过最大张开位置变化率")
    if cfg.safety.max_run_time_s is not None and cfg.safety.max_run_time_s <= total_hold:
        raise ValueError("运行时长保护需覆盖接近和控力过程")
    cfg.validate()
    for value in (plan["low"], plan["high"]):
        cfg.teacher.validate_target(value)
    if (
        not 0 < plan["low"] <= plan["high"]
        or cfg.runtime.joint_names != ("gripper",)
        or cfg.runtime.control_hz != 50
        or cfg.sensors[cfg.runtime.force_instance].sample_rate_hz != 400
        or cfg.close_sign != 1
        or cfg.b601.control.profiles[0].mode != "force_pos"
        or not cfg.explicit_arm
        or not cfg.b601.preflight_report(cfg.safety, cfg.runtime)["configuration_valid"]
    ):
        raise ValueError("01-A 单轴配置或目标力范围不符")
    return cfg


def scheduled_goals(plan, item):
    """Validate every segment, including later setpoints, against the frozen force range."""
    goals = item.get("targets_N", [item["target_N"]])
    if (
        not goals
        or len(goals) != plan.get("targets_per_grasp", 1)
        or goals[0] != item["target_N"]
        or any(
            type(v) not in (float, int) or not plan["low"] <= v <= plan["high"] or v != round(v, 1)
            for v in goals
        )
    ):
        raise ValueError("本抓目标力序列与采集计划不一致")
    return goals


def windows(cfg, plan, item):
    """One contact clock and one grant for all scheduled I-P setpoints."""
    goals = scheduled_goals(plan, item)
    hold_ns = round(plan["hold_s"] * NS)
    cycle = CaptureSequence(tuple(goals), hold_ns) if len(goals) > 1 else None
    score = Window(
        cfg.teacher.force_target_N,
        hold_ns * len(goals),
        400_000_000,
        0.25,
        10_000_000,
        0.10,
        40_000_000,
    )
    if cycle:
        score = CaptureScore(**asdict(score), cycle=cycle)
    guard = CaptureWindow(
        score.duration_ns,
        cfg.teacher.contact_force_threshold_N,
        max(cfg.safety.max_open_speed_deg_s, cfg.safety.max_close_speed_deg_s),
        digest(asdict(score)),
        start_deg=capture_return(plan)["goal_deg"],
        approach_ns=6 * NS,
        last_slot_min_ns=5_000_000,
        cycle=cycle,
    )
    return score, guard


def setup(plan, item, folder):
    """Derive the fixed I-P contract for a single scheduled grasp."""
    cfg = profile(Path(plan["settings"]), folder, plan, item)
    score, guard = windows(cfg, plan, item)
    agent = ClassicalFeedback(cfg.teacher)
    info = dict(
        revision=plan["code"],
        source_sha256=plan["source_sha256"],
        profile="01-A",
        batch=plan["batch"],
        dataset=plan["dataset"],
        **item,
        policy=agent.identity,
        settings_sha256=plan["settings_sha256"],
        calibration_sha256=CALIBRATION,
        runtime=asdict(cfg.runtime),
        safety=asdict(cfg.safety),
        teacher=asdict(cfg.teacher),
        gripper_profile=asdict(cfg.b601.control.profiles[0]),
        score=asdict(score),
        supported=asdict(guard),
        minimum_coverage=0.95,
        required_band=0.80,
        return_limits=plan["return_limits"],
    )
    return cfg, agent, score, guard, info


def check_ready(base, item, doc, now):
    """Bind the foreground click to this placement, plan, and unconsumed ordinal."""
    site = base / item["station"]
    batch = read_bound(site, doc, "onsite.json", "onsite")
    plan = read_bound(base, batch, "lock.json", "lock")
    index = item["number"] - 1
    if (
        plan["purpose"] != "01-A"
        or plan["backend"] != "b601"
        or batch["purpose"] != "01-A"
        or plan["first_position"] != position_limits(capture_return(plan)["goal_deg"])
        or doc.get("first_position") is not (index == 0)
        or batch.get("first_position") != (plan["first_position"] if index == 0 else None)
        or doc["scope"] != digest(batch)
        or doc["site"] != base.as_posix()
        or doc["batch"] != batch["authority_id"]
        or doc["decision"] != "01-A"
        or doc["safety_confirmed"] is not True
        or not 0 <= now - doc["when"] < 30 * NS
        or not doc["click_ns"] <= doc["when"]
        or plan["continuous"] is not True
        or batch["path"] != base.resolve().as_posix()
        or plan["batch"] != base.name
        or batch["code"] != plan["code"]
        or batch["through"] != len(plan["order"])
        or not 0 <= index < batch["through"]
        or doc["item"] != plan["order"][index]
        or doc["item"] != item
        or item["slot"] != plan["placement"]
        or item["method"] != "fixed_ip"
        or (base / "STOP").exists()
        or (site / "STOP").exists()
    ):
        raise ValueError("未确认本抓的现场条件、摆位或排程")
    if index:
        prior = base / plan["order"][index - 1]["station"]
        record = json.loads((prior / "result.json").read_bytes())
        if (
            record["status"] != "complete"
            or record["opening"] != opening_manifest(prior)
            or record["batch"] != plan["batch"]
            or (prior / "STOP").exists()
        ):
            raise ValueError("前一抓尚未确认卸载")
    return plan, batch


def initial_scope(site, ready, approval, cfg):
    """Bind unloaded positioning to the same click and controller as grasp one."""
    item = ready["item"]
    plan, batch = check_ready(site.parent, item, ready, time.perf_counter_ns())
    expected, _, _, _, info = setup(plan, item, cfg.trace_root.parent)
    limits = plan["first_position"]
    if (
        item["number"] != 1
        or batch.get("first") != 1
        or ready.get("first_position") is not True
        or approval["profile"] != "01-A"
        or approval["station_path"] != site.as_posix()
        or approval["station"] != site.name
        or approval["batch_sha256"] != digest(batch)
        or approval["batch_lock"] != batch["lock"]
        or approval["target_N"] != item["target_N"]
        or any(
            approval.get(k) is not True
            for k in (
                "independent_support",
                "hands_clear",
                "stop_ready",
                "stationary_arm",
                "single_attempt",
                "teacher_limits",
                "object_range_confirmed",
                "object_intact",
                "unloaded_start",
                "post_readback",
            )
        )
        or approval["contract_sha256"] != digest(info)
        or approval["code"] != plan["code"]
        or approval["method"] != item["method"]
        or approval["slot"] != plan["placement"]
        or plan["calibration_sha256"] != CALIBRATION
        or plan["safety"] != digest(asdict(expected.safety))
        or cfg
        != replace(
            expected,
            teacher=replace(expected.teacher, force_target_N=0.0),
            initial_mode="position",
            initial_position_deg=limits["goal_deg"],
            initial_position_speed_deg_s=limits["speed_deg_s"],
            duration_s=limits["max_seconds"],
            runtime=replace(
                expected.runtime, object_id="fv05_initial_position", contact_condition_id="unloaded_initial"
            ),
        )
    ):
        raise ValueError("01-A 首抓定位仅限当前首抓、已确认的空载定位及绑定的开位")
    return batch, plan, item


def verify_hold(site, approval, info, cfg, policy, context, live, pre, now):
    """Match the actual hold to the approved batch before the Owner opens any device."""
    ready = read_bound(site, approval, "local-ready.json", "operator_sha256")
    item = ready["item"]
    plan, batch = check_ready(site.parent, item, ready, now)
    expected = profile(Path(plan["settings"]), cfg.trace_root.parent, plan, item)
    score, guard = windows(expected, plan, item)
    check_return_read(pre, plan["settings_sha256"], ending=True, goal_deg=guard.start_deg)
    if item["number"] == 1:
        from .fv05_station import verify_first_position

        verify_first_position(site, batch, info, pre)
    elif (site / "initial-01").exists():
        raise ValueError("仅本批首抓允许空载定位")
    if (
        cfg != expected
        or type(policy) is not ClassicalFeedback
        or policy.adaptive is not None
        or policy.source != "fixed_ip"
        or context.supported != guard
        or info["return_limits"] != plan["return_limits"]
        or info.get("targets_N") != item.get("targets_N")
        or digest(info["score"]) != digest(asdict(score))
        or info["profile"] != "01-A"
        or info["revision"] != plan["code"]
        or info["settings_sha256"] != plan["settings_sha256"]
        or info["calibration_sha256"] != CALIBRATION
        or info["batch"] != plan["batch"]
        or info["station"] != site.name
        or info["source_sha256"] != plan["source_sha256"]
        or info["slot"] != plan["placement"]
        or approval["authority_id"] != ready["id"]
        or approval["batch_sha256"] != digest(batch)
        or approval["batch"] != batch["authority_id"]
        or site.name != item["station"]
        or approval["target_N"] != item["target_N"]
        or approval["method"] != item["method"]
        or live.batch_stop != site.parent / "STOP"
        or live.check_site_stop()
        or pre["phase_seconds"] != [1.5]
        or pre["angle_batches"][0]["started_ns"] <= ready["when"]
    ):
        raise ValueError("01-A 现场许可与控制器配置不一致")


def verify_opening(site, batch, plan, request, item, approval, hold, cfg, stop):
    """Bind the independent return to this successful, disabled hold."""
    expected = profile(Path(plan["settings"]), cfg.trace_root.parent, plan, item)
    limits = capture_return(plan)
    state = check_opening_start(stop, plan["settings_sha256"], limits)
    if (
        plan["backend"] != "b601"
        or approval["purpose"] != "01-A"
        or approval["batch_sha256"] != digest(batch)
        or request["scope"] != digest(batch)
        or hold["controller"]["return_limits"] != limits
        or cfg.duration_s != limits["max_seconds"]
        or cfg.initial_position_speed_deg_s != limits["speed_deg_s"]
        or cfg.initial_position_deg != limits["goal_deg"]
        or hold["identity"]["method"] != "fixed_ip"
        or not hold["window_pass"]
        or hold.get("failure")
        or hold.get("trace_error")
        or not hold["validation"]["valid"]
        or hold["shutdown"]["fault_disposition"].get("error")
        or hold["controller"]["target_N"] != item["target_N"]
        or hold["controller"].get("targets_N") != item.get("targets_N")
        or hold["controller"]["teacher"] != asdict(expected.teacher)
        or cfg.teacher != replace(expected.teacher, force_target_N=0.0)
        or cfg.b601 != expected.b601
        or cfg.sensors != expected.sensors
        or cfg.safety != expected.safety
        or cfg.runtime
        != replace(
            expected.runtime, object_id="fv04_attended_unload", contact_condition_id="supported_post_stop"
        )
        or state["deg"] != json.loads((site / "closed.json").read_bytes())["after_deg"]
    ):
        raise ValueError("01-A 未核实正常结束、回开配置或独立停机读回")
    return limits, state
