"""01-A fixed I-P profile and checks for the existing attended FV04 Owner claims."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from lerobot.force_control.tuning import build_config, read_settings
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration

from .fv04_online import ClassicalFeedback, TeacherApproachWindow
from .fv04_scoring import Window
from .fv04_station import RETURN_LIMITS, check_return_read, digest, opening_manifest, read_bound
from .pilot_data import sha256_file

# Same installed calibration and communication, drive, sensor and safety settings as the
# reviewed static station. Neither the previous study's target nor its gains are pinned.
CALIBRATION = "25a43aeec278b2c4333188cf4d8b75297173f19c5c8cd7978072e8abf9234ec8"
SETTINGS = "acc70212a596a16841e64de09cfe3f6dcfa2ad0d8c9cbc58507b9730545b744a"
NS = 1_000_000_000


@dataclass(frozen=True)
class CaptureWindow(TeacherApproachWindow):
    """Use the existing native loss guard, including before the first feedback write."""

    stop_on_loss: bool = True
    start_deg: float = RETURN_LIMITS["goal_deg"]
    start_tolerance_deg: float = RETURN_LIMITS["tolerance_deg"]


def profile(settings, folder, plan, item):
    """Construct and validate the single-axis configuration without creating a transport."""
    target = item["target_N"]
    overrides = {
        "target_N": str(target),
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
    cfg = build_config(
        {**values, **overrides},
        enabled,
        B601GripperCalibration.load(calibration),
        folder / "trace",
        initial_mode="approach",
    )
    cfg = replace(cfg, duration_s=10.0)
    cfg.validate()
    for value in (plan["low"], plan["high"], target):
        cfg.teacher.validate_target(value)
    if (
        not 0 < plan["low"] <= target <= plan["high"]
        or target != round(target, 1)
        or cfg.runtime.joint_names != ("gripper",)
        or cfg.runtime.control_hz != 50
        or cfg.sensors[cfg.runtime.force_instance].sample_rate_hz != 400
        or cfg.close_sign != 1
        or cfg.teacher.contact_force_threshold_N != 0.10
        or cfg.teacher.gripper_follow_speed_deg_s != 100
        or cfg.b601.control.profiles[0].mode != "force_pos"
        or not cfg.explicit_arm
        or not cfg.b601.preflight_report(cfg.safety, cfg.runtime)["configuration_valid"]
    ):
        raise ValueError("01-A 单轴配置或目标力范围不符")
    return cfg


def windows(cfg):
    """Keep the original single-target contact and scoring clocks."""
    score = Window(cfg.teacher.force_target_N, 3 * NS, 400_000_000, 0.25, 10_000_000, 0.10, 40_000_000)
    guard = CaptureWindow(
        score.duration_ns,
        cfg.teacher.contact_force_threshold_N,
        max(cfg.safety.max_open_speed_deg_s, cfg.safety.max_close_speed_deg_s),
        digest(asdict(score)),
        approach_ns=6 * NS,
        last_slot_min_ns=5_000_000,
    )
    return score, guard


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
        or doc["decision"] != "01-A"
        or doc["safety_confirmed"] is not True
        or not 0 <= now - doc["when"] < 30 * NS
        or not doc["click_ns"] <= doc["when"]
        or (not plan["continuous"] and now - doc["click_ns"] >= 30 * NS)
        or batch["path"] != base.resolve().as_posix()
        or plan["batch"] != base.name
        or batch["code"] != plan["code"]
        or batch["through"] != len(plan["order"])
        or not 0 <= index < batch["through"]
        or doc["item"] != plan["order"][index]
        or doc["item"] != item
        or item["slot"] != plan["placement"]
        or item["method"] != "fixed_ip"
        or plan["return_limits"] != RETURN_LIMITS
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


def verify_hold(site, approval, info, cfg, policy, context, live, pre, now):
    """Recompute the approved stationary profile before the Owner opens any device."""
    ready = read_bound(site, approval, "local-ready.json", "operator_sha256")
    item = ready["item"]
    plan, batch = check_ready(site.parent, item, ready, now)
    expected = profile(Path(plan["settings"]), cfg.trace_root.parent, plan, item)
    score, guard = windows(expected)
    check_return_read(pre, plan["settings_sha256"], ending=True)
    if (
        cfg != expected
        or type(policy) is not ClassicalFeedback
        or policy.adaptive is not None
        or policy.source != "fixed_ip"
        or context.supported != guard
        or info["score"] != asdict(score)
        or info["profile"] != "01-A"
        or info["revision"] != plan["code"]
        or info["settings_sha256"] != plan["settings_sha256"]
        or info["calibration_sha256"] != CALIBRATION
        or info["batch"] != plan["batch"]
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
    state = check_return_read(stop, plan["settings_sha256"])
    if (
        plan["backend"] != "b601"
        or approval["purpose"] != "01-A"
        or approval["batch_sha256"] != digest(batch)
        or request["scope"] != digest(batch)
        or hold["identity"]["method"] != "fixed_ip"
        or not hold["window_pass"]
        or hold.get("failure")
        or hold.get("trace_error")
        or not hold["validation"]["valid"]
        or hold["shutdown"]["fault_disposition"].get("error")
        or hold["controller"]["target_N"] != item["target_N"]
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
