"""One frozen v3b screen with explicit, distinct site authority for each placement mode."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict

from lerobot.force_rl.fv05_v3b.common import MS, S0, STUDY, sha

from .fv04_station import check_return_read, digest, read_bound, return_limits
from .fv05_online_v3b import JointDeployment, JointWindow
from .fv05_screen_fixed import FIXED, authorize, prior_hash, verify_line
from .fv05_v3b_learning import ADAPT, adaptation_lock, authorize_follow

PURPOSE = "fv05_v3b_attended_screen"
OUTWARD = "fv05_v3b_screen_outward"
LIMITS = return_limits(-255.0, travel=50.0, timeout=3.5)
WEIGHTS = {"S0": S0, "v3b": "6a532dc9f349d7fb82ebc4a726c719f4466984f0242a3fb2575af7275cf8006a"}
PLAN = "40b5b3d1fc68eb90af9561498915a34905e434a365de0894b9911aba22c9098a"
SETTINGS = "4c38791f940ba4cee01236c9ff8716e6d9ba0b89193142f1d67fbf262a9e67e9"
CALIBRATION = "25a43aeec278b2c4333188cf4d8b75297173f19c5c8cd7978072e8abf9234ec8"
SAFETY = "bc6dc550cd82b7c712c355d1878ea9c180864b9a186ced9d7185a02f9088f6cd"
PROFILE = "658694bccd3fd0e9e76bf8f7c35418d476f99379fef0d69d62f2e93689da1623"
TEACHER = "9bb31ec73c96907e4cfa1fc8ce828e8da0ad12c81d3446daa424ff2af52a5063"


def order(design, *, fixed=False):
    """Map a pre-registered design to fixed station names. This does not give permission."""
    if digest(design) != PLAN or len(design) != 24:
        raise ValueError("Screen order or weights changed")
    return [
        {
            "station": f"V3B-{p['number']:02}",
            "number": p["number"],
            "slot": p["slot"],
            "method": p["model"],
            "target_N": p["goal"],
            "plan": {**p, "design_only": False, "reposition_each": not fixed},
        }
        for p in design
    ]


def check_lock(lock):
    """Require the exact frozen order, passive profile, opening bounds and mock receipts."""
    if lock["purpose"] == ADAPT:
        return adaptation_lock(lock)
    design = [{**r["plan"], "design_only": True, "reposition_each": True} for r in lock["order"]]
    if (
        lock["purpose"] != PURPOSE
        or lock["study"] != STUDY
        or lock["weights"] != WEIGHTS
        or lock.get("mode") not in (None, FIXED)
        or lock["order"] != order(design, fixed=lock.get("mode") == FIXED)
        or any(r["plan"]["design_only"] is not False for r in lock["order"])
        or lock["return_limits"] != LIMITS
        or len(lock["fixtures"]) != 24
        or lock["settings_sha256"] != SETTINGS
        or lock["calibration_sha256"] != CALIBRATION
    ):
        raise ValueError("Changed FV05 v3b screening scope")


def check_batch(base, batch, lock):
    """Check local enrollment and the separately rehearsed outward stroke before either Owner."""
    check_lock(lock)
    if lock["purpose"] == ADAPT:
        authorize_follow(base, batch, lock)
    elif lock.get("mode") == FIXED:
        authorize(base, batch, lock)
    if (
        batch["purpose"] != lock["purpose"]
        or batch["through"] != len(lock["order"])
        or batch["code"] != lock["code"]
        or batch["path"] != base.resolve().as_posix()
        or batch["lock"] != sha(base / "lock.json")
        or batch["opening_rehearsal"] != sha(base / "opening.json")
        or batch["mode"] != lock.get("mode", "attended_reposition_each")
        or (base / "STOP").exists()
        or not batch["opening_authorization"].strip()
        or not batch["authorization_source"].strip()
        or uuid.UUID(batch["authority_id"]).hex != batch["authority_id"]
    ):
        raise ValueError("No local v3b screening enrollment")
    opening = read_bound(base, batch, "opening.json", "opening_rehearsal")
    if (
        opening["limits"] != LIMITS
        or opening["version"] != lock["code"]
        or len(opening["cases"]) != 7
        or any(r["passed"] is not True for r in opening["cases"])
    ):
        raise ValueError("Opening rehearsal does not match this code or return")


def check_click(site, approval, batch, lock):
    """Bind the local decision, placement and stop channel to exactly one slot."""
    base = site.parent
    number = approval["number"]
    if type(number) is not int or not 1 <= number <= len(lock["order"]):
        raise ValueError("Outside the 24-grasp screen")
    item = lock["order"][number - 1]
    click = read_bound(site, approval, "local-ready.json", "operator_sha256")
    fixed = batch["mode"] == FIXED
    if fixed:
        index = batch["numbers"].index(number)
        previous = prior_hash(base, batch, index)
        if (
            click["ordinal"] != index + 1
            or click["batch_sha256"] != digest(batch)
            or click["direction"] != batch["direction"]
            or item["slot"] != batch["fixed_slot"]
        ):
            raise ValueError("Decision detached from the supervised block")
    else:
        previous = None if number == 1 else sha(base / lock["order"][number - 2]["station"] / "observed.json")
    if (
        click["item"] != item
        or click["id"] != approval["authority_id"]
        or click["decision"] != (FIXED if fixed else "explicit_local_click")
        or click["site"] != base.resolve().as_posix()
        or click["safety_confirmed"] is not True
        or click["repositioned"] is not (not fixed)
        or click["return_limits"] != LIMITS
        or click["one_monitored_return"] is not True
        or click["role"] != item["plan"]["role"]
        or click["previous"] != previous
        or approval["purpose"] != lock["purpose"]
        or approval["batch"] != batch["authority_id"]
        or approval["batch_lock"] != batch["lock"]
        or approval["batch_sha256"] != digest(batch)
        or approval["slot"] != item["slot"]
        or approval["method"] != item["method"]
        or approval["station"] != site.name
        or site.name != item["station"]
        or approval["target_N"] != item["target_N"]
        or approval["role"] != item["plan"]["role"]
        or (site / "STOP").exists()
        or (base / "STOP").exists()
    ):
        raise ValueError("Unconfirmed or mismatched local placement")
    return item, click


def mock_contract(info):
    """Only the fixture evidence marker and design flag differ between mock and physical."""
    return {
        **info,
        "plan": {**info["plan"], "design_only": True},
        "supported": {**info["supported"], "evidence": "mock"},
    }


def check_policy(info, item):
    """Check identity, scoring, safety and the original position control profile together."""
    supported = JointWindow(**info["supported"])
    plan = item["plan"]
    expected = {
        "target_n": item["target_N"],
        "duration_ns": 5000 * MS,
        "dwell_ns": 400 * MS,
        "band_n": 0.10,
        "max_gap_ns": 15 * MS,
        "min_effect_n": 0.1,
        "max_control_gap_ns": 40 * MS,
    }
    if (
        info["profile"] != STUDY
        or info["plan"] != plan
        or info["policy"]["sha256"] != plan["sha256"]
        or info["method"] != item["method"]
        or info["target_N"] != item["target_N"]
        or info["slot"] != item["slot"]
        or supported.role != plan["role"]
        or supported.evidence != "physical"
        or supported.number != item["number"]
        or supported.goal != item["target_N"]
        or supported.slot != item["slot"]
        or supported.model != item["method"]
        or supported.parent_sha256 != plan["sha256"]
        or ("phase" not in plan and (plan["sha256"] != WEIGHTS[item["method"]] or plan["role"] != "screen"))
        or info["score"] != expected
        or supported.approach_ns != 6000 * MS
        or supported.minimum_contact_n != 0.1
        or supported.speed_deg_s != 3000
        or info["stop_on_contact_loss"] is not True
        or info["prewrite_min_ns"] != 5 * MS
        or info["minimum_coverage"] != 0.95
        or info["required_band"] != 0.8
        or info["fixture_start"] != LIMITS["goal_deg"]
        or info["settings_sha256"] != SETTINGS
        or info["calibration_sha256"] != CALIBRATION
        or digest(info["safety"]) != SAFETY
        or digest(info["gripper_profile"]) != PROFILE
        or info["teacher"]["force_target_N"] != item["target_N"]
        or digest({**info["teacher"], "force_target_N": 5.0}) != TEACHER
    ):
        raise ValueError("Non-frozen policy, timing or hardware parameters")


def verify_screen(site, approval, info, config, policy, context, live, pre, now, mock):
    """Perform read-only cross-checks before the existing Owner may claim this attempt."""
    base = site.parent
    batch = json.loads((base / "onsite.json").read_bytes())
    lock = read_bound(base, batch, "lock.json", "lock")
    check_batch(base, batch, lock)
    item, click = check_click(site, approval, batch, lock)
    if batch["mode"] == FIXED:
        verify_line(base, batch, lock, click, item, live, now)
    elif item["number"] > 1:
        from .fv04_station import opening_manifest

        previous = lock["order"][item["number"] - 2]
        prev = base / previous["station"]
        seen = read_bound(prev, click, "observed.json", "previous")
        closed = read_bound(prev, seen, "closed.json", "closed_sha256")
        if (
            (prev / "STOP").exists()
            or seen["normal"] is not True
            or seen["unloaded"] is not True
            or seen["intervention"] is not False
            or seen["opening_sha256"] != opening_manifest(prev)
            or closed["item"] != previous
            or closed["batch_sha256"] != digest(batch)
            or not seen["operator_confirmed_ns"] < click["when"]
        ):
            raise ValueError("No complete prior unload with independent observation")
    elif batch["first_decision"] != click["id"]:
        raise ValueError("Unbound first placement")
    check_policy(info, item)
    expected_mock = mock_contract(info)
    if (
        not isinstance(policy, JointDeployment)
        or not isinstance(context.supported, JointWindow)
        or asdict(context.supported) != info["supported"]
        or policy.window != context.supported
        or info["revision"] != lock["code"]
        or live.batch_stop.resolve() != base / "STOP"
        or live.stop.is_set()
        or (site / "closed.json").exists()
        or (site / "observed.json").exists()
        or not 0 <= now - click["when"] < 30_000 * MS
        or not click["when"] < pre["angle_batches"][0]["started_ns"] < now
        or config.backend != "b601"
        or not config.explicit_arm
        or config.dry_run
        or not config.allow_motion
        or config.runtime.joint_names != ("gripper",)
        or config.runtime.control_hz != 50
        or config.runtime.object_id != "development_bottle_" + item["slot"]
        or config.runtime.contact_condition_id != "supported_bottle_body_" + item["slot"]
        or config.student.checkpoint_sha256 != item["plan"]["sha256"]
        or config.student.mode != "student"
        or config.duration_s != 12.0
        or config.initial_mode != "approach"
        or config.b601.control.fault_action != "disable_gripper"
        or config.b601.startup_mode != "prepare_disabled_gripper"
        or len(config.b601.control.profiles) != 1
        or digest(asdict(config.b601.control.profiles[0])) != PROFILE
        or lock["fixtures"][item["number"] - 1] != sha(site / "isolated-mock" / "execution.json")
        or mock["controller"] != expected_mock
        or mock["score"]["accepted"] != mock["replay_equal"]
        or not mock["score"]["complete"]
        or mock["score"]["accepted"] <= 0
        or mock["fv05_clock"] != "controlled_substeps"
        or not mock["validation"]["valid"]
    ):
        raise ValueError("The attended v3b slot does not match its local fixture")
    check_return_read(pre, SETTINGS, ending=True, goal_deg=LIMITS["goal_deg"])
    return expected_mock


def check_return(base, batch, lock, user, row, grip, closed, hold):
    """Authorize just the separately monitored normal return tied to this stopped grasp."""
    check_batch(base, batch, lock)
    site = base / row["station"]
    item, click = check_click(site, grip, batch, lock)
    check_policy(hold["controller"], item)
    if (
        row != item
        or user["trigger"] != OUTWARD
        or user["scope"] != digest(batch)
        or user["limits"] != LIMITS
        or user["item"] != row
        or user["decision_id" if batch["mode"] == FIXED else "click_id"] != click["id"]
        or user.get("ordinal") != click.get("ordinal")
        or user["batch"] != batch["authority_id"]
        or user["rehearsal"] != batch["opening_rehearsal"]
        or user["grasp"] != sha(site / "closed.json")
        or user["site"] != base.resolve().as_posix()
        or closed["batch_sha256"] != digest(batch)
        or closed["item"] != row
        or closed["operator_stop"]
        or not all(closed[k] is True for k in ("closed", "disabled", "resources_released", "reviewed"))
        or hold["identity"]["sha256"] != item["plan"]["sha256"]
        or hold["physical"] is not True
    ):
        raise ValueError("Unexpected v3b opening request")
    if (
        hold.get("failure")
        or hold.get("trace_error")
        or not hold.get("window_pass")
        or not hold["score"]["complete"]
        or hold["score"]["within_window_fault"]
        or hold["score"]["intervention"]
        or hold["score"]["evidence_errors"]
        or hold["score"]["accepted"] <= 0
        or hold["score"]["accepted"] != hold["replay_equal"]
        or not hold["last_fault"]
        or not set(hold["last_fault"]).issubset(
            {"fv04_supported_window_end", "RuntimeError('fv04_supported_window_end')"}
        )
    ):
        raise ValueError("Interrupted holds cannot authorize a normal v3b return")
    return LIMITS
