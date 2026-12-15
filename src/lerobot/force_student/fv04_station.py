"""Bind the single approved physical comparison to its exact run directory before any I/O."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path


def digest(value):
    """Stable cross-process comparison including dataclass tuple/list conversions."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read_bound(site, token, name, field):
    """Parse only the bytes covered by a local single-use record."""
    raw = (site / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != token[field]:
        raise ValueError("Comparison evidence changed after binding")
    return json.loads(raw)


def stage_binding(base, through):
    """Bind the reviewed handoffs to this batch and the actual immutable control receipts."""
    if through not in (32, 48):
        raise ValueError("Unknown stage")
    batch = json.loads((base / "onsite.json").read_bytes())
    lock = read_bound(base, batch, "lock.json", "lock")
    if (
        batch["path"] != base.resolve().as_posix()
        or batch["through"] not in (32, 48)
        or batch["through"] < through
        or batch["code"] != lock["code"]
        or len(lock["order"]) != 48
        or (base / "STOP").exists()
    ):
        raise ValueError("Invalid stage or stopped batch")
    handoffs = []
    controls = []
    accepted = 0
    for row in lock["order"][:through]:
        d = base / row["station"]
        obs = json.loads((d / "observed.json").read_bytes())
        closed = read_bound(d, obs, "closed.json", "closed_sha256")
        execution = read_bound(d, closed, "physical-01/execution.json", "receipt")
        if (
            closed["item"] != row
            or closed["version"] != batch["code"]
            or (d / "STOP").exists()
            or not all(closed[k] is True for k in ("closed", "disabled", "reviewed"))
            or obs["normal"] is not True
            or obs["unloaded"] is not True
            or obs["intervention"] is not False
            or execution["physical"] is not True
            or not execution["window_pass"]
            or not execution["score"]["accepted"]
            or execution["code"] != batch["code"]
        ):
            raise ValueError("Stage has unresolved control or observation")
        controls.append(closed["receipt"])
        accepted += execution["score"]["accepted"]
        handoffs.append(
            digest(
                {
                    name: hashlib.sha256((d / name).read_bytes()).hexdigest()
                    for name in (
                        "observed.json",
                        "local-ready.json",
                        "physical-consumed.json",
                        "approval.json",
                        "owner-claimed.json",
                        "open-passive.json",
                        "post-stop.json",
                        "physical-01/preflight.json",
                        "isolated-mock/execution.json",
                        "physical-01/trace/manifest.json",
                    )
                }
            )
        )
    return {
        "through": through,
        "code": batch["code"],
        "batch_sha256": digest(batch),
        "lock": batch["lock"],
        "controls": controls,
        "handoffs": handoffs,
        "accepted": accepted,
        "no_reselection": True,
    }


def verify_stage(base, through):
    """Verify the prior control audit before crossing the registered 32 or 48 boundary."""
    path = base / ("interim.json" if through == 32 else "finished.json")
    if not path.is_file():
        raise ValueError(f"Missing {through}-row audit")
    result = json.loads(path.read_bytes())
    expected = stage_binding(base, through)
    if any(result.get(k) != v for k, v in expected.items()) or set(
        result.get("adaptive_effective_by_slot", {})
    ) != {"A", "B"}:
        raise ValueError("Unbound control audit")


def check_development(site, approval, info, config, policy, observed_at):
    """Verify the attended row against the original frozen order, operator click and previous handoff."""
    base = site.parent
    batch = json.loads((base / "onsite.json").read_bytes())
    lock = read_bound(base, batch, "lock.json", "lock")
    local = read_bound(site, approval, "local-ready.json", "operator_sha256")
    number = approval["number"]
    if (
        batch["purpose"] != "two_bottle_development"
        or lock["purpose"] != batch["purpose"]
        or batch["authority_id"] != approval["batch"]
        or batch["authorization_source"] != approval["authorization_source"]
        or batch["lock"] != approval["batch_lock"]
        or batch["path"] != base.resolve().as_posix()
        or batch["through"] not in (32, 48)
        or type(number) is not int
        or not 1 <= number <= batch["through"]
        or batch["code"] != info["revision"]
        or lock["code"] != info["revision"]
        or local["safety_confirmed"] is not True
        or local["decision"] != "explicit_local_click"
        or local["id"] != approval["authority_id"]
        or local["site"] != batch["path"]
        or not 0 <= observed_at - local["when"] < 30_000_000_000
        or (base / "STOP").exists()
        or info["profile"] != "bottles_field_23_v1"
        or info["target_N"] not in (2.0, 3.0)
        or info["tune_sha256"] != lock["tune"]
        or lock["physical"] is not False
        or len(lock["order"]) != 48
    ):
        raise ValueError("Missing attended 2/3 N batch evidence")
    row = lock["order"][number - 1]
    if (
        local["item"] != row
        or site.name != row["station"]
        or row["station"] != f"V{number:02}"
        or row["method"] != info["method"]
        or row["slot"] != info["slot"]
        or row["target_N"] != info["target_N"]
        or config.runtime.object_id != "development_bottle_" + row["slot"]
        or row["number"] != number
        or (number > 32 and not (base / "interim.json").is_file())
    ):
        raise ValueError("Unknown, skipped or mismatched row")
    if number > 32:
        verify_stage(base, 32)
    if number > 1:
        prev = base / f"V{number - 1:02}"
        obs = json.loads((prev / "observed.json").read_bytes())
        record = read_bound(prev, obs, "closed.json", "closed_sha256")
        if (
            (prev / "STOP").exists()
            or obs["unloaded"] is not True
            or obs["normal"] is not True
            or obs["intervention"] is not False
            or not all(record[k] is True for k in ("closed", "disabled", "reviewed"))
            or record["item"] != lock["order"][number - 2]
        ):
            raise ValueError("Previous row did not close normally")
    if row["method"] in ("fixed", "adaptive"):
        if (
            policy.learned
            or policy.source != row["method"] + "_ip"
            or [config.teacher.kp_deg_per_N, config.teacher.ki_deg_per_N_s] != lock["methods"][row["method"]]
            or (policy.adaptive is not None) != (row["method"] == "adaptive")
            or (
                policy.adaptive is not None
                and (
                    info["adaptive_sha256"] != lock["adaptive"]
                    or asdict(policy.adaptive.config) != info["adaptive"]
                    or policy.adaptive.config.source != "onsite_development"
                )
            )
        ):
            raise ValueError("Unverified calibrated comparator")
    elif (
        not policy.learned
        or config.student is None
        or config.student.checkpoint_sha256 != policy.identity["sha256"]
        or policy.identity["method"] != row["method"]
        or [policy.identity["epoch"], policy.identity["sha256"]] != lock["weights"][row["method"]]
    ):
        raise ValueError("Unverified development student")


def verify_station_bytes(config, policy, context, live, observed_at):
    """Read and verify immutable station evidence at a stated time. No claim or actuation."""
    path = Path(config.trace_root).resolve()
    directory = path.parent
    site = directory.parent
    if path.name != "trace" or directory.name != "physical-01" or path.exists() or (site / "STOP").exists():
        raise ValueError("Unknown or consumed supported comparison")
    token = json.loads((site / "physical-consumed.json").read_bytes())
    approval = read_bound(site, token, "approval.json", "approval")
    mock = read_bound(site, token, "isolated-mock/execution.json", "mock")
    pre = read_bound(site, token, "open-passive.json", "passive")
    info = read_bound(site, token, "physical-01/preflight.json", "contract")
    uid = approval["authority_id"]
    if approval["purpose"] == "two_bottle_development":
        check_development(site, approval, info, config, policy, observed_at)
        if getattr(live, "batch_stop", None) != site.parent / "STOP":
            raise ValueError("Batch stop channel missing")
    elif (
        approval["purpose"] != "independent_response_check"
        or info["profile"] != "bottles_teacher_supported_v1"
        or info["method"] != "calibration"
        or info["target_N"] != 3.0
        or policy.adaptive is not None
        or policy.source != "fixed_ip"
        or (config.teacher.kp_deg_per_N, config.teacher.ki_deg_per_N_s) != (2.5, 12.0)
    ):
        raise ValueError("Unrecognized comparison purpose or gains")
    if (
        uuid.UUID(uid).hex != uid
        or approval["station_path"] != site.as_posix()
        or approval["station"] != site.name
        or token["session"] != directory.name
        or token["authority_id"] != uid
        or token["purpose"] != approval["purpose"]
        or not approval["authorization_source"].strip()
        or not approval["grasp_point"].strip()
        or approval["profile"] != info["profile"]
        or approval["method"] != info["method"]
        or not (token["target"] == info["target_N"] == approval["target_N"] == context.target.target_force_N)
        or info["slot"] != approval["slot"]
        or info["slot"] not in ("A", "B")
        or info["policy"] != policy.identity
        or context.checkpoint_sha256 != policy.identity["sha256"]
        or approval["code"] != info["revision"]
        or approval["contract_sha256"] != digest(info)
        or digest(asdict(config.runtime)) != digest(info["runtime"])
        or asdict(config.safety) != info["safety"]
        or asdict(config.teacher) != info["teacher"]
        or asdict(context.supported) != info["supported"]
        or context.coordinate_token != info["calibration_sha256"]
        or mock["controller"] != info
        or mock["physical"]
        or not mock["window_pass"]
        or mock["code"] != info["revision"]
        or mock["identity"]["sha256"] != policy.identity["sha256"]
        or pre["settings_sha256"] != info["settings_sha256"]
        or not pre["final_disabled_observed"]
        or pre["motor_commands"] != 0
        or pre.get("error")
        or pre["cleanup_errors"]
        or not pre["force_resources_released"]
        or not pre["angle_resources_released"]
        or pre["force_overflow"]
        or not 0 < observed_at - pre["raw_force"][-1]["arrival_timestamp_ns"] < 30_000_000_000
        or live.stopfile.resolve() != site / "STOP"
        or not callable(getattr(live, "start_site_monitor", None))
        or any(
            approval.get(k) is not True
            for k in (
                "independent_support",
                "hands_clear",
                "stop_ready",
                "stationary_arm",
                "single_attempt",
                "teacher_limits",
                "bottle_body",
                "unloaded_start",
                "intact_and_closed",
                "post_readback",
            )
        )
    ):
        raise ValueError("Missing or mismatched station decision")
    return site, uid, token["approval"]


def claim_comparison(config, policy, context, live):
    """Exclusively claim a new station receipt with the live monotonic clock, before any I/O."""
    site, uid, approval_digest = verify_station_bytes(config, policy, context, live, time.perf_counter_ns())
    if (site / "physical-01" / "execution.json").exists():
        raise ValueError("Station attempt already ended")
    with (site / "owner-claimed.json").open("x", encoding="utf8") as f:
        json.dump(
            {"authority_id": uid, "approval": approval_digest, "attempt": asdict(context.stamp.attempt)}, f
        )
