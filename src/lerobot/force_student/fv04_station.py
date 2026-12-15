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
    if (
        uuid.UUID(uid).hex != uid
        or approval["station_path"] != site.as_posix()
        or approval["station"] != site.name
        or token["session"] != directory.name
        or token["authority_id"] != uid
        or token["purpose"] != approval["purpose"]
        or not approval["authorization_source"].strip()
        or not approval["grasp_point"].strip()
        or approval["purpose"] != "independent_response_check"
        or info["profile"] != "bottles_teacher_supported_v1"
        or approval["profile"] != info["profile"]
        or info["method"] != "calibration"
        or approval["method"] != info["method"]
        or not (
            token["target"]
            == info["target_N"]
            == approval["target_N"]
            == context.target.target_force_N
            == 3.0
        )
        or policy.adaptive is not None
        or policy.source != "fixed_ip"
        or (config.teacher.kp_deg_per_N, config.teacher.ki_deg_per_N_s) != (2.5, 12.0)
        or info["slot"] != approval["slot"]
        or info["slot"] not in ("A", "B")
        or info["policy"] != policy.identity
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
