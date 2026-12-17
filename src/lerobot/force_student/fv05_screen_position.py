"""The operator-directed outward positioning of the newly placed B bottle, independent of A."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from lerobot.force_rl.fv05_v3b.common import bound, read

from .fv04_station import check_return_read, digest, read_bound
from .fv05_screen import CALIBRATION, LIMITS, PROFILE, SAFETY, SETTINGS

BASE = Path.home() / "Desktop/lerobot-force-vla/outputs/fv05/v3b/field/position_B_20261217_1352"
DIRECTION = "fc63e966b07dc84b33802f3d5853bf43158197e45fc506ae1a3446154eb8d2de"
OBSERVATION = "3d9ad7cd6196d24246039fff495beb4b55bda05e4498eb8be263c9baa37f3ecd"
POSE = -242.44809424310122
COMMAND = "v3b_B_position_20261217_1352"
OPTIONS = {"goal_deg": -255.0, "travel": 50.0, "timeout": 3.5}


def state_at_b(raw):
    """Only the observed, stationary B placement. Loaded A and a changed pose cannot be used."""
    state = check_return_read(raw, SETTINGS, **OPTIONS)
    if any(
        abs(j["position_deg"] - POSE) > LIMITS["tolerance_deg"]
        for b in raw["angle_batches"]
        for j in b["feedback"]
        if j["name"] == "gripper"
    ) or any(
        abs(p["values"][finger + ".normal_force"]) >= 0.5
        for p in raw["raw_force"]
        for finger in ("left", "right")
    ):
        raise ValueError("The new B placement differs from the independent passive observation")
    return state


def prior():
    """Verify the user's new B instruction and preserve the interrupted A ledger."""
    decision = read(bound(BASE / "direction.json", DIRECTION))
    observation = read(bound(BASE.parent / decision["reference"], OBSERVATION))
    state_at_b(observation)
    original = BASE.parent / decision["original_station"]
    bound(original / "closed.json", "cbb1ce829a946eb4c65b8c120fa0f8da320868c93c0b8aac536ca2d8989d9b7b")
    if not (original.parent / "STOP").is_file() or (original / "opening-01").exists():
        raise ValueError("Original halted A attempt has changed")
    return observation


def claim_position(config, move, live, dest, token, request):
    """Claim a single fresh, outward-only Owner session. Never re-enable a terminated screen."""
    if dest != BASE / "B/opening-01" or request["trigger"] != COMMAND:
        raise ValueError("Wrong positioning station")
    observation = prior()
    before = read_bound(dest, token, "unload-before.json", "before")
    profile = read_bound(dest, token, "profile.json", "profile")
    rehearsal = read_bound(BASE, request, "mock/return.json", "rehearsal")
    fresh = state_at_b(before)
    now = time.perf_counter_ns()
    if (
        request["direction"] != DIRECTION
        or request["observation"] != OBSERVATION
        or not observation["angle_batches"][-1]["completed_ns"]
        < request["when"]
        < before["angle_batches"][0]["started_ns"]
        < before["raw_force"][-1]["arrival_timestamp_ns"]
        < now
        or not before["angle_batches"][-1]["completed_ns"] < now
        or now - request["when"] >= 30_000_000_000
        or now >= 420_900_000_000_000
        or move.direction != -1
        or asdict(move) != {**LIMITS, "measured_deg": fresh["deg"]}
        or profile["limits"] != LIMITS
        or profile["code"] != rehearsal["code"]
        or profile["code"] != request["code"]
        or not rehearsal["valid"]
        or rehearsal["physical"]
        or rehearsal["limits"] != {**LIMITS, "measured_deg": POSE}
        or profile["settings_sha256"] != SETTINGS
        or profile["calibration_sha256"] != CALIBRATION
        or digest(profile["safety"]) != SAFETY
        or config.trace_root.resolve() != dest / "trace"
        or config.trace_root.exists()
        or any((dest / f).exists() for f in ("return.json", "closed.json", "owner-claimed.json"))
        or any((BASE / f).exists() for f in ("completed.json", "STOP", "fault.json"))
        or live.stopfile.resolve() != dest.parent / "STOP"
        or live.batch_stop.resolve() != BASE / "STOP"
        or getattr(live, "abort", None) is None
        or live.check_site_stop()
        or config.dry_run
        or not config.allow_motion
        or config.backend != "b601"
        or config.teacher.force_target_N != 0
        or config.runtime.joint_names != ("gripper",)
        or config.b601.port != "COM22"
        or config.b601.startup_mode != "prepare_disabled_gripper"
        or config.b601.control.fault_action != "disable_gripper"
        or len(config.b601.control.profiles) != 1
        or digest(asdict(config.b601.control.profiles[0])) != PROFILE
        or asdict(config.safety) != profile["safety"]
        or asdict(config.teacher) != profile["teacher"]
        or config.runtime.object_id != "fv04_attended_unload"
        or digest(asdict(config.runtime)) != digest(profile["runtime"])
    ):
        raise ValueError("Unverified directed opening")
    with (dest / "owner-claimed.json").open("x", encoding="utf8") as f:
        json.dump({"request": token["request"], "when": now}, f)
