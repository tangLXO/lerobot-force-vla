"""Independent single outward return for V3B-03 with explicit post-interruption user approval."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from lerobot.force_rl.fv05_v3b.common import bound, read

from .fv04_station import check_return_read, digest, read_bound
from .fv05_screen import CALIBRATION, LIMITS, PROFILE, SAFETY, SETTINGS

BASE = Path.home() / "Desktop/lerobot-force-vla/outputs/fv05/v3b/field/return_B03_20261217_1401"
DIRECTION = "c99cc86a7af42de429c65e58f8513ef949979ae064561669ddae0640c91f50b5"
OBSERVATION = "6aee96459cd2c79248cd7be53ac8e30308867f9a674bcb93de0f7e34977c994a"
POSE = -243.91250914635017
COMMAND = "v3b_B03_return_20261217_1401"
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
    """Verify the new return instruction and preserve the interrupted B ledger."""
    decision = read(bound(BASE / "direction.json", DIRECTION))
    observation = read(bound(BASE.parent / decision["reference"], OBSERVATION))
    state_at_b(observation)
    original = BASE.parent / decision["original_station"]
    closed = read(
        bound(original / "closed.json", "e609e113216192302b7e82bb37f36a8441fccf7fd6632f29836268fd9ec642f8")
    )
    hold = read_bound(original, closed, "physical-01/execution.json", "receipt")
    bound(original.parent / "fault.json", "7cffeee99c59ce090a81c5d5f30ab272623134d45bc32be6400bede957782978")
    if (
        closed["post"] != OBSERVATION
        or closed["operator_stop"]
        or not closed["disabled"]
        or not closed["resources_released"]
        or not closed["closed"]
        or closed["reviewed"]
        or hold["window_pass"]
        or hold["score"]["accepted"] != 1
        or hold["last_fault"] != ["intertick_io: ValueError: Native force below supported contact criterion"]
        or not hold["shutdown"]["transport_closed"]
        or not hold["shutdown"]["fault_disposition"]["disabled_feedback_observed"]
        or (original / "STOP").exists()
    ):
        raise ValueError("Unexpected prior hold")
    if not (original.parent / "STOP").is_file() or (original / "opening-01").exists():
        raise ValueError("Original halted B attempt has changed")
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
        or now >= 421_000_000_000_000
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
