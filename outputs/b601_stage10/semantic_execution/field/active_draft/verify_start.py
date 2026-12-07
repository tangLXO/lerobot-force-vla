"""Offline arithmetic on the measured resting start, without constructing any hardware transport."""

import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_control.tuning import build_config, read_settings
from lerobot.force_control.types import ControlInputs, ForceObservation
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration
from lerobot.robots.rebot_b601_follower.control_protocol import encode_position

HERE = Path(__file__).parent


def check():
    """Use original encoder, Teacher and Safety for first proposal and both raw peak counterexamples."""
    src = HERE.parent / "passive_after_pressure_01.json"
    evidence = json.loads(src.read_text(encoding="utf-8"))
    state = evidence["analysis"]["phase_results"]["manual_unload_rest"]["terminal_half_median"]
    cfg, toggles, path = read_settings(HERE / "owner_settings.json")
    profile = build_config(
        cfg, toggles, B601GripperCalibration.load(path), HERE / "unused", initial_mode="force"
    )
    left, right, q = (state[k] for k in ("left_N", "right_N", "q_close_deg"))
    mapping = evidence["angle_batches"][-1]["feedback"][-1]["mapping_values"]
    servo = profile.b601.control.profiles[0]
    startup = replace(servo, minimum_deg=profile.safety.q_min_deg, maximum_deg=profile.safety.q_max_deg)
    wire = encode_position(7, q, q, startup, tuple(mapping)).wire_position_deg
    teacher = ForceTeacher(profile.teacher, profile.close_sign)
    teacher.arm()
    teacher.start(0, wire, mode="force", force_N=(left + right) / 2)
    stamp = 1_000_000_000
    force = ForceObservation(left, right, stamp, stamp, 1)
    current = ControlInputs(stamp, 0.02, q, wire, force, stamp, stamp)
    proposal = teacher.propose(current)
    decision = SafetySupervisor(profile.safety, profile.close_sign).apply(current, proposal)
    safe = decision.q_after_safety_deg
    assert safe is not None and safe < wire and servo.minimum_deg <= safe <= servo.maximum_deg
    faults = {}
    for side, limit in (
        ("left_N", profile.safety.hard_force_limit_left_N),
        ("right_N", profile.safety.hard_force_limit_right_N),
    ):
        altered = replace(current, force=replace(current.force, **{side: limit}))
        faults[side] = (
            SafetySupervisor(profile.safety, profile.close_sign)
            .apply(altered, teacher.propose(altered))
            .fault_reason
        )
        assert faults[side] == f"{side.split('_')[0]}_force_hard_limit"
    return {
        "evidence": src.name,
        "evidence_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "nominal_dt_s": current.dt_control_s,
        "rest": state,
        "target_n": profile.teacher.force_target_N,
        "disabled_preload_wire_deg": wire,
        "startup_rounding_deg": wire - q,
        "first_proposed_deg": proposal.q_candidate_deg,
        "first_after_safety_deg": safe,
        "first_wire_deg": encode_position(7, safe, q, servo, tuple(mapping)).wire_position_deg,
        "faults_at_exact_hard_ceiling": faults,
        "effective_teacher": asdict(profile.teacher),
        "effective_safety": asdict(profile.safety),
        "drive_ratio": servo.torque_ratio,
        "drive_velocity_deg_s": math.degrees(servo.velocity_wire_code / 100),
        "actual_hardware_action": False,
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
