"""Run the same long, frozen force schedule through the existing B601 Owner."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SOURCE = ROOT / "hardware_full_steps_20261109_114700"
PRIOR = SOURCE / "f88e171229a3473c88ceafb5d1cda95b"
MODELS = ROOT / "force_rate_damping_20261109/seed_42"
sys.path[:0] = [os.environ["TEMP"], str(SOURCE)]
from b601_resume_warm_e75d6781893949bab2ec99177492b039 import (
    emit,
    row_info,
    run_with_preflight,
    wait_command,
    wait_snapshot,
)
from b601_session import SessionController
from run_confirmed import active_row, digest, prepare_initial_hold

from lerobot.force_control.tuning import save_settings
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import load_policy

HOLD_S = 15.0
PLATEAUS = ((5, 180), (3, 60)) + ((10, 15), (1, 45)) * 3
TARGETS = tuple(target for target, duration in PLATEAUS for _ in range(int(duration / HOLD_S)))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def evaluate(session, label, command, model):
    first = wait_command(session, command, lambda r: r.get("rl", {}).get("evaluation_index") == 0)
    emit("evaluation_started", arm=label, **row_info(first))
    last_index = -1
    deadline = time.monotonic() + HOLD_S * len(TARGETS) + 25
    while time.monotonic() < deadline:
        row = active_row(session)
        info = row["rl"]
        index = info["evaluation_index"]
        if info["requested_stage"] == "ip" and index is None:
            assert last_index == len(TARGETS) - 1, last_index
            emit("evaluation_complete", arm=label, **row_info(row))
            return
        assert info["requested_stage"] == command and info["model"] == model, row_info(row)
        assert not info["learner"].get("actor_updates") and not info["actor_updates_enabled"]
        if index != last_index:
            assert index == last_index + 1 and row["force_target_effective_N"] == TARGETS[index], row_info(row)
            last_index = index
            emit("evaluation_segment", arm=label, elapsed_s=index * HOLD_S, **row_info(row))
        time.sleep(.04)
    raise TimeoutError(f"{label} evaluation did not complete")


def run_arm(arm, include_ip):
    output = OUT / arm
    output.mkdir(exist_ok=False)
    source = PRIOR / "run/rl"
    candidate = MODELS / f"{arm}_actor1500.pt"
    draft = json.loads((PRIOR / "reviewed.json").read_bytes())
    settings = json.loads((source / "config.json").read_bytes())
    settings["session"].update(evaluation_hold_s=HOLD_S, evaluation_targets_N=TARGETS, evaluation_rounds=1)
    settings_path = output / "session_settings.json"
    write_json(settings_path, settings)
    config = RLConfig.load(settings_path)
    actor, norm, scale, contract = load_policy(candidate)
    _, base_norm, base_scale, base_contract = load_policy(source / "bc.pt")
    assert scale == config.action == base_scale and norm == base_norm and actor.config == config.model
    assert all(contract.get(k) == v for k, v in base_contract.items())
    assert contract["sac_updates"] == 39768 and contract["sac_actor_updates"] == 31408
    model_hash = digest(candidate)
    model = f"deploy:{model_hash[:12]}"
    plan = {
        "arm": arm, "model": model, "candidate": str(candidate), "sha256": model_hash,
        "source": str(source), "ip_baseline": include_ip, "weights_frozen": True,
        "plateaus": PLATEAUS, "schedule": TARGETS, "hold_s": HOLD_S,
        "action": settings["action"],
    }
    write_json(output / "validation_plan.json", plan)
    operator = output / "operator_settings.json"
    save_settings(operator, draft["operator_values"], draft["operator_toggles"], draft["calibration"]["path"])
    session = SessionController(
        settings_path=operator, calibration_path=draft["calibration"]["path"],
        output_root=output, gripper_only=True, services={"run_in_process": run_with_preflight},
    )
    session.set_preview_enabled(False)
    session.start()
    try:
        wait_snapshot(session, lambda s: s.state == "disconnected", 10)
        request = session.request("connect")
        snap = wait_snapshot(session, lambda s: s.state == "monitoring" and s.telemetry.get("joint_valid")
                             and s.telemetry.get("force_valid"), 20, request=request)
        row = snap.telemetry
        cfg = draft["config"]
        profile = cfg["b601"]["control"]["profiles"][0]
        safety = cfg["safety"]
        lower = max(profile["minimum_deg"], safety["soft_q_min_deg"])
        upper = min(profile["maximum_deg"], safety["soft_q_max_deg"])
        assert row["joint_status_code"] == 0 and lower <= row["q_measured_deg"] <= upper
        emit("fresh_readonly", arm=arm, angle_deg=row["q_measured_deg"],
             drive_status=row["joint_status_code"], force_N=row["force_mean_N"])
        request = session.request("start", {
            "mode": "approach", "confirmed": True,
            "rl": {"settings": settings, "object_id": cfg["runtime"]["object_id"],
                   "bc_checkpoint": str(source / "bc.pt"), "deployment_checkpoint": str(candidate)},
        })
        snap = wait_snapshot(session, lambda s: s.state == "running" or bool(s.log_path), 205, request=request)
        assert snap.state == "running", (snap.state, snap.message, snap.error)
        wait_snapshot(session, lambda s: s.telemetry.get("phase") == "FORCE_TRACK"
                      and (s.telemetry.get("force_mean_N") or 0) >= 4.5, 15, active=True)
        prepare_initial_hold(session)
        if include_ip:
            evaluate(session, "I-P", "evaluate_ip", None)
            prepare_initial_hold(session)
        wait_command(session, "shadow_bc", lambda r: r.get("rl", {}).get("shadow_bc_verified"))
        wait_command(session, "bc", lambda r: r.get("rl", {}).get("bc_submitted"))
        wait_command(session, "shadow", lambda r: r.get("rl", {}).get("shadow_deployment_verified"))
        wait_command(session, "ip", lambda r: r.get("rl", {}).get("requested_stage") == "ip")
        prepare_initial_hold(session)
        evaluate(session, arm, "evaluate_sac", model)
        request = session.request("rl_command", {"value": "finish"})
        emit("finish_requested", arm=arm)
        snap = wait_snapshot(session, lambda s: bool(s.log_path) and s.state == "disconnected", 180, request=request)
        emit("terminal", arm=arm, state=snap.state, exit_confirmed=snap.exit_confirmed,
             result=snap.log_path, errors=list(snap.result_errors))
        result = json.loads(Path(snap.log_path).read_bytes())
        shutdown = result["shutdown_evidence"]
        assert shutdown["fault_disposition"]["disabled_feedback_observed"] and shutdown["transport_closed"]
        assert not result["errors"], result["errors"]
    except BaseException as exc:
        emit("session_problem", arm=arm, error=repr(exc))
        session.stop()
        end = time.monotonic() + 120
        while time.monotonic() < end:
            snap = session.snapshot()
            if snap.state in {"disconnected", "recovery_required"}:
                emit("terminal", arm=arm, state=snap.state, exit_confirmed=snap.exit_confirmed,
                     result=snap.log_path, errors=list(snap.result_errors))
                break
            time.sleep(.05)
        raise
    finally:
        session.close()
        while not session.closed:
            time.sleep(.05)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator-confirmed", action="store_true", required=True)
    parser.add_argument("--arms", nargs="+", choices=("A", "B", "C"), default=("B", "A", "C"))
    parser.add_argument("--with-ip", action="store_true")
    args = parser.parse_args()
    for index, arm in enumerate(args.arms):
        run_arm(arm, args.with_ip and index == 0)
