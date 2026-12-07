"""Run a scoped, operator-confirmed B601 training and matched evaluation."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ["TEMP"])
from b601_resume_warm_e75d6781893949bab2ec99177492b039 import (
    emit, require_command, row_info, run_with_preflight, wait_command, wait_snapshot,
)

from b601_session import SessionController
from lerobot.force_control.tuning import save_settings
from lerobot.force_rl.config import RLConfig

HOLD_S = 30.
TARGETS = (1, 3, 5, 7, 10, 1, 10, 7, 5, 3, 1)
NS = 1_000_000_000


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def active_row(session):
    snap = session.snapshot()
    row = snap.telemetry
    if snap.state != "running" or row.get("phase") == "FAULT":
        raise RuntimeError(f"Session stopped: {row.get('failure_reason') or snap.error or snap.message}")
    error = row.get("rl", {}).get("request_error")
    if error:
        raise RuntimeError(error)
    return row


def train_cycle(session, row, cursor, saved_updates):
    previous = row["rl"]["target_segment_ns"]
    ordered = TARGETS[cursor % len(TARGETS):] + TARGETS[:cursor % len(TARGETS)]
    for ordinal, target in enumerate(ordered, start=1):
        row = wait_snapshot(
            session,
            lambda s: s.telemetry.get("rl", {}).get("target_segment_ns") != previous
            and s.telemetry.get("rl", {}).get("target_segment_ns") is not None,
            HOLD_S + 15, active=True,
        ).telemetry
        assert row["rl"]["requested_stage"] == "train"
        assert row["force_target_effective_N"] == target, (ordinal, target, row_info(row))
        previous = row["rl"]["target_segment_ns"]
        emit("train_segment", number=ordinal, **row_info(row))
    # Pause on the final hold, just before the scheduler advances to the next cycle.
    deadline = time.monotonic() + HOLD_S + 10
    while time.monotonic() < deadline:
        row = active_row(session)
        anchor = row["rl"]["target_segment_ns"]
        if anchor != previous or row["decision_anchor_ns"] - previous >= (HOLD_S - .12) * NS:
            assert row["rl"]["learner"]["actor_updates"] > saved_updates, row_info(row)
            emit("train_complete", last_elapsed_s=(row["decision_anchor_ns"] - previous) / NS,
                 **row_info(row))
            return wait_command(session, "pause", lambda r: r.get("rl", {}).get("requested_stage") == "pause")
        time.sleep(.03)
    raise TimeoutError("Training final plateau did not complete")


def prepare_initial_hold(session):
    request = session.request("target", {"value": 5.})
    row = wait_snapshot(session, lambda s: s.telemetry.get("force_target_effective_N") == 5.,
                        10, request=request, active=True).telemetry
    start = row["decision_anchor_ns"]
    end = time.monotonic() + 15
    while time.monotonic() < end:
        row = active_row(session)
        if row["decision_anchor_ns"] - start >= 7 * NS and abs(row["force_mean_N"] - 5.) <= .1:
            emit("matched_initial_hold", **row_info(row))
            return
        time.sleep(.03)
    raise TimeoutError("I-P 5 N initialization did not settle for the matched comparison")


def evaluate(session, command):
    first = wait_command(session, command, lambda row: row.get("rl", {}).get("evaluation_index") is not None)
    last = -1
    started = time.monotonic()
    frozen = first.get("rl", {}).get("model")
    if command == "evaluate_sac":
        assert frozen and frozen.startswith("sac:"), row_info(first)
    emit("evaluation_start", controller=command, **row_info(first))
    while time.monotonic() < started + HOLD_S * len(TARGETS) + 25:
        row = active_row(session)
        info = row["rl"]
        index = info["evaluation_index"]
        if info["requested_stage"] == "ip" and index is None:
            assert last == len(TARGETS) - 1, last
            emit("evaluation_complete", controller=command, frozen_model=frozen, **row_info(row))
            return
        assert info["requested_stage"] == command
        if index != last:
            assert index == last + 1, (last, index)
            assert row["force_target_effective_N"] == TARGETS[index], row_info(row)
            last = index
            emit("evaluation_segment", controller=command, **row_info(row))
        if command == "evaluate_sac":
            assert info["model"] == frozen, row_info(row)
        time.sleep(.04)
    raise TimeoutError(f"{command} did not complete")


def main(prior, output):
    draft = json.loads((prior / "reviewed.json").read_bytes())
    cfg = draft["config"]
    source = prior / "run" / "rl"
    previous = json.loads((prior / "run/result.json").read_bytes())
    assert previous["shutdown_evidence"]["fault_disposition"]["disabled_feedback_observed"]
    saved = previous["rl_final"]["rl"]["saved"]
    assert saved["updates"] == 25621 and saved["actor_updates"] == 18762
    assert digest(source / "bc.pt") == saved["progress"]["bc_sha256"]
    settings = json.loads((source / "config.json").read_bytes())
    assert settings["action"] == {"opening_deg_s": 3000., "closing_deg_s": 3000.,
                                  "learning_scale_deg_s": 20, "policy_limit_deg_s": 400}
    assert settings["reward"]["error_weight"] == 1.
    assert tuple(settings["session"]["evaluation_targets_N"]) == TARGETS
    assert settings["session"]["evaluation_rounds"] == 1
    assert cfg["teacher"]["force_target_N"] == 5 and cfg["runtime"]["joint_names"] == ["gripper"]
    settings["session"].update(target_hold_s=HOLD_S, evaluation_hold_s=HOLD_S,
                               evaluation_interval_s=settings["session"]["training_budget_s"])
    reviewed_settings = output / "session_settings.json"
    reviewed_settings.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    config = RLConfig.load(reviewed_settings)
    assert config.reward.version.endswith("922866a9d453fef8b0a224e1919fd5786b521c9ff04f3429ca3da333ceda52c3")
    checkpoint = source / "last.pt"
    assert checkpoint.is_file() and (source / "deployment.pt").is_file()
    cursor = saved["progress"]["target_index"]
    emit("source_checked", checkpoint=str(checkpoint), sha256=digest(checkpoint),
         resume_cursor=cursor, targets=TARGETS, hold_s=HOLD_S, reward=config.reward.version)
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
        profile = cfg["b601"]["control"]["profiles"][0]
        safety = cfg["safety"]
        lower = max(profile["minimum_deg"], safety["soft_q_min_deg"])
        upper = min(profile["maximum_deg"], safety["soft_q_max_deg"])
        if row["joint_status_code"] != 0 or not lower <= row["q_measured_deg"] <= upper:
            raise RuntimeError(f"Read-only feedback not ready: angle {row['q_measured_deg']}, status {row['joint_status_code']}")
        emit("fresh_readonly", angle_deg=row["q_measured_deg"], drive_status=row["joint_status_code"],
             force_N=row["force_mean_N"])
        request = session.request("start", {
            "mode": "approach", "confirmed": True,
            "rl": {"settings": settings, "object_id": cfg["runtime"]["object_id"],
                   "bc_checkpoint": str(source / "bc.pt"),
                   "deployment_checkpoint": str(source / "deployment.pt"),
                   "resume_checkpoint": str(checkpoint)},
        })
        snap = wait_snapshot(session, lambda s: s.state == "running" or bool(s.log_path), 205, request=request)
        assert snap.state == "running", (snap.state, snap.message, snap.error)
        emit("running", **row_info(snap.telemetry))
        wait_snapshot(session, lambda s: s.telemetry.get("phase") == "FORCE_TRACK"
                      and (s.telemetry.get("force_mean_N") or 0) >= 4.5, 15, active=True)
        wait_command(session, "shadow_bc", lambda r: r.get("rl", {}).get("shadow_bc_verified"))
        wait_command(session, "bc", lambda r: r.get("rl", {}).get("bc_submitted"))
        row = wait_command(session, "train", lambda r: r.get("rl", {}).get("stage") == "critic_warmup"
                           and r.get("rl", {}).get("critic_ready"))
        emit("critic_resumed", **row_info(row))
        row = wait_command(session, "enable_actor", lambda r: r.get("rl", {}).get("actor_updates_enabled"))
        emit("actor_enabled", **row_info(row))
        train_cycle(session, row, cursor, saved["actor_updates"])
        prepare_initial_hold(session)
        evaluate(session, "evaluate_sac")
        prepare_initial_hold(session)
        evaluate(session, "evaluate_ip")
        request = session.request("rl_command", {"value": "finish"})
        emit("finish_requested")
        snap = wait_snapshot(session, lambda s: bool(s.log_path) and s.state == "disconnected",
                             180, request=request)
        emit("terminal", state=snap.state, exit_confirmed=snap.exit_confirmed,
             result=snap.log_path, errors=list(snap.result_errors))
    except BaseException as exc:
        emit("session_problem", error=repr(exc))
        session.stop()
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            snap = session.snapshot()
            if snap.state in {"disconnected", "recovery_required"}:
                emit("terminal", state=snap.state, exit_confirmed=snap.exit_confirmed,
                     result=snap.log_path, errors=list(snap.result_errors))
                break
            time.sleep(.05)
        raise
    finally:
        session.close()
        while not session.closed:
            time.sleep(.05)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] != "--operator-confirmed":
        raise SystemExit("This run requires explicit on-site mechanical confirmation.")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
