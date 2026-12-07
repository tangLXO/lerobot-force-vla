"""One supervised, bounded continuation of real B601 SAC training."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import draccus
import torch

from train import FROZEN, OUT, STOP, digest, write_report


sys.path.insert(0, str(STOP.parent))
import run_single as common
from session_helpers import set_target, wait_command, wait_snapshot


TRAINING_CYCLE = ((5, 30), (3, 45), (10, 15), (1, 45))
SOURCE = FROZEN / "training/last.pt"
BC = FROZEN / "training/bc.pt"
ACTOR = FROZEN / "deployment.pt"


def prepare(folder, cycles, repriced):
    operator = json.loads((FROZEN / "operator_settings.json").read_bytes())
    config = common.build_config(operator["values"], operator["enabled"],
        common.B601GripperCalibration.load(operator["calibration_file"]), folder / "pending", initial_mode="approach")
    common.check_config(draccus.encode(config), 2.5, 12.0)
    settings = json.loads((SOURCE.parent / "config.json").read_bytes())
    plateaus = TRAINING_CYCLE * cycles
    source, actor = SOURCE, ACTOR
    migration = None
    if repriced:
        previous = json.loads((OUT / "live01/training_summary.json").read_bytes())
        migration = json.loads((OUT / "live02_seed/migration.json").read_bytes())
        source, actor = Path(migration["checkpoint"]), Path(previous["deployment"])
        assert digest(source) == migration["checkpoint_sha256"] and digest(actor) == previous["deployment_sha256"]
        assert previous["checkpoint_sha256"] == migration["source_sha256"]
    checkpoint = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    if migration:
        assert migration["matched_rows"] == len(checkpoint["replay"]["rows"]) == previous["replay_rows"]
        assert checkpoint["reward_version"] == checkpoint["replay"]["reward_version"] == migration["new_version"]
        assert checkpoint["reward_config"] == {**settings["reward"], "late_weight": 2.0}
        settings["reward"] = checkpoint["reward_config"]
    else:
        assert digest(actor) == common.BALANCED_SHA
    assert settings["reward"] == checkpoint["reward_config"] and settings["sac"] == checkpoint["sac_config"]
    assert digest(BC) == checkpoint["progress"]["bc_sha256"]
    assert all(torch.equal(value, checkpoint["actor"][key]) for key, value in
               torch.load(actor, weights_only=True, map_location="cpu")["actor"].items())
    duration = sum(t for _, t in plateaus)
    assert checkpoint["progress"]["contact_s"] + duration + 120 < settings["session"]["training_budget_s"]
    return operator, settings, {
        "scope": "supervised live SAC continuation", "source": str(source), "actor": str(actor),
        "source_sha256": digest(source), "actor_sha256": digest(actor), "bc_sha256": digest(BC),
        "start_critic_updates": checkpoint["updates"], "start_actor_updates": checkpoint["actor_updates"],
        "start_replay_rows": len(checkpoint["replay"]["rows"]), "plateaus_N_s": plateaus,
        "training_plateaus_total_s": duration, "safety": common.EXPECTED["safety"],
        "action": settings["action"], "reward": settings["reward"],
        "reward_migration": migration, "initial_critic_updates": 300 if migration else 100,
        "formal_comparison_stop_marker": str(STOP),
    }


def live_row(session, folder):
    snapshot = session.snapshot()
    row = snapshot.telemetry
    if (folder / "STOP").exists():
        raise RuntimeError("Run-local STOP requested")
    if snapshot.state != "running" or row.get("phase") == "FAULT" or row.get("failure_reason"):
        raise RuntimeError(row.get("failure_reason") or snapshot.error or snapshot.message)
    rl = row.get("rl", {})
    if rl.get("request_error") or rl.get("learner_error"):
        raise RuntimeError(str(rl.get("request_error") or rl.get("learner_error")))
    speed = row.get("u_label_deg_s")
    if row.get("clip_flags") or row.get("safety_override") or speed is not None and not math.isfinite(speed):
        raise RuntimeError("Unexpected live safety intervention or nonfinite action")
    return row


def train_plateaus(session, folder, plan):
    wait_command(session, "shadow_bc", lambda row: row.get("rl", {}).get("shadow_bc_verified"))
    wait_command(session, "bc", lambda row: row.get("rl", {}).get("bc_submitted"))
    wait_command(session, "train", lambda row: row.get("rl", {}).get("stage") == "critic_warmup"
                 and row.get("rl", {}).get("critic_ready"))
    until = time.monotonic() + 30
    while time.monotonic() < until:
        row = live_row(session, folder)
        learner = row["rl"]["learner"]
        if learner["updates"] >= plan["start_critic_updates"] + plan["initial_critic_updates"] and (learner.get("replay_size") or 0) > plan["start_replay_rows"]:
            assert learner["actor_updates"] == plan["start_actor_updates"]
            break
        time.sleep(0.025)
    else:
        raise TimeoutError("Fresh replay and critic update gate did not pass")
    wait_command(session, "enable_actor", lambda row: row.get("rl", {}).get("actor_updates_enabled"))
    common.emit("actor_updates_started", **common.row_info(live_row(session, folder)))
    for index, (target, seconds) in enumerate(plan["plateaus_N_s"], 1):
        row = set_target(session, target)
        anchor = row["rl"]["target_segment_ns"]
        common.emit("live_training_segment", index=index, seconds=seconds, **common.row_info(row))
        deadline, report_after = time.monotonic() + seconds + 10, 15
        while time.monotonic() < deadline:
            row = live_row(session, folder)
            rl = row["rl"]
            assert rl["requested_stage"] == "train" and rl["actor_updates_enabled"]
            assert row["force_target_effective_N"] == target and rl["target_segment_ns"] == anchor
            elapsed = (row["decision_anchor_ns"] - anchor) / 1e9
            if elapsed >= seconds:
                common.emit("live_training_segment_complete", index=index, elapsed_s=elapsed, **common.row_info(row))
                break
            if elapsed >= report_after:
                common.emit("live_training_progress", index=index, elapsed_s=elapsed, **common.row_info(row))
                report_after += 15
            time.sleep(0.025)
        else:
            raise TimeoutError(f"Training segment {index} did not complete")


def verify_initial_contact(session, folder):
    since = None
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        row = live_row(session, folder)
        stamp = row["decision_anchor_ns"]
        stable = row.get("force_valid") and row.get("feedback_valid") and abs(row["force_mean_N"] - 5) <= 0.1
        if stable:
            since = stamp if since is None else since
            if stamp - since >= 3e9:
                common.emit("initial_contact_verified", **common.row_info(row))
                return
        else:
            since = None
        time.sleep(0.025)
    raise TimeoutError("Initial 5 N contact did not remain in band for 3 s")


def main(args):
    folder = OUT / args.run_id
    operator, settings, plan = prepare(folder, args.cycles, args.repriced)
    if args.prepare_only:
        write_report(OUT / "hardware_plan.json", plan)
        print(json.dumps({"stage": "offline_prepared", "plan": str(OUT / "hardware_plan.json"),
                          "training_seconds": plan["training_plateaus_total_s"], "source": plan["source"]}), flush=True)
        return
    if not args.operator_confirmed:
        raise RuntimeError("Current on-site monitoring, independent protection and object setup must be confirmed")
    folder.mkdir(exist_ok=False)
    common.LOG = folder / "events.jsonl"
    write_report(folder / "plan.json", plan)
    write_report(folder / "operator_settings.json", operator)
    write_report(folder / "session_settings.json", settings)

    def review(output, *, reviewed_config):
        common.check_config(json.loads(Path(reviewed_config).read_bytes())["config"], 2.5, 12.0)
        return common.review_existing(output, reviewed_config=reviewed_config)

    session = common.SessionController(settings_path=folder / "operator_settings.json",
        calibration_path=operator["calibration_file"], output_root=folder, gripper_only=True,
        services={"run_in_process": common.run_with_preflight, "review": review})
    session.set_preview_enabled(False)
    session.start()
    try:
        wait_snapshot(session, lambda s: s.state == "disconnected", 10)
        request = session.request("connect")
        wait_snapshot(session, lambda s: s.state == "monitoring" and s.telemetry.get("joint_valid")
                      and s.telemetry.get("force_valid"), 20, request=request)
        stamps = set()
        until = time.monotonic() + 2
        while time.monotonic() < until:
            snapshot = session.snapshot()
            row = snapshot.telemetry
            assert snapshot.state == "monitoring" and row.get("joint_status_code") == 0
            assert row.get("joint_valid") and row.get("force_valid") and -270 <= row["q_measured_deg"] <= 0
            stamps.add(row["decision_anchor_ns"])
            time.sleep(0.05)
        assert len(stamps) >= 5
        common.emit("fresh_readonly_preflight", samples=len(stamps), q_deg=row["q_measured_deg"],
                    force_N=row["force_mean_N"], status=row["joint_status_code"])
        request = session.request("start", {"mode": "approach", "confirmed": True,
            "rl": {"settings": settings, "object_id": "bottle", "bc_checkpoint": str(BC),
                   "deployment_checkpoint": plan["actor"], "resume_checkpoint": plan["source"]}})
        snapshot = wait_snapshot(session, lambda s: s.state == "running" or bool(s.log_path), 205, request=request)
        if snapshot.state != "running":
            raise RuntimeError(snapshot.error or snapshot.message)
        wait_snapshot(session, lambda s: s.telemetry.get("phase") == "FORCE_TRACK", 15, active=True)
        verify_initial_contact(session, folder)
        train_plateaus(session, folder, plan)
        request = session.request("rl_command", {"value": "finish"})
        common.emit("finish_requested")
        snapshot = wait_snapshot(session, lambda s: s.state == "disconnected" and bool(s.log_path), 180, request=request)
        result = json.loads(Path(snapshot.log_path).read_bytes())
        shutdown = result["shutdown_evidence"]
        saved = result["rl_final"]["rl"]["saved"]
        assert shutdown["fault_disposition"]["disabled_feedback_observed"] and shutdown["transport_closed"]
        assert result["complete"] and not result["errors"]
        assert saved["actor_updates"] > plan["start_actor_updates"] and saved["updates"] > plan["start_critic_updates"]
        terminal = {"status": "complete", "result": str(snapshot.log_path), "saved": saved, "shutdown": shutdown}
        write_report(folder / "terminal.json", terminal)
        common.emit("live_training_saved", **{key: saved[key] for key in ("path", "deployment_path", "updates", "actor_updates")})
    except BaseException as exc:
        session.stop()
        (folder / "STOP").write_text(str(exc), encoding="utf-8")
        common.emit("training_stopped", error=repr(exc))
        until = time.monotonic() + 120
        while time.monotonic() < until:
            snapshot = session.snapshot()
            if snapshot.state in {"disconnected", "recovery_required"}:
                break
            time.sleep(0.05)
        write_report(folder / "terminal.json", {"status": "stopped", "reason": repr(exc),
                     "state": snapshot.state, "result": str(snapshot.log_path) if snapshot.log_path else None,
                     "exit_confirmed": snapshot.exit_confirmed, "errors": list(snapshot.result_errors)})
        raise
    finally:
        session.close()
        while not session.closed:
            time.sleep(0.05)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="live01")
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--repriced", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--operator-confirmed", action="store_true")
    args = parser.parse_args()
    if args.cycles <= 0:
        parser.error("--cycles must be positive")
    main(args)
