"""Exercise the RL Teacher workflow with the real Owner and an in-memory gripper."""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

import torch

from lerobot.datasets.sensor_window import SensorStreamReader
from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.runtime import RuntimeConfig
from lerobot.force_control.trace import CONTROL_FILE, MANIFEST_FILE
from lerobot.scripts.lerobot_force_teacher import ForceTeacherRunConfig, RLDeploymentConfig, run

from .config import RLConfig, SessionConfig
from .learner import BCConfig, SACConfig, SACLearner
from .model import ActionScale, ModelConfig
from .offline import run_offline
from .report import export_report


class _DemoLive:
    """Drive the same acknowledged request channel used by the workbench."""

    commands = (
        "shadow_bc",
        "bc",
        "train",
        "enable_actor",
        "pause",
        "train",
        "evaluate_ip",
        "evaluate_bc",
        "evaluate_sac",
        "shadow",
        "deploy",
        "finish",
    )

    def __init__(self, target: float, warmup_updates: int) -> None:
        self.stop = threading.Event()
        self.latest = None
        self.target = target
        self.warmup_updates = warmup_updates
        self.sent = []
        self.error = None
        self.continue_after_updates = 0

    def take(self) -> tuple[str, str] | None:
        """Wait for each previous request to take effect before advancing."""
        row = self.latest
        if row is None or row.get("phase") != "FORCE_TRACK":
            return None
        rl = row.get("rl", {})
        stage = rl.get("requested_stage")
        if rl.get("request_error"):
            self.error = rl["request_error"]
            self.stop.set()
            return None
        updates = rl.get("learner", {}).get("updates", 0)
        source, _, version = str(rl.get("model")).partition(":")
        trained_actor = source == "sac" and version.isdecimal() and int(version) > self.warmup_updates
        ready = (
            stage == "ip" and (row.get("force_mean_N") or 0.0) >= 0.8 * self.target,
            stage == "shadow" and rl.get("shadow_bc_verified"),
            stage == "bc" and rl.get("bc_submitted"),
            stage == "train" and rl.get("critic_ready"),
            stage == "train" and trained_actor,
            stage == "pause" and row.get("gripper_action_source") != "force_rl",
            stage == "train" and updates > self.continue_after_updates,
            stage == "ip",
            stage == "ip",
            stage == "ip",
            stage == "shadow" and rl.get("shadow_verified"),
            stage == "deploy" and row.get("gripper_action_source") == "force_rl",
        )
        step = len(self.sent)
        if step == len(self.commands):
            return None
        if not ready[step]:
            return None
        command = self.commands[step]
        if command == "train" and stage == "pause":
            self.continue_after_updates = updates
        self.sent.append(command)
        return "rl_command", command


def run_demo(config_path: Path, checkpoint: Path, output: Path) -> dict:
    """Run Shadow, BC, SAC, pause/resume, frozen comparisons, deployment and save."""
    config_path, checkpoint, output = (Path(path).resolve() for path in (config_path, checkpoint, output))
    config = RLConfig.load(config_path)
    target = config.session.target_min_N
    teacher = TeacherConfig.fake(
        force_target_N=target,
        target_max_N=config.session.target_max_N,
        gripper_follow_speed_deg_s=5.0,
        contact_force_threshold_N=0.3 * target,
    )
    hard_force = max(15.0, 2.0 * config.session.target_max_N)
    travel = max(25.0, 2.0 * hard_force)
    safety = SafetyConfig.fake(
        q_min_deg=-travel,
        q_max_deg=travel,
        max_close_speed_deg_s=max(5.0, config.action.closing_deg_s),
        max_open_speed_deg_s=max(5.0, config.action.opening_deg_s),
        hard_force_limit_left_N=hard_force,
        hard_force_limit_right_N=hard_force,
        force_max_age_ms=100.0,
        joint_feedback_max_age_ms=100.0,
        decision_max_age_ms=60.0,
        max_dt_s=0.15,
    )
    runtime = RuntimeConfig(object_id="synthetic_rl_demo", feedback_budget_ms=50.0, tick_deadline_ms=100.0)
    output.mkdir(parents=True, exist_ok=False)
    live = _DemoLive(target, config.sac.warmup_updates)
    duration = 30 + 3 * config.session.evaluation_rounds * (
        len(config.session.evaluation_targets_N) * config.session.evaluation_hold_s
    )
    profile = ForceTeacherRunConfig(
        backend="fake",
        dry_run=True,
        allow_motion=True,
        explicit_arm=True,
        initial_mode="approach",
        close_sign=1,
        teacher=teacher,
        safety=safety,
        runtime=runtime,
        trace_root=output / "trace",
        duration_s=duration,
        startup_timeout_s=5.0,
        shutdown_timeout_s=5.0,
        fake_sample_rate_hz=400.0,
        rl=RLDeploymentConfig(settings=config_path, bc_checkpoint=checkpoint),
    )
    trace = run(profile, live=live)
    if live.error:
        raise RuntimeError(f"Fake Owner rejected {live.sent[-1]}: {live.error}")
    saved = (trace.get("rl_final", {}).get("rl") or {}).get("saved") or {}
    if not saved.get("path") or live.sent != list(live.commands):
        raise RuntimeError(f"Demo ended before save after commands {live.sent}")
    checkpoint_path = Path(saved["path"])
    if not trace["valid"]:
        raise RuntimeError(f"Demo trace is invalid: {trace['errors']}")
    with (profile.trace_root / CONTROL_FILE).open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    stages = {row.get("rl", {}).get("stage") for row in rows}
    expected_stages = set(live.commands) - {"finish", "shadow_bc", "enable_actor"} | {"finished"}
    if config.sac.warmup_updates:
        expected_stages.add("critic_warmup")
    if missing := expected_stages - stages:
        raise RuntimeError(f"Demo trace is missing stages {sorted(missing)}")
    if any(row.get("phase") == "RELEASE" for row in rows):
        raise RuntimeError("Demo stop unexpectedly appended a release")
    learner, replay, _, progress = SACLearner.load(checkpoint_path)
    if learner.updates <= config.sac.warmup_updates or len(replay) < config.sac.batch_size:
        raise RuntimeError("Saved demo did not exercise online SAC updates")
    manifest = json.loads((profile.trace_root / MANIFEST_FILE).read_text(encoding="utf-8"))
    sidecar = manifest["metadata"]["rl_sidecar"]
    if sidecar["state"] != "saved" or sidecar["end_reason"] != "finished":
        raise RuntimeError(f"Demo Sidecar was not saved on finish: {sidecar}")
    reader = SensorStreamReader(
        Path(sidecar["root"]),
        instance=runtime.force_instance,
        episode_uid=sidecar["episode_uid"],
        verify="full",
    )
    raw, sync = reader.read_raw(), reader.read_sync()
    if reader.manifest["sidecar_schema_version"] != 2 or len(sync) != sidecar["frame_count"] or len(raw) < 2:
        raise RuntimeError("Demo Sidecar v2 does not contain its expected Raw and Sync evidence")
    raw_span = (raw[-1]["timestamp_ns"] - raw[0]["timestamp_ns"]) / 1e9
    if raw_span <= 0:
        raise RuntimeError("Demo Sidecar Raw timestamps do not cover a positive interval")
    comparison = export_report([profile.trace_root], output / "comparison")["runs"][0]
    rescored = comparison["reward"]["raw_rescore"]
    if (
        not comparison["trace_complete"]
        or not rescored["count"]
        or rescored["count"] != rescored["matching_recorded_count"]
    ):
        raise RuntimeError(f"Demo reward evidence did not reproduce the recorded values: {rescored}")
    summary = {
        "event": "complete",
        "source": "synthetic_demo",
        "hardware_status": "hardware_not_tested",
        "output": str(output),
        "summary": str(output / "demo_summary.json"),
        "trace": str(profile.trace_root),
        "checkpoint": str(checkpoint_path),
        "comparison": str(output / "comparison" / "report.json"),
        "commands": live.sent,
        "stages": sorted(stage for stage in stages if stage is not None),
        "terminal_state": trace["terminal_state"],
        "faults": comparison["faults"],
        "sidecar": {**sidecar, "raw_rows": len(raw), "measured_raw_hz": (len(raw) - 1) / raw_span},
        "replay_rows": len(replay),
        "learner_updates": learner.updates,
        "progress": progress,
        "timing": comparison["timing"],
        "raw_rescore": rescored,
    }
    with (output / "demo_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def run_full_demo(output: Path, *, progress=None) -> dict:
    """Generate software-only inputs, train a small BC actor, and exercise the fake Owner."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = RLConfig(
        model=ModelConfig(gru_width=16, state_widths=(16,), actor_widths=(32,), critic_widths=(32,)),
        action=ActionScale(opening_deg_s=2, closing_deg_s=2),
        bc=BCConfig(epochs=15, batch_size=32),
        sac=SACConfig(batch_size=16, warmup_updates=8, exploration_std=0.05),
        session=SessionConfig(
            target_max_N=2.0,
            target_hold_s=0.24,
            training_budget_s=60.0,
            evaluation_interval_s=20.0,
            evaluation_hold_s=0.26,
            evaluation_rounds=1,
            evaluation_targets_N=(1.0, 2.0),
            replay_capacity=1024,
            learner_device="cpu",
            weights_interval_updates=4,
        ),
    )
    config_path = output / "config.json"
    config.save(config_path)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(4, threads))
        offline = run_offline(config, output / "offline", demo=True, device="cpu", progress=progress)
        if progress is not None:
            progress({"event": "fake_owner", "checkpoint": offline["checkpoint"]})
        return run_demo(config_path, Path(offline["checkpoint"]), output / "online")
    finally:
        torch.set_num_threads(threads)


def main() -> None:
    """Run with supplied artifacts or generate a portable small demo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.config is None) != (args.checkpoint is None):
        parser.error("Supply both --config and --checkpoint, or omit both for the portable demo")

    def publish(row):
        print(json.dumps(row, ensure_ascii=True, allow_nan=False), flush=True)

    if args.config is None:
        result = run_full_demo(args.output, progress=publish)
    else:
        result = run_demo(args.config, args.checkpoint, args.output)
    publish(result)


if __name__ == "__main__":
    main()
