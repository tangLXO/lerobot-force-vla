"""Exercise the candidate through the real Shadow selection code on an in-memory gripper."""
import json
import math
import tempfile
from pathlib import Path

from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.runtime import RuntimeConfig
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.demo import _DemoLive
from lerobot.scripts.lerobot_force_teacher import ForceTeacherRunConfig, RLDeploymentConfig, run

ROOT = Path(__file__).resolve().parent


class ShadowOnly(_DemoLive):
    commands = ("shadow_bc", "finish")

    def __init__(self, target, warmup_updates):
        super().__init__(target, warmup_updates)
        self.shadow_ticks = set()

    def take(self):
        row = self.latest or {}
        if row.get("rl", {}).get("requested_stage") == "shadow" and row.get("rl_prediction"):
            self.shadow_ticks.add(row["tick_id"])
            if len(self.shadow_ticks) < 30:
                return None
        return super().take()


def main():
    cfg = RLConfig.load(ROOT / "bc/config.json")
    folder = Path(tempfile.mkdtemp(prefix="force_rl_rate_shadow_"))
    target = 5.0
    live = ShadowOnly(target, cfg.sac.warmup_updates)
    profile = ForceTeacherRunConfig(
        backend="fake", dry_run=True, allow_motion=True, explicit_arm=True, initial_mode="approach",
        close_sign=1, trace_root=folder / "trace", duration_s=25, fake_sample_rate_hz=400,
        teacher=TeacherConfig.fake(force_target_N=target, target_max_N=10.0,
                                   gripper_follow_speed_deg_s=5.0, contact_force_threshold_N=0.3),
        safety=SafetyConfig.fake(q_min_deg=-30, q_max_deg=30,
                                 max_close_speed_deg_s=cfg.action.closing_deg_s,
                                 max_open_speed_deg_s=cfg.action.opening_deg_s,
                                 hard_force_limit_left_N=20, hard_force_limit_right_N=20,
                                 force_max_age_ms=100, joint_feedback_max_age_ms=100,
                                 decision_max_age_ms=60, max_dt_s=0.15),
        runtime=RuntimeConfig(object_id="simulated_bottle", feedback_budget_ms=50, tick_deadline_ms=100),
        startup_timeout_s=5, shutdown_timeout_s=5,
        rl=RLDeploymentConfig(settings=ROOT / "bc/config.json", bc_checkpoint=ROOT / "bc/best.pt"),
    )
    trace = run(profile, live=live)
    paths = list(folder.rglob("control.jsonl"))
    assert len(paths) == 1
    rows = [json.loads(line) for line in paths[0].read_bytes().splitlines()]
    shadow = [r for r in rows if r.get("rl_prediction") and r.get("send_status") == "submitted"]
    assert live.sent == ["shadow_bc", "finish"] and live.error is None and live.saved is not None
    assert len(shadow) >= 30
    assert all(r.get("gripper_action_source") != "force_rl" for r in rows)
    assert all(r.get("gripper_action_source") == "teacher" for r in shadow)
    assert all(math.isfinite(r["rl_prediction"]["speed_deg_s"]) for r in shadow)
    assert any(r["rl"].get("shadow_bc_verified") for r in shadow)
    assert trace["valid"] and not trace["errors"]
    report = {"backend": "fake", "controls": len(rows), "shadow_predictions_on_submitted_teacher_ticks": len(shadow),
              "network_submissions": 0, "commands": live.sent, "saved": True, "trace_valid": True,
              "trace_root": str(folder / "trace")}
    (ROOT / "fake_shadow.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
