"""Read-only Stage 10 admission check for the original BC against the narrower development profile."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FIELD = HERE.parent / "field/active_draft/owner_settings.json"
HISTORIC = ROOT / "outputs/force_rl/rl_frontier_20261110/live02/9dbff02c6430487b8b2f086d1bd7d582/run/rl"
TRIAL = ROOT / "outputs/b601_stage10/software/b601_profile_readback_only.json"


def sha(path):
    """Hash the exact file read in this offline check."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    """Verify that the original BC loads without changing its weights, units or the Safety profile."""
    values = json.loads(FIELD.read_text(encoding="utf-8-sig"))["values"]
    spec = json.loads(TRIAL.read_bytes())
    # This temporary fixture exercises disconnected admission using the existing two profiles.
    speed = min(float(values[k]) for k in ("max_close_speed_deg_s", "max_open_speed_deg_s"))
    spec.update(
        session_id="disconnected-frozen-admission",
        object_id="readback-only",
        condition_id="software-only",
        support="not_an_experiment",
        target_min_N=float(values["target_min_N"]),
        target_max_N=float(values["target_max_N"]),
        targets_N=[float(values["target_N"])],
        proposal_limit_deg_s=speed,
        training_budget_s=None,
        residual_limit_deg_s=None,
    )
    weights = HISTORIC / "bc.pt"
    with TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "admission_check_only.json"
        fixture.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        nostart = Path(tmp) / "must_not_exist"
        cmd = [
            sys.executable,
            "examples/force_student/stage10_cerebellum.py",
            "--check",
            "--method",
            "bc",
            "--settings",
            str(FIELD),
            "--trial",
            str(fixture),
            "--config",
            str(HISTORIC / "config.json"),
            "--bc",
            str(weights),
            "--output",
            str(nostart),
        ]
        completed = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(completed.stderr)
        output = json.loads(completed.stdout)
        assert (
            not nostart.exists()
            and output["bc_sha256"] == sha(weights)
            and output["learner_enabled"] is False
        )
        assert output["interaction_contract"]["proposal_limit_deg_s"] == speed
        assert (
            output["effective_config"]["rl"]["action"]
            == json.loads((HISTORIC / "config.json").read_bytes())["action"]
        )
        assert output["interaction_contract"]["safety"]["max_close_speed_deg_s"] == float(
            values["max_close_speed_deg_s"]
        )
        assert output["interaction_contract"]["safety"]["max_open_speed_deg_s"] == float(
            values["max_open_speed_deg_s"]
        )
        receipt = {
            "scope": "read-only admission; temporary trial uses historical test timings and existing site profile values",
            "command": cmd,
            "exit": completed.returncode,
            "output_created": nostart.exists(),
            "temporary_trial": spec,
            "sources_sha256": {
                p.relative_to(ROOT).as_posix(): sha(p)
                for p in (
                    FIELD,
                    TRIAL,
                    weights,
                    HISTORIC / "config.json",
                    ROOT / "src/lerobot/force_rl/config.py",
                    ROOT / "src/lerobot/force_rl/online.py",
                    ROOT / "src/lerobot/force_control/safety.py",
                )
            },
            "checkpoint_action": json.loads((HISTORIC / "config.json").read_bytes())["action"],
            "preflight": output,
        }
    (HERE / "bc_check.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: output[k] for k in ("bc_sha256", "learner_enabled", "deployment")}, indent=2))
    print(f"Proposal = {speed} deg/s, output_created={receipt['output_created']}")


if __name__ == "__main__":
    main()
