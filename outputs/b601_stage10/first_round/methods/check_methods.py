"""Recheck the first-round method identities on a disconnected workstation."""

import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
STAGE = Path("outputs/b601_stage10")
LIVE = Path("outputs/force_rl/rl_frontier_20261110/live02")
RL = LIVE / "9dbff02c6430487b8b2f086d1bd7d582/run/rl"
BASE = Path("outputs/force_rl/ip_rate_shadow_20261106/bc")
ADAPTED = Path("outputs/force_rl/training_adjust_20261107/stationary/hardware_training/best.pt")
GRU_RUN = Path("outputs/student_closed_loop_20261117/paired_finetune")


def read(path):
    """Read an existing receipt or frozen configuration."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(name, data):
    """Store the disconnected inspection result beside this script."""
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(path):
    """Hash exact source bytes, including model and calibration files."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint(path):
    """Inspect tensors and training metadata without creating a learner."""
    return torch.load(path, map_location="cpu", weights_only=True)


def main():
    """Verify ancestry and exercise each method's regular preflight."""
    os.chdir(ROOT)
    parent = digest(RL / "bc.pt")
    history = read(LIVE / "terminal.json")["saved"]["progress"]
    assert read(LIVE / "plan.json")["bc_sha256"] == parent == history["bc_sha256"]
    student_pin = read(Path("b601_student_default.json"))
    student = Path(student_pin["checkpoint"])
    assert digest(student) == student_pin["sha256"] == digest(GRU_RUN / "force.pt")
    adaptation = read(GRU_RUN / "protocol.json")
    gru = checkpoint(student)
    ancestor, intermediate, bc, sac = [
        checkpoint(p) for p in (BASE / "best.pt", ADAPTED, RL / "bc.pt", RL / "deployment.pt")
    ]
    assert digest(BASE / "best.pt") == bc["adaptation"]["parent_sha256"]
    assert digest(ADAPTED) == history["actor_tick_input_migration"]["original_bc_sha256"]
    assert (
        ancestor["normalization"]
        == intermediate["normalization"]
        == bc["normalization"]
        == sac["normalization"]
    )
    for adapted in (intermediate, bc):
        assert adapted["actor"].keys() == ancestor["actor"].keys()
        assert all(torch.equal(value, adapted["actor"][key]) for key, value in ancestor["actor"].items())
    actor_sha = read(Path("outputs/b601_stage9r/legacy_artifact_receipt.json"))["deployment_sha256"]
    assert digest(RL / "deployment.pt") == actor_sha
    episodes = read(BASE / "data_report.json")["episodes"]
    config = str(RL / "config.json")
    trial = str(STAGE / "software/b601_profile_readback_only.json")
    settings = "b601_capture_parameters.json"
    cases = {
        "ip": [],
        "adaptive-ip": ["--adaptive", str(STAGE / "adaptive_ip.template.json")],
        "student": [],
        "bc": ["--bc", str(RL / "bc.pt")],
        "sac": ["--checkpoint", str(RL / "deployment.pt"), "--legacy-sha256", actor_sha],
    }
    commands = []
    for method, extra in cases.items():
        dest = OUT.relative_to(ROOT) / ("unused_" + method)
        args = [
            "examples/force_student/stage10_cerebellum.py",
            "--check",
            "--method",
            method,
            "--settings",
            settings,
            "--trial",
            trial,
            "--config",
            config,
            "--output",
            str(dest),
            *extra,
        ]
        result = subprocess.run(
            [sys.executable, *args],
            capture_output=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        entry = {
            "method": method,
            "command": subprocess.list2cmdline(["uv", "run", "--no-sync", "python", *args]),
            "exit": result.returncode,
            "output_created": dest.exists(),
        }
        assert not dest.exists()
        if method == "adaptive-ip":
            assert result.returncode == 2 and "calibration values" in result.stderr, result.stderr
            entry["admission_error"] = result.stderr.splitlines()[-1]
            prior = STAGE / "verification/adaptive_ip"
            assert read(prior / "trial.json")["backend"] == "fake"
            assert read(prior / "run_receipt.json")["outcome"] == "frozen_sequence_completed"
            entry["software_only_receipt"] = (prior / "run_receipt.json").as_posix()
            entry["software_fixture"] = read(prior / "rl/adaptive_ip.json")
            trace = prior / "trace/control.jsonl"
            assert digest(trace) == read(prior / "trace/manifest.json")["files"][trace.name]["sha256"]
            with trace.open(encoding="utf-8") as stream:
                samples = [r["adaptive_ip"] for line in stream if (r := json.loads(line)).get("adaptive_ip")]
            entry["software_feedback_ticks"] = len(samples)
            entry["software_estimate_used_ticks"] = sum(s["usable"] is True for s in samples)
            entry["software_multiplier_minmax"] = [
                min(s["multiplier"] for s in samples),
                max(s["multiplier"] for s in samples),
            ]
        else:
            assert result.returncode == 0, result.stderr
            receipt = json.loads(result.stdout)
            assert receipt["backend"] == "b601" and receipt["learner_enabled"] is False
            old = (
                STAGE
                / "verification"
                / ("b601_preflight_" + ("historical" if method == "sac" else method) + ".json")
            )
            previous = read(old)
            entry["difference_vs_stage10"] = sorted(
                k for k in receipt.keys() | previous.keys() if receipt.get(k) != previous.get(k)
            )
            entry["stage10_reward_version"] = previous["reward_version"]
            entry["stage10_receipt"] = old.as_posix()
            entry["reward_version"] = receipt["reward_version"]
            save(method + ".json", receipt)
        commands.append(entry)

    files = [
        student,
        GRU_RUN / "protocol.json",
        BASE / "best.pt",
        BASE / "data_report.json",
        BASE / "bc_report.json",
        ADAPTED,
        RL / "bc.pt",
        RL / "deployment.pt",
        RL / "config.json",
        LIVE / "terminal.json",
        LIVE / "plan.json",
        Path(settings),
        Path(read(Path(settings))["calibration_file"]),
        Path(trial),
        STAGE / "adaptive_ip.template.json",
    ]
    save(
        "identities.json",
        {
            "checks": commands,
            "input_sha256": {p.as_posix(): digest(p) for p in files},
            "normalization": {"gru": gru["normalization"], "bc_and_legacy_sac": bc["normalization"]},
            "gru": {
                "contract": gru["contract"],
                "features": gru["features"],
                "steps": gru["history"],
                "action_unit": gru["action_unit"],
                "sign": gru["positive_direction"],
                "training": adaptation,
            },
            "bc": {
                "observation": bc["observation_contract"],
                "action": bc["action_scale"],
                "model": bc["model_config"],
                "parent": parent,
                "supervision_ancestor_sha": digest(BASE / "best.pt"),
                "normalization_identical_through_all_migrations": True,
                "actor_tensor_equal_through_bc_migrations": True,
                "training_episodes": [
                    {k: e[k] for k in ("split", "root", "episode_uid", "targets_N", "supervised_rows")}
                    for e in episodes
                ],
                "independent_validation": bc["independent_validation"],
            },
            "legacy_sac": {
                "sha256": actor_sha,
                "verified_bc_in_plan_and_final_progress": parent,
                "normalization_identical_to_bc": True,
                "observation": sac["observation_contract"],
            },
        },
    )
    save(
        "environment.json",
        {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "uv": subprocess.check_output(["uv", "--version"], text=True).strip(),
            "uv_lock_sha256": digest(Path("uv.lock")),
            "distributions": dict(
                sorted((d.metadata["Name"], d.version) for d in distributions() if d.metadata["Name"])
            ),
        },
    )
    print([(e["method"], e["exit"]) for e in commands])


if __name__ == "__main__":
    main()
