"""Compare the two saved B policies on their matched B601 tests."""

import json
from pathlib import Path

from outputs.force_rl.hardware_live_damping_20261109_194916 import measure as audit

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / "hardware_live_damping_20261109_194916/hardware_training_metrics.json"


if __name__ == "__main__":
    previous = json.loads(BASE.read_bytes())
    partial = None
    if (OUT / "recovery").is_dir():
        [interrupted_run] = (OUT / "train").glob("*/run")
        partial = json.loads((interrupted_run / "result.json").read_bytes())
        interrupted_checkpoint = partial["rl_final"]["rl"]["saved"]
        audit.SOURCE = Path(interrupted_checkpoint["path"])
        audit.OUT = audit.metrics.OUT = OUT / "recovery"
    else:
        audit.SOURCE = Path(previous["training"]["checkpoint"])
        audit.OUT = audit.metrics.OUT = OUT
    report = {
        "training": audit.training(),
        "frozen_after": audit.metrics.measure("trained_B"),
        "frozen_before": previous["frozen_after"]["stages"]["trained_B"],
        "I-P_reference": previous["I-P_reference"],
    }
    if partial:
        report["interruption"] = {
            "shutdown": partial["shutdown_evidence"],
            "saved": interrupted_checkpoint,
            "errors": partial["errors"],
        }
        report["total_training"] = {
            "critic_steps": report["training"]["updates_after"] - previous["training"]["updates_after"],
            "actor_steps": report["training"]["actor_updates_after"] - previous["training"]["actor_updates_after"],
            "new_replay": report["training"]["replay_after"] - previous["training"]["replay_after"],
        }
    destination = OUT / "hardware_training_metrics.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(destination)
