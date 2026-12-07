"""Prepare current-parameter gripper contact test; query-only unless separately executed."""
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "examples/force_teacher"))
sys.path.insert(0, str(ROOT / "outputs/causal_real_evidence_20261112"))

import draccus
import readonly_hardware
from b601_supervised_bench import run
from lerobot.force_control.tuning import build_config, read_settings
from lerobot.robots.rebot_b601_follower.calibration import B601GripperCalibration


def main():
    values, enabled, calibration_path = read_settings(ROOT / "b601_capture_parameters.json")
    calibration = B601GripperCalibration.load(calibration_path)
    config = build_config(values, enabled, calibration, OUT / "run/stream", initial_mode="approach")
    config = replace(config, duration_s=10.0)
    config.validate()
    draft = {
        "config": draccus.encode(config), "calibration": asdict(calibration),
        "operator_values": values, "operator_toggles": enabled,
        "executable": False, "consumed": False,
        "scope": "Single gripper I-P approach/contact then force tracking, 10 seconds; no Student, no appended release",
        "authorization": "Hardware validation requested; current on-site readiness not yet established",
    }
    reviewed = OUT / "reviewed.json"
    reviewed.write_text(json.dumps(draft, indent=2), encoding="utf-8")
    review = run(OUT / "run", reviewed_config=reviewed)
    (OUT / "disconnected_review.json").write_text(json.dumps(review, indent=2), encoding="utf-8")
    readonly_hardware.OUT = OUT
    readonly_hardware.main()


if __name__ == "__main__":
    main()
