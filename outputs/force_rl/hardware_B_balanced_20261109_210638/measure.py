"""Compare the balanced, corrected continuation against the two earlier B runs."""

import json
from pathlib import Path

from outputs.force_rl.hardware_live_damping_20261109_194916 import measure as audit

OUT = Path(__file__).resolve().parent
PRIOR = OUT.parent / "hardware_live_damping_20261109_194916/hardware_training_metrics.json"
DROP = OUT.parent / "hardware_B_drop_focus_20261109_204426/hardware_training_metrics.json"


if __name__ == "__main__":
    previous = json.loads(PRIOR.read_bytes())
    drop_focus = json.loads(DROP.read_bytes())
    audit.OUT = audit.metrics.OUT = OUT
    audit.SOURCE = OUT / "prepared/last.pt"
    report = {
        "training": audit.training(),
        "frozen_after": audit.metrics.measure("trained_B"),
        "frozen_before": previous["frozen_after"]["stages"]["trained_B"],
        "drop_focus": drop_focus["frozen_after"]["stages"]["trained_B"],
        "I-P_reference": previous["I-P_reference"],
        "migration": json.loads((OUT / "prepared/migration.json").read_bytes()),
    }
    destination = OUT / "hardware_training_metrics.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(destination)
