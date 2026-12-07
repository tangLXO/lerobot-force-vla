"""Create a bounded desktop test copy without modifying daily parameters."""
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
source = ROOT / "b601_capture_parameters.json"
document = json.loads(source.read_text())
document["values"]["max_run_time_s"] = "6"
document["values"]["position_target_deg"] = "-254.0104148971108"
document["enabled"]["duration"] = True
(OUT / "desktop_settings.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
(OUT / "source_settings_sha256.txt").write_text(hashlib.sha256(source.read_bytes()).hexdigest(), encoding="utf-8")
print("Created desktop_settings.json: existing settings plus 6-second duration and reviewed opening position.")
