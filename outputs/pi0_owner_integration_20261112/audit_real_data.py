"""Read existing Teacher datasets; do not assign historical training episodes to a new test split."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from lerobot.datasets.factory import selected_episode_stats
from lerobot.force_control.demonstration_validation import validate_demonstration
from lerobot.force_student.causal import PREDECISION_FIELDS
from lerobot.force_student.data import observation

base = Path(__file__).resolve().parents[2]
reports = []
for name in ("teacher_bottle_grasp_3n_home_20261103", "teacher_bottle_grasp_5n_home_20261103"):
    root = base / "outputs" / name
    files = [p for p in root.rglob("*") if p.is_file()]
    stamps = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in files}
    source_hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.suffix in (".json", ".jsonl")}
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    validation = validate_demonstration(root, verify_video=False)
    episodes = []
    for path in sorted((root / "meta/teacher_episodes").glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        uid = manifest["episode_uid"]
        counts, missing, runs = Counter(), Counter(), set()
        for line in (root / "teacher" / uid / "control.jsonl").open(encoding="utf-8"):
            row = json.loads(line)
            counts["control_rows"] += 1
            counts["valid_force_feature_rows"] += observation(row) is not None
            counts["recorded_causal_observations"] += isinstance(row.get("student_observation"), dict)
            missing.update(key for key in PREDECISION_FIELDS if key not in row)
            if row.get("run_uid"):
                runs.add(row["run_uid"])
        episodes.append({"episode_uid":uid, "episode_index":manifest["episode_index"],
                         "frame_count":manifest["frame_count"], "task_result":manifest.get("task_result"),
                         "run_uids":sorted(runs), "counts":dict(counts), "missing_predecision_keys":dict(missing)})
    indices = [episode["episode_index"] for episode in episodes]
    stats = selected_episode_stats(root, indices)
    after = {str(p): (p.stat().st_size,p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    assert stamps == after
    for relative, digest in source_hashes.items():
        assert hashlib.sha256((root/relative).read_bytes()).hexdigest() == digest
    reports.append({"root":str(root), "features":{key:spec for key,spec in info["features"].items() if key.startswith("observation") or key=="action"},
                    "native_validation_without_video_decode":validation,
                    "episodes":episodes, "selected_stats_keys":sorted(stats),
                    "input_tree_size_mtime_unchanged":True, "input_json_sha_unchanged":True,
                    "source_sha256":source_hashes,
                    "scope":"Existing training data only; no independent split or model evaluation created."})
out=base / "outputs/pi0_owner_integration_20261112/real_data_audit.json"
out.write_text(json.dumps(reports,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps([{"root":r["root"],"native_valid":r["native_validation_without_video_decode"]["valid"],"episodes":r["episodes"]} for r in reports],ensure_ascii=False,indent=2))
