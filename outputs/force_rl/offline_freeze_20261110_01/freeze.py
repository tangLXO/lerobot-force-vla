"""Read-only provenance capture; never imports robot/controller startup code."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BASE = ROOT / "outputs/force_rl"
BAL = BASE / "hardware_B_balanced_20261109_210638"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    manifest_path = OUT / "freeze_manifest.json"
    if manifest_path.exists():
        raise SystemExit("Existing freeze is preserved; use a new output directory.")
    freeze = OUT / "frozen"
    freeze.mkdir(parents=True, exist_ok=True)
    entries = []

    def capture(source, relative):
        source = source.resolve()
        before = source.stat()
        destination = freeze / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        sha = digest(source)
        shutil.copy2(source, destination)
        assert digest(destination) == sha
        after = source.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        item = dict(source=str(source), frozen=str(destination.relative_to(OUT)),
                    sha256=sha, bytes=before.st_size, source_mtime_ns=before.st_mtime_ns)
        entries.append(item)
        return item

    summaries = {}
    for name, folder in (("balanced", BAL),
                         ("original_B", BASE / "hardware_live_damping_20261109_194916"),
                         ("drop_focus", BASE / "hardware_B_drop_focus_20261109_204426")):
        report = read(folder / "hardware_training_metrics.json")
        summaries[name] = report
        capture(folder / "hardware_training_metrics.json", f"{name}/historical_metrics.json")
        stage = folder / ("recovery/trained_B" if name == "drop_focus" else "trained_B")
        [run] = stage.glob("*/run")
        for leaf in ("result.json", "stream/manifest.json", "stream/control.jsonl", "stream/raw_force.jsonl"):
            item = capture(run / leaf, f"{name}/{leaf}")
            if leaf.startswith("stream/") and not leaf.endswith("manifest.json"):
                expected = read(run / "stream/manifest.json")["files"][Path(leaf).name]
                assert (item["sha256"], item["bytes"]) == (expected["sha256"], expected["size_bytes"])
        for leaf in ("validation_plan.json", "operator_settings.json", "session_settings.json"):
            if (stage / leaf).exists():
                capture(stage / leaf, f"{name}/{leaf}")
        actor = Path(report["frozen_after"]["plan"]["candidate"])
        capture(actor, f"{name}/deployment.pt")
        assert digest(actor) == report["frozen_after"]["plan"]["sha256"]
    # Historical I-P reference shares the long-validation B session, not today's matched experiment.
    [ip_run] = (BASE / "hardware_long_validation_20261109_190715/B").glob("*/run")
    for leaf in ("result.json", "stream/manifest.json", "stream/control.jsonl", "stream/raw_force.jsonl"):
        item = capture(ip_run / leaf, f"historical_IP/{leaf}")
        if leaf.startswith("stream/") and not leaf.endswith("manifest.json"):
            expected = read(ip_run / "stream/manifest.json")["files"][Path(leaf).name]
            assert item["sha256"] == expected["sha256"]
    train = Path(summaries["balanced"]["training"]["checkpoint"]).parent
    for leaf in ("last.pt", "bc.pt", "config.json"):
        capture(train / leaf, f"balanced/training/{leaf}")
    for leaf in ("migration.json", "config.json"):
        capture(BAL / "prepared" / leaf, f"balanced/migration/{leaf}")
    for leaf in ("diagnosis.json", "burst.json", "diagnose.py", "burst.py", "prepare.py", "run.py", "measure.py"):
        capture(BAL / leaf, f"balanced/prior_diagnosis/{leaf}")
    actual = read(freeze / "balanced/stream/manifest.json")["metadata"]["config"]
    ip_actual = read(freeze / "historical_IP/stream/manifest.json")["metadata"]["config"]
    calibration = Path(actual["b601"]["control"]["calibration_file"])
    capture(calibration, "calibration/current_calibration.json")
    ip_candidate = {"status": "frozen historical I-P candidate; tuning/qualification pending",
                    "teacher": ip_actual["teacher"], "safety": actual["safety"],
                    "runtime": actual["runtime"], "b601_control": actual["b601"]["control"],
                    "sensors": actual["sensors"],
                    "teacher_matches_balanced_session": ip_actual["teacher"] == actual["teacher"],
                    "note": "Freeze effective runtime values, not inactive UI fields. No motion authorization or launch."}
    (freeze / "ip_candidate.json").write_text(json.dumps(ip_candidate, indent=2), encoding="utf-8")
    git = lambda *args: subprocess.check_output(["git", *args], cwd=ROOT)
    status = git("status", "--porcelain=v1").decode("utf-8")
    (freeze / "working_tree_status.txt").write_text(status, encoding="utf-8")
    (freeze / "working_tree.patch").write_bytes(git("diff", "--binary", "HEAD"))
    names = sorted(set(p.decode("utf-8") for p in git("ls-files", "-c", "-o", "--exclude-standard", "-z").split(b"\0") if p))
    source_index = []
    with zipfile.ZipFile(freeze / "source_snapshot.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in names:
            p = ROOT / name
            if not p.is_file() or name.startswith("outputs/"):
                continue
            stat = p.stat()
            data = p.read_bytes()
            z.writestr(name, data)
            source_index.append(dict(path=name, sha256=hashlib.sha256(data).hexdigest(),
                                     bytes=len(data), source_mtime_ns=stat.st_mtime_ns))
    (freeze / "source_index.json").write_text(json.dumps(source_index, indent=2), encoding="utf-8")
    (freeze / "effective_runtime_config.json").write_text(json.dumps(actual, indent=2), encoding="utf-8")
    result = dict(schema="force_vla_offline_freeze_v1", created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  branch=git("branch", "--show-current").decode().strip(), head=git("rev-parse", "HEAD").decode().strip(),
                  repository=str(ROOT), source_scope="All current tracked and untracked nonignored repository files, excluding outputs",
                  historical_source_limit="Today's source snapshot is not proof of exact code bytes at yesterday's evaluation.",
                  calibration_limit="Calibration copied today; historical runs record path but not calibration content hash.",
                  safety_state="offline_only_no_device_access", source_count=len(source_index), files=entries,
                  generated_frozen_files=[dict(path=str(p.relative_to(OUT)), sha256=digest(p), bytes=p.stat().st_size)
                                          for p in freeze.rglob("*") if p.is_file()],
                  balanced_model=summaries["balanced"]["frozen_after"]["plan"]["model"],
                  balanced_sha256=summaries["balanced"]["frozen_after"]["plan"]["sha256"])
    manifest_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"freeze": str(manifest_path), "source_files": len(source_index), "captured_files": len(entries),
                      "ip_teacher": ip_candidate["teacher"], "matches_balanced": ip_candidate["teacher_matches_balanced_session"]}))


if __name__ == "__main__":
    main()
