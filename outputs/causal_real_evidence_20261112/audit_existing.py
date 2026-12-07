"""Audit original trained weights and original logs without converting evidence."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from lerobot.force_control.trace import validate_trace
from lerobot.force_student.causal import CausalRegressionInference
from lerobot.force_student.causal_replay import replay_causal_trace

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
EXP = ROOT.parent / "force-vla-cerebellum-offline-20261111"


def signature(path):
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    stat = path.stat()
    return dict(sha256=digest.hexdigest(), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main():
    report = {"checkpoints": [], "logs": [], "inputs_unchanged": True}
    checkpoint = EXP / "run_006_causal_history/regression_causal_seed42.pt"
    for path in sorted((EXP / "run_006_causal_history").glob("*.pt")):
        before = signature(path)
        entry = {"path": str(path), "before": before}
        try:
            model = CausalRegressionInference(path)
            entry.update(accepted=True, identity=model.identity)
        except Exception as exc:
            entry.update(accepted=False, error=f"{type(exc).__name__}: {exc}")
        entry["unchanged"] = before == signature(path)
        report["inputs_unchanged"] &= entry["unchanged"]
        report["checkpoints"].append(entry)
    logs = [("prototype_" + name, "fake_prototype", EXP / "run_008_offline_contract" / name / "control.jsonl")
            for name in ("fake_trace_01", "fake_trace_02")]
    logs += [(p.parent.parent.name, "fake_formal", p) for p in sorted((EXP / "run_009_trace_timing_20261112/formal").glob("*/stream/control.jsonl"))]
    logs += [("physical_teacher_latest", "physical_historical", ROOT / "outputs/force_teacher_tuning/7a00457313624c7eb1fb9fe0c4c11a0d/run/stream/control.jsonl"),
             ("physical_legacy_student", "physical_historical", ROOT.parent / "lerobot-force-vla-ip-baseline-20261110/outputs/force_teacher_tuning/ce14bccab9ff446098d3acf5508dce10/run/stream/control.jsonl")]
    prepared = json.loads((ROOT / "outputs/force_student/deployment_training_20261104_105010/prepared/manifest.json").read_text())
    logs += [("training_episode_" + e["episode_uid"], "physical_training_source", Path(e["root"]) / e["input_evidence"]["control"]["path"]) for e in prepared["episodes"]]
    for name, provenance, path in logs:
        paths = [path, path.with_name("manifest.json"), path.with_name("raw_force.jsonl")]
        before = {str(p): signature(p) for p in paths}
        entry = {"name": name, "provenance": provenance, "path": str(path), "inputs": before}
        counts = Counter()
        manifest = json.loads(paths[1].read_text()) if paths[1].is_file() else {}
        metadata = manifest.get("metadata", {})
        entry["manifest_schema"] = manifest.get("schema", manifest.get("schema_version"))
        entry["terminal_state"] = manifest.get("terminal_state")
        entry["complete"] = manifest.get("complete")
        entry["metadata_keys"] = list(metadata)
        entry["prototype_interface"] = metadata.get("causal_interface", manifest.get("causal_interface"))
        entry["missing_native_manifest"] = not paths[1].is_file()
        entry["missing_native_raw"] = not paths[2].is_file()
        entry["missing_production_contract"] = "student_checkpoint" not in metadata
        entry["missing_production_context"] = "student_observation_context" not in metadata
        if path.is_file():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    counts["ticks"] += 1
                    obs = row.get("student_observation")
                    counts["student_observations"] += obs is not None
                    counts["student_predictions"] += row.get("student_prediction") is not None
                    if isinstance(obs, dict):
                        counts["observation_with_predecision"] += "predecision" in obs
                        pre = obs.get("predecision", {})
                        counts["observation_with_both_modes"] += "student_mode_before" in pre and "student_mode" in pre
        entry["counts"] = dict(counts)
        try:
            result = replay_causal_trace(path, checkpoint, OUT / "existing_replay" / name, export_windows=True)
            entry.update(replay_accepted=True, replay=result)
        except Exception as exc:
            entry.update(replay_accepted=False, replay_error=f"{type(exc).__name__}: {exc}")
        if paths[1].is_file() and paths[2].is_file():
            try:
                validation = validate_trace(path.parent)
                save(name + "_native_validation.json", validation)
                entry["native_validation"] = {"valid": validation["valid"], "error_count": len(validation["errors"]), "first_errors": validation["errors"][:8]}
            except Exception as exc:
                entry["native_validation"] = {"error": f"{type(exc).__name__}: {exc}"}
        entry["unchanged"] = before == {str(p): signature(p) for p in paths}
        report["inputs_unchanged"] &= entry["unchanged"]
        report["logs"].append(entry)
        save("existing_audit.json", report)
        print(json.dumps({k: entry.get(k) for k in ("name", "provenance", "counts", "replay_error", "native_validation", "unchanged")}), flush=True)
    save("existing_audit.json", report)


if __name__ == "__main__":
    main()
