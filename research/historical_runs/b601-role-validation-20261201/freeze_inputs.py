"""Create or verify the content manifest for the frozen 8/2 tactile comparison."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
DATA = RUNS.parent / "data" / "b601_demos"
REPO = Path.home() / "Desktop" / "lerobot-force-vla"
ROOTS = {"runs": RUNS, "data": DATA, "repo": REPO}
MANIFEST = HERE / "FROZEN.json"


def fingerprint(path):
    with path.open("rb") as stream:
        return {
            "size": path.stat().st_size,
            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
        }


def inventory():
    release = "pi0-b601-release-sampling-20261201"
    hist = "pi0-b601-history-learning-20261201"
    concat = "pi0-b601-history-concat-20261201"
    groups = {
        release: "new_heads.safetensors new_train.json new_training.csv protocol.json base_and_processors.json sampling.csv mode_*.npz train_compare.py evaluate.py",
        hist: "history_heads.safetensors training.json history_training.csv annotations.csv annotation_protocol.json history_*.npz train_history.py history_tools.py evaluate_history.py source/**/*.py",
        concat: "b_heads.safetensors training.json b_training.csv abc_scores.json trajectory_protocol.json trained_history_probe.json timed_mode_freshness.json sensitivity_protocol.json shadow_handoff.json frame_scores.csv RESULTS.md concat_*.npz joint_concat_*.npz concat_model.py train_concat.py eval_concat.py score_abc.py",
        "pi0-b601-history-20261201": "checkpoint.sha256 history_encoder.safetensors wiring.json latency.json",
        "b601-execution-replay-20261201": "joint_*.npz joint_gate_scores.json replay_execution.py",
    }
    paths = []
    for folder, patterns in groups.items():
        for pattern in patterns.split():
            found = sorted((RUNS / folder).glob(pattern))
            if not found:
                raise FileNotFoundError((folder, pattern))
            paths.extend(("runs", p) for p in found)
    with (RUNS / hist / "annotations.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        annotations = list(csv.DictReader(stream))
    for row in annotations:
        root = DATA / row["root"]
        for folder in ("data", "meta", "raw", "teacher", "videos"):
            sources = [p for p in (root / folder).rglob("*") if p.is_file()]
            if not sources:
                raise FileNotFoundError(root / folder)
            paths.extend(("data", p) for p in sources)
    paths.append(
        ("repo", REPO / "models/force_student/force_feedback_20261117/force.pt")
    )
    files = {}
    for tag, path in paths:
        key = tag + "/" + path.relative_to(ROOTS[tag]).as_posix()
        if key not in files:
            files[key] = fingerprint(path)
    return {
        "scope": "Frozen local inputs and results, includes server base and processor checksum receipts. Remote shards not separately reread.",
        "models": {
            "A": "current force",
            "B": "1.5 s history concatenated",
            "C": "1.5 s history token",
        },
        "updates_per_model": 512,
        "mode_threshold": 0.5,
        "runs_by_split": {
            s: [r["run_uid"] for r in annotations if r["split"] == s]
            for s in ("train", "held_out")
        },
        "files": files,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        old = json.loads(MANIFEST.read_text(encoding="utf8"))
        for name, expected in old["files"].items():
            scope, rel = name.split("/", 1)
            if fingerprint(ROOTS[scope] / rel) != expected:
                raise ValueError(f"Changed frozen input {name}")
        print(f"Verified {len(old['files'])} local files")
    else:
        if MANIFEST.exists():
            raise FileExistsError("Manifest exists. Use --verify.")
        data = inventory()
        MANIFEST.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        print(f"Froze {len(data['files'])} local files")


if __name__ == "__main__":
    main()
