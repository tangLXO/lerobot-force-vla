"""Verify Teacher recordings and prepare offline force-student episode caches."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lerobot.datasets.sensor_transaction import validate_episode_uid
from lerobot.datasets.sensor_verification import check_no_live_writer, resolve_artifact
from lerobot.force_control.demonstration_validation import validate_demonstration

from .cache import check_split, write_json
from .data import FEATURES, RECOVERY_EVENTS, encode_episode


def _read_verified_rows(root, record):
    path = resolve_artifact(root, record["path"])
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != record["sha256"]:
        raise ValueError(f"Teacher evidence changed: {path}")
    return [json.loads(line) for line in content.splitlines()]


def _episode_inputs(root, uid):
    validate_episode_uid(uid)
    manifest_path = root / "meta/teacher_episodes" / f"{uid}.json"
    content = manifest_path.read_bytes()
    result = validate_demonstration(root, uid, verify_video=False)
    if not result["valid"]:
        raise ValueError("; ".join(result["errors"]))
    metadata = json.loads(content)
    rows = _read_verified_rows(root, metadata["files"]["control"])
    frames = {row["control_tick_id"]: row for row in _read_verified_rows(root, metadata["files"]["frames"])}
    check_no_live_writer(root)
    if manifest_path.read_bytes() != content:
        raise ValueError(f"Teacher metadata changed: {manifest_path}")
    return metadata, rows, frames


def _sources(train_roots, val_roots, manifest_path, manifest):
    for split, roots in (("train", train_roots), ("val", val_roots)):
        for root in roots:
            metadata = sorted((root / "meta/teacher_episodes").glob("*.json"))
            if not metadata:
                raise ValueError(f"No Teacher episodes found under {root}")
            yield from ((split, root, path.stem) for path in metadata)
    if manifest_path is not None:
        for row in manifest.get("episodes", []):
            if row["split"] not in ("train", "val"):
                raise ValueError(f"Invalid split: {row['split']}")
            yield row["split"], manifest_path.parent / row["root"], row["episode_uid"]


def _coverage(entries, validation):
    selected = [entry for entry in entries if entry["split"] == "val"]
    coverage = {"episode_count": len(selected), "expected": validation}
    if validation is not None:
        condition = validation["contact_condition_id"]
        targets = validation["targets_N"]
        repeats = validation.get("repeats", 3)
        if len(set(targets)) != 3 or not all(np.isfinite(targets)) or repeats != 3 or not condition:
            raise ValueError(
                "Validation plan requires one contact condition, three distinct targets and three repeats"
            )
        counts = Counter()
        unmatched = []
        for entry in selected:
            matching = [
                target
                for target in targets
                if entry["contact_condition_id"] == condition
                and len(entry["targets_N"]) == 1
                and np.isclose(entry["targets_N"][0], target, atol=1e-6, rtol=0)
            ]
            if len(matching) == 1:
                counts[matching[0]] += 1
            else:
                unmatched.append(entry["episode_uid"])
        coverage.update(
            counts={str(target): counts[target] for target in targets},
            unmatched_episodes=unmatched,
            complete=not unmatched and all(counts[target] == repeats for target in targets),
        )
    return coverage


def prepare(train_roots, val_roots, manifest_path, output):
    """Prepare a new cache directory with validated episodes and provenance."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path else {}
    sources = list(_sources(train_roots, val_roots, manifest_path, manifest))
    if not sources:
        raise ValueError("Provide at least one dataset root or a nonempty episode manifest")
    output = output.resolve()
    for _, root, _ in sources:
        if output.is_relative_to(root.resolve()):
            raise ValueError(f"Output must be outside source dataset {root}")
    if output.exists():
        raise FileExistsError(output)
    validation = manifest.get("validation")
    entries, excluded = [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".force_student_", dir=output.parent) as staging:
        staging = Path(staging)
        for split, root, uid in sources:
            root = root.resolve()
            try:
                metadata, rows, frames = _episode_inputs(root, uid)
            except (OSError, ValueError) as exc:
                excluded.append({"split": split, "root": str(root), "episode_uid": uid, "reason": str(exc)})
                continue
            runs = {row.get("run_uid") for row in rows}
            if not runs or any(not isinstance(run, str) or not run.strip() for run in runs):
                raise ValueError(f"{uid}: missing run_uid, cannot establish split independence")
            episode, reasons = encode_episode(rows, frames)
            config = metadata.get("config", {})
            mask = episode["supervised"]
            entries.append(
                {
                    "split": split,
                    "root": str(root),
                    "episode_uid": uid,
                    "run_uids": sorted(runs),
                    "object_id": config.get("object_id"),
                    "contact_condition_id": config.get("contact_condition_id"),
                    "task_result": metadata.get("task_result", "unknown"),
                    "targets_N": np.unique(
                        episode["features"][mask, FEATURES.index("force_target_N")]
                    ).tolist(),
                    "control_rows": len(rows),
                    "supervised_rows": int(mask.sum()),
                    "excluded_rows": int((~mask).sum()),
                    "exclusion_counts": reasons,
                    "recovery_samples": {
                        event: int((mask & (episode["segment"] == event)).sum()) for event in RECOVERY_EVENTS
                    },
                    "input_evidence": metadata["files"],
                }
            )
            check_split(entries)
            np.savez_compressed(staging / f"{uid}.npz", **episode)
        report = {
            "version": 1,
            "features": list(FEATURES),
            "episodes": entries,
            "excluded_episodes": excluded,
            "validation_coverage": _coverage(entries, validation),
        }
        write_json(staging / "manifest.json", report)
        staging.rename(output)
    return report


def main():
    """Parse data roots and prepare the offline cache."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", action="append", type=Path, default=[])
    parser.add_argument("--val-root", action="append", type=Path, default=[])
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = prepare(args.train_root, args.val_root, args.manifest, args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["episodes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
