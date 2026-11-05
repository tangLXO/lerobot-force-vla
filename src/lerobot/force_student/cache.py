"""Read prepared episodes and reserve independent artifact directories."""

import json
import uuid
from pathlib import Path

import numpy as np

from .data import FEATURES


def check_split(entries):
    """Refuse identical episode or acquisition run identities across the two splits."""
    seen = set()
    runs = {"train": set(), "val": set()}
    for entry in entries:
        uid = entry["episode_uid"]
        if uid in seen:
            raise ValueError(f"Duplicate episode UID: {uid}")
        seen.add(uid)
        runs[entry["split"]].update(entry["run_uids"])
    overlap = runs["train"] & runs["val"]
    if overlap:
        raise ValueError(f"Training and validation share run_uid: {', '.join(sorted(overlap))}")


def read_prepared(path):
    """Return the split manifest and episode arrays, without allowing pickled input."""
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != 1 or manifest["features"] != list(FEATURES):
        raise ValueError("Unsupported prepared data feature layout")
    check_split(manifest["episodes"])
    episodes = []
    for entry in manifest["episodes"]:
        uid = entry["episode_uid"]
        if str(uuid.UUID(uid)) != uid:
            raise ValueError(f"Invalid episode UID: {uid}")
        with np.load(path / f"{uid}.npz", allow_pickle=False) as array:
            episodes.append((entry, dict(array)))
    return manifest, episodes


def reserve_output(output, prepared, manifest):
    """Create a fresh directory outside all input data."""
    output = output.resolve()
    roots = [
        prepared.resolve(),
        *(Path(entry["root"]).resolve() for entry in (*manifest["episodes"], *manifest["excluded_episodes"])),
    ]
    if any(output.is_relative_to(root) for root in roots):
        raise ValueError("Output must be outside the prepared cache and all source datasets")
    output.mkdir(parents=True)


def write_json(path, payload):
    """Serialize a report using interoperable JSON."""
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
