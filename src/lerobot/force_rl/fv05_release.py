"""Read-only policy and lineage checks for between-grasp FV05 publication."""

from __future__ import annotations

import json
from pathlib import Path

from lerobot.force_student.fv04_ds42 import DS_ID
from lerobot.force_student.pilot_data import sha256_file

from .fv05_plan import RELEASES, training_batches


def read_json(path):
    """Read a local immutable receipt."""
    return json.loads(Path(path).read_bytes())


def bound(path, sha):
    """Bind a regular file to the bytes previously committed by the producer."""
    if not path.is_file() or sha256_file(path) != sha:
        raise ValueError(f"Changed or missing FV05 evidence {path}")
    return path


def publication(site, requested, evidence):
    """Follow actual parents without mistaking a skipped publication for a new checkpoint."""
    route = requested[0]
    if route not in ("A", "R") or requested[1:] not in tuple(map(str, RELEASES)):
        raise ValueError("Unknown release")
    last = DS_ID["sha256"]
    previous = None
    version = "S0"
    path = site / "inputs/S0.pt"
    batches = training_batches(route)
    for n in RELEASES:
        label = f"{route}{n}"
        folder = site / "releases" / label
        doc = read_json(folder / "release.json")
        if (
            doc["requested"] != label
            or doc["parent"] != last
            or doc["evidence"] != evidence
            or doc["previous_release"] != previous
            or doc["offered"] != [s.number for s in batches[n]]
            or doc["route"] != route
            or doc["s0"] != DS_ID["sha256"]
        ):
            raise ValueError("Mixed lineage, opportunity count, evidence kind or route")
        if doc["published"]:
            version = label
            if doc["actor_steps"] <= 0 or doc["sha256"] == last or doc["reload_max_deg"] != 0:
                raise ValueError("Missing policy update or deployment mismatch")
            path = bound(folder / "policy.pt", doc["sha256"])
            last = doc["sha256"]
        if doc["sha256"] != last or doc["actual"] != version:
            raise ValueError("Unpublished version or changed parent")
        previous = sha256_file(folder / "release.json")
        if label == requested:
            bound(folder / "resume.pt", doc["resume_sha256"])
            bound(folder / "update.json", doc["update_sha256"])
            return path, doc
    raise ValueError("Unknown release")


def resolve(site, requested, evidence):
    """Return the actual weight and version, including a registered missed publication."""
    if requested == "S0":
        return bound(site / "inputs/S0.pt", DS_ID["sha256"]), "S0"
    if requested == "T":
        return None, "T"
    path, doc = publication(site, requested, evidence)
    return path, doc["actual"]


def release_at(number):
    """Publish only after both routes have had their entire designated block."""
    batches = [training_batches(r) for r in "AR"]
    for n in RELEASES:
        if number == max(b[n][-1].number for b in batches):
            return n
    return None
