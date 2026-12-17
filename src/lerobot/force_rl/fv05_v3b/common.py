"""Local artifacts and source identity for the single v3b learner."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from lerobot.force_student.fv04_ds42 import DS_ID

STUDY = "fv05.v3b.joint.1"
S0 = DS_ID["sha256"]
RETENTION = "defedc90b8a830a00453d0b78b8364dca6df6c8207cbd8c9c9ed31ac78d82c33"
FIRST = "20261217_003017_b63d22bf"
SECOND = "20261217_092931_23f2472f"
LATER = "20261217_111924_03a56268"
MS = 1_000_000
HORIZONS = (50, 100, 200)
LEVELS = (0.0, 0.25, 0.5, 0.75)
ROLES = ("train", "dev", "test")


def read(path: Path) -> dict:
    """Read a local UTF-8 JSON receipt without affecting its metadata."""
    return json.loads(path.read_bytes())


def sha(path: Path) -> str:
    """Hash a closed source file in binary mode."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(obj) -> str:
    """Identify a configuration independently of dictionary ordering."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def bound(path: Path, expected: str) -> Path:
    """Require the recorded digest before using a training source."""
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def save(path: Path, doc) -> None:
    """Replace one experiment JSON atomically after serialization succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def table(path: Path, rows, fields=None) -> None:
    """Write a UTF-8 CSV that can also be opened directly in Excel."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def archive(path: Path, **arrays) -> None:
    """Write an atomic numerical cache in the run directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    tmp.replace(path)


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    """Load numeric arrays with object deserialization disabled."""
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def paths(config: dict) -> tuple[Path, Path, Path]:
    """Resolve both immutable source trees and the separate research output."""
    base, legacy, output = (Path(config[k]).expanduser().resolve() for k in ("root", "legacy", "output"))
    run = (output / config["run"]).resolve()
    if run.parent != output or any(run.is_relative_to(p) for p in (base, legacy)):
        raise ValueError("Use a distinct experiment directory outside the physical archives")
    return base, legacy, run


def original(config: dict) -> tuple[Path, Path]:
    """Verify the immutable S0 model and its original retention inputs."""
    inputs = paths(config)[0] / SECOND / "inputs"
    return bound(inputs / "S0.pt", S0), bound(inputs / "retention.npz", RETENTION)
