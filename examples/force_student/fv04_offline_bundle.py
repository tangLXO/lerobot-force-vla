"""Local-only FV04 reproduction inputs. Never collects physical streams or connects to a device."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "outputs/fv04"
RECEIPTS = ROOT / "research/tasks/FV-04-TRAIN-EVAL/supplement/receipts"


def paths(receipts):
    # Checkpoints are paired with their original reload attestation, including all D ablations in this run.
    for row in pd.read_csv(receipts / "checkpoints.csv").itertuples():
        folder = INPUT / row.relative_path
        yield folder / "best.pt"
        yield folder / "reload.json"
    for name in ("aligned_clock/data/open_b", "teacher-through-D20/data/supported_teacher_25"):
        for part in ("x.npy", "y.npy", "labels.csv", "coverage.csv", "manifest.json"):
            yield INPUT / name / part
    for name in ("attempts.csv", "audit.json"):
        yield INPUT / "teacher-through-D20" / name
    guard = INPUT / "bottles/response-guard-v2"
    dev = INPUT / "bottles/response-dev"
    yield guard / "gains.json"
    yield guard / "index.json"
    yield dev / "complete.json"
    yield dev / "adaptive.json"
    records = json.loads((receipts / "original_index.json").read_bytes())["receipts"]
    for r in records:
        if not r["archive"]:
            continue
        for suffix in (".csv", ".npz"):
            yield (dev if r["arm"] == "T" else guard) / (r["archive"]["name"] + suffix)


def bundle(archive, verify=False):
    files = list(paths(RECEIPTS))
    names = [f.relative_to(ROOT).as_posix() for f in files]
    if len(set(names)) != 92 or len(files) != 92:
        raise ValueError("input inventory")
    if not verify:
        with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=4) as z:
            meta = {}
            for f, k in zip(files, names, strict=True):
                contents = f.read_bytes()
                meta[k] = hashlib.sha256(contents).hexdigest()
                z.writestr(k, contents)
            z.writestr("fv04-inputs.json", json.dumps(meta, indent=2) + "\n")
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted([*names, "fv04-inputs.json"]):
            raise ValueError("unexpected bundle members")
        meta = json.loads(z.read("fv04-inputs.json"))
        for k in names:
            if hashlib.sha256(z.read(k)).hexdigest() != meta[k]:
                raise ValueError(k)
        for r in pd.read_csv(RECEIPTS / "checkpoints.csv").itertuples():
            if meta["outputs/fv04/" + r.relative_path + "/best.pt"] != r.best_sha256:
                raise ValueError(r.relative_path)
    with archive.open("rb") as f:
        print(len(names), archive.stat().st_size, hashlib.file_digest(f, "sha256").hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--verify", action="store_true")
    bundle(**vars(cli.parse_args()))
