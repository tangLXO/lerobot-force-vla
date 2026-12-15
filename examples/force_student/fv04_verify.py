"""Check FV04 publication and, when available, hash the matching local outputs. Does not load models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from fv04_d_bundle import LOCAL_VIEWER, TASK, check, load, sha

FITS = (
    ("tables", "", "root", 297, 9176965),
    ("teacher/fits", "teacher-through-D20", "root", 50, 142460),
    ("teacher/diff", "teacher-through-D20", "root", 30, 72760),
    ("teacher/crossed", "cross-D", "model_folder", 210, 277550),
)
PREVIOUS = (
    ("tables/evidence.json", "tables_sha256_lf"),
    ("pair/verification.json", "files"),
    ("queries/actions.json", "sha256"),
)


def inside(root, name):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Expected a local evidence path")
    return path


def file_id(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def table(name):
    with (TASK / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_tables():
    check(TASK)
    summary = {}
    for manifest, field in PREVIOUS:
        path = TASK / manifest
        entries = load(path)[field]
        for name, sig in entries.items():
            f = inside(path.parent, name)
            if file_id(f) != sig and (
                f.suffix not in (".csv", ".json", ".md", ".txt")
                or sha(f.read_bytes().replace(b"\r\n", b"\n")) != sig
            ):
                raise ValueError("Publication hash mismatch " + name)
        summary[manifest] = len(entries)
    rows = table("pair/fixed_position_attempts.csv")
    if (
        {r["station"] for r in rows} != {f"V{i:02}" for i in range(1, 49)}
        or len({r["receipt"] for r in rows}) != 48
        or len(rows) != 48
        or sum(r["passed"] == "True" for r in rows) != 38
        or sum(r["opening_verified"] == "True" for r in rows) != 46
        or sum(r["passed"] == "True" and r["opening_verified"] == "True" for r in rows) != 37
        or sum(int(r["accepted"]) for r in rows) != 7141
    ):
        raise ValueError("V denominators")
    for group, _, _, count, steps in FITS:
        visits = table(group + "/runs.csv")
        if len(visits) != count or sum(int(r["last_updates"]) for r in visits) != steps:
            raise ValueError("Training ledger changed")
    return summary


def verify_models(root):
    runs = 0
    for group, prefix, key, _, _ in FITS:
        for row in table(group + "/runs.csv"):
            folder = inside(root, Path(prefix) / row[key])
            reload = load(folder / "reload.json")["checkpoints"]
            if file_id(folder / "curve.json") != row["curve_sha256"]:
                raise ValueError("Changed trajectory")
            for kind in ("best", "last", "budget"):
                stored = file_id(folder / (kind + ".pt"))
                if (
                    stored != row[kind + "_sha256"]
                    or stored != reload[kind]["sha256"]
                    or reload[kind]["max_abs_deg"] != 0
                    or int(reload[kind]["rows"]) != int(row["dev_rows"])
                ):
                    raise ValueError("Changed local weights " + row[key])
            runs += 1
    seen = set()
    for r in table("teacher/steps/snapshots.csv"):
        if r["source"] == "parent":
            continue
        path = inside(
            root,
            Path("same-steps/models") / r["block"] / (r["method"] + "_s" + r["seed"]) / (r["source"] + ".pt"),
        )
        if file_id(path) != r["sha256"]:
            raise ValueError("Changed continuation")
        seen.add(path)
    if len(seen) != 240:
        raise ValueError("Continuation ledger")
    return {"trained": runs, "parent_snapshots": runs * 3, "extra_snapshots": len(seen)}


def verify_local(root):
    metrics = load(TASK / "tables/evidence.json")["large_results"]
    for key, value in metrics.items():
        path = inside(root, Path("reconcile-v2/large") / key)
        if path.stat().st_size != value["bytes"] or file_id(path) != value["sha256"]:
            raise ValueError("Changed large table " + key)
    status = load(TASK / "teacher/dossier/status.json")
    stop = inside(root, "teacher25c/dev-B")
    if (
        file_id(stop / "operator-correction.json") != status["correction_sha256"]
        or not (stop / "STOP").exists()
        or (stop / "D21/physical-01").exists()
        or (stop / "D22").exists()
    ):
        raise ValueError("Check historical stop separately")
    for rel, row in zip(
        ("teacher25b/dev-B/D20/post-stop.json", "teacher25c/dev-B/D21/open-passive.json"),
        table("teacher/dossier/post_stop.csv"),
        strict=True,
    ):
        if file_id(inside(root, rel)) != row["sha256"]:
            raise ValueError("Changed independent readback")
    # Use the same physical placement boundaries as the 69-trace local reader.
    from fv04_physical_view import STREAMS, v_folder

    for row in table("pair/fixed_position_attempts.csv"):
        base = Path("bottles") / v_folder(int(row["ordinal"])) / row["station"] / "physical-01"
        file = inside(root, base / "execution.json")
        if file_id(file) != row["receipt"]:
            raise ValueError("Different V receipt")
        streams = load(file)["stream_sha256"]
        for stream in STREAMS:
            if (
                streams[stream] != row[stream]
                or file_id(inside(root, base / "trace" / stream)) != row[stream]
            ):
                raise ValueError("Different V trace")
    for row in table("teacher/data/attempts.csv"):
        prefix = Path(row["directory"]) / row["station"] / "physical-01"
        file = inside(root, prefix / "execution.json")
        if file_id(file) != row["source"]:
            raise ValueError("Different D receipt")
        for key, signature in load(file)["stream_sha256"].items():
            if file_id(inside(root, prefix / "trace" / key)) != signature:
                raise ValueError("Changed D trace")
    recorded = load(TASK / "teacher/index.json")["viewer_local_only"]
    if file_id(inside(root, LOCAL_VIEWER)) != recorded["sha256"]:
        raise ValueError("Viewer does not match the original traces")
    return {
        "large_tables": len(metrics),
        "V_receipts": 48,
        "D_receipts": 22,
        "D21_read_only": True,
        "viewer_sha256": recorded["sha256"],
        **verify_models(root),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--local", type=Path, help="Optional existing outputs/fv04 directory. No output is written."
    )
    args = p.parse_args()
    result = {"prior_tables": verify_tables(), "d_files": len(load(TASK / "teacher/index.json")["files"])}
    if args.local:
        result["local"] = verify_local(args.local)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
