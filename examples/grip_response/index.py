"""Publish file hashes and terminal evidence, keeping machine paths and raw traces local."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def index(root, folders, output):
    with output.open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run",
                "relative_path",
                "bytes",
                "sha256",
                "revision",
                "valid",
                "terminal",
                "drive_state",
                "angle_deg",
                "ack",
                "stop_confirmed",
            ]
        )
        for folder in folders:

            def read(name, folder=folder):
                path = folder / name
                return (json.loads(path.read_text(encoding="utf8")) if path.exists() else {}) or {}

            batch = read("batch.json")
            if batch.get("backend") == "fake":
                raise ValueError("Synthetic sessions cannot be included")
            report = read("validation.json")
            shutdown = read("shutdown.json")
            r = shutdown.get("fault_disposition") or {}
            items = r.get("per_joint_results") or [{}]
            fb = items[0].get("feedback") or {}
            for path in sorted(folder.rglob("*")):
                if not path.is_file():
                    continue
                with path.open("rb") as src:
                    sha = hashlib.file_digest(src, "sha256").hexdigest()
                writer.writerow(
                    [
                        folder.name,
                        path.relative_to(root).as_posix(),
                        path.stat().st_size,
                        sha,
                        batch.get("commit"),
                        report.get("valid"),
                        report.get("terminal_state"),
                        fb.get("status_code"),
                        fb.get("position_deg"),
                        r.get("hardware_ack"),
                        r.get("hardware_stop_confirmed"),
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    index(args.root, [args.root / name for name in args.folders], args.out)
