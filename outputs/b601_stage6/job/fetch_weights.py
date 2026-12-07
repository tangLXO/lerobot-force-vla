"""Mirror the measured tensor overlays into the project, with a verified atomic rename."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "work/force-vla/runs/b601-stage6-20261202"


def verify(path, expected):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("modes", nargs="+", choices=["single", "six", "extend"])
    args = parser.parse_args()
    for mode in args.modes:
        folder = ROOT / "training" / mode / "diagnostics"
        scores = sorted(folder.glob("step_*/score.json"))
        if not scores:
            raise ValueError(f"Missing scores for {mode}")
        for path in scores:
            record = json.loads(path.read_text(encoding="utf-8")).get("delta")
            if record is None:
                continue
            dest = folder / record["file"]
            if dest.exists():
                if not verify(dest, record["sha256"]):
                    raise ValueError(f"Existing weight differs: {dest}")
                continue
            scratch = dest.with_suffix(".partial-transfer")
            name = dest.relative_to(ROOT).as_posix()
            subprocess.run(["scp", "-q", f"cluster-login:{REMOTE}/{name}", str(scratch)], check=True)
            if not verify(scratch, record["sha256"]):
                raise IOError(f"Transfer checksum failed: {dest}")
            scratch.replace(dest)
            print(f"{name} {dest.stat().st_size} {record['sha256']}", flush=True)


if __name__ == "__main__":
    main()
