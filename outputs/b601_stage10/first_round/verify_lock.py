"""Check the recorded source, inputs and results without starting a device or writing files."""

import hashlib
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path

PACK = Path(__file__).resolve().parent
ROOT = PACK.parents[2]


def main():
    """List mismatches relative to the first-round snapshot."""
    manifest = json.loads((PACK / "lock.json").read_text(encoding="utf-8"))
    errors = []
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if head != manifest["head"]:
        errors.append(f"HEAD {head}")
    for name, expected in manifest["files"].items():
        path = ROOT / name
        if not path.is_file():
            errors.append(f"missing {name}")
        else:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    errors.append(f"changed {name}")
    for package, expected in manifest["runtime_versions"].items():
        try:
            installed = metadata.version(package)
        except metadata.PackageNotFoundError:
            installed = None
        if installed != expected:
            errors.append(f"{package} {installed} (locked {expected})")
    if platform.python_version() != manifest["python"]:
        errors.append(f"python {platform.python_version()}")
    print(json.dumps({"head": head, "checked_files": len(manifest["files"]), "mismatches": errors}, indent=2))
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
