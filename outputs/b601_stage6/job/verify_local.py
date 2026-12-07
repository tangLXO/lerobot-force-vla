"""Validate the project copy against the H100 receipts, including the full native checkpoint."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    native = ROOT / "training/extend/checkpoints/001000"
    manifest = read(ROOT / "job/extend_checkpoints.json")["files"]
    assert set(manifest) == {p.relative_to(native).as_posix() for p in native.rglob("*") if p.is_file()}
    full_bytes = 0
    for name, expected in manifest.items():
        file = native / name
        assert file.stat().st_size == expected["size"] and checksum(file) == expected["sha256"], name
        full_bytes += expected["size"]
    deltas = []
    for mode in ("single", "six", "extend"):
        folder = ROOT / "training" / mode / "diagnostics"
        for score in sorted(folder.glob("step_*/score.json")):
            item = read(score).get("delta")
            if not item:
                continue
            path = folder / item["file"]
            assert checksum(path) == item["sha256"]
            deltas.append(dict(mode=mode, file=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                               sha256=item["sha256"]))
    assert len(deltas) == 5
    result = dict(full_checkpoint_files=len(manifest), full_checkpoint_bytes=full_bytes,
                  full_checkpoint="training/extend/checkpoints/001000", overlays=deltas)
    (ROOT / "job/local_weights.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(manifest)} full-checkpoint files and {len(deltas)} tensor overlays")


if __name__ == "__main__":
    main()
