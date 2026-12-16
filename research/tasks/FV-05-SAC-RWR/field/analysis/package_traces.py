"""Package only the local measured receipts and weights. No runners, launchers or open grants."""

import hashlib
import json
import zipfile
from pathlib import Path

here = Path(__file__).resolve().parent
base = here.parent
dest = here / "B23_32实测与权重.zip"
site = base / "B23-04"
files = []
for p in site.rglob("*"):
    if not p.is_file() or p.suffix not in {".json", ".jsonl", ".npz", ".pt"}:
        continue
    if p.name in {"grant.json", "batch-002.json", "approval.json", "batch.json", "local-ready.json"}:
        continue
    files.append(p)
real = base / "B23-02/F001"
for p in real.rglob("*"):
    if not p.is_file() or p.suffix not in {".json", ".jsonl"} or "isolated-mock" in p.parts:
        continue
    if p.name not in {"approval.json", "batch.json", "local-ready.json"}:
        files.append(p)
for p in (
    base / "B23-02/fault.json",
    base / "B23-02/lock.json",
    base / "B23-03" / "fault.json",
    base / "B23-03/F001/opening-01/unload-before.json",
):
    if p.is_file():
        files.append(p)
for phase in ("opening-01", "physical-01"):
    for name in ("control.jsonl", "raw_force.jsonl"):
        assert len([p for p in files if p.name == name and phase in p.parts]) == 32
assert len([p for p in files if p.name == "policy.pt"]) == 4
checks = {}
with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
    for p in sorted(files):
        b = p.read_bytes()
        name = p.relative_to(base).as_posix()
        checks[name] = hashlib.sha256(b).hexdigest()
        z.writestr(name, b)
    z.writestr("SHA256.json", json.dumps(checks, indent=1))
with zipfile.ZipFile(dest, "r") as z:
    for name, sha in checks.items():
        assert hashlib.sha256(z.read(name)).hexdigest() == sha
print(dest, len(checks), dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())
