"""Package locally, excluding executable motion entry points and live approval files."""

import hashlib
import json
import zipfile
from pathlib import Path

d = Path(__file__).resolve().parent
site = d.parent / "F24-01"
index = json.loads((d / "evidence.json").read_bytes())
assert index["complete"] and len(index["records"]) == 24 and (site / "review-24.json").is_file()
assert not (site / "STOP").exists() and not (site / "fault.json").exists()
archive = d / "FV05_24抓实测与冻结模型.zip"
included = []
omitted = {"approval.json", "local-ready.json", "batch-001.json"}
for p in site.rglob("*"):
    if not p.is_file() or p.name in omitted or p.suffix not in {".json", ".jsonl", ".npz", ".pt"}:
        continue
    if "initial-pack-only" in p.parts or "base-copies-only" in p.parts:
        continue
    if p.name == "retention.npz":
        continue
    included.append(p)
assert sum(p.suffix == ".pt" for p in included) == 5
for phase in ("physical-01", "opening-01"):
    for name in ("control.jsonl", "raw_force.jsonl"):
        assert sum(p.name == name and phase in p.parts for p in included) == 24

analyses = [
    p
    for p in d.iterdir()
    if p.suffix in {".cjs", ".json", ".csv", ".html", ".py"}
    and p.name not in {"preview.html", "visible.json", "archive.py", "hashes.json"}
]
assert (d / "Force-VLA_24抓纠偏真机复测.html") in analyses
bundle = d / "FV05_24抓结果与复算.zip"


def digest(b):
    """Return each file's content hash."""
    return hashlib.sha256(b).hexdigest()


def make(dest, paths):
    """Preserve the relative evidence paths and test every entry after closing."""
    checks = {}
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in sorted(paths):
            raw = p.read_bytes()
            name = p.relative_to(d.parent).as_posix()
            assert name not in checks
            checks[name] = digest(raw)
            z.writestr(name, raw)
        label = dest.stem
        z.writestr(label + "_SHA256.json", json.dumps(checks, indent=1, ensure_ascii=False))
    with zipfile.ZipFile(dest, "r") as z:
        for name, sha in checks.items():
            assert digest(z.read(name)) == sha
    print(dest.name, len(checks), dest.stat().st_size)
    return {"entries": len(checks), "size": dest.stat().st_size, "sha256": digest(dest.read_bytes())}


result = {bundle.name: make(bundle, analyses), archive.name: make(archive, included)}
(d / "hashes.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
