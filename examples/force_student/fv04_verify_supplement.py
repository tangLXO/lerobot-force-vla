"""Export portable evidence checksums and verify the public FV04 supplement without model files."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

TASK = Path(__file__).resolve().parents[2] / "research/tasks/FV-04-TRAIN-EVAL"
SUP = TASK / "supplement"


def digest(path):
    if path.suffix in (".md", ".csv", ".html", ".json", ".py"):
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def export(root):
    dest = SUP / "receipts"
    dest.mkdir(exist_ok=False, parents=True)
    for name in ("original", "expanded", "servo", "branches"):
        base = root / name
        for key in ("protocol", "index"):
            p = base / (key + ".json")
            if p.is_file():
                (dest / f"{name}_{key}.json").write_bytes(p.read_bytes())
    for p in (
        root / "original/checkpoints.csv",
        root / "expanded/anchors.csv",
        root / "expanded/profiles.csv",
    ):
        (dest / p.name).write_bytes(p.read_bytes())
    for name in ("expanded", "servo"):
        df = pd.read_parquet(root / name / "layout.parquet")
        df.to_parquet(dest / f"{name}_layout.parquet", index=False, compression="zstd")
    data = {
        p.relative_to(SUP).as_posix(): digest(p)
        for p in sorted(SUP.rglob("*"))
        if p.is_file() and p.name != "sha256.json"
    }
    (SUP / "sha256.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def verify():
    sums = json.loads((SUP / "sha256.json").read_bytes())
    for path, sig in sums.items():
        require(digest(SUP / path) == sig, path)
    for md in SUP.rglob("*.md"):
        for href in re.findall(r"\]\(([^)]+)\)", md.read_text(encoding="utf-8")):
            if "://" not in href and not href.startswith("#"):
                require((md.parent / href.split("#")[0]).exists(), href)
    df = pd.read_parquet(SUP / "tables/trials.parquet")
    require(len(df) == 645120 and df.id.nunique() == 23040 and df.contact.nunique() == 48, "main size")
    require(df.groupby(["arm", "fit", "id"]).size().eq(1).all(), "pairing")
    require(df.window_pass.eq(df["passed"]).all(), "score comparison")
    loss = df[
        [
            "build_low_ms",
            "build_high_ms",
            "reload_low_ms",
            "reload_high_ms",
            "recover_low_ms",
            "recover_high_ms",
            "hold_out_ms",
            "missing_ms",
        ]
    ].sum(1)
    require((df.band_ms + loss).eq(3000).all(), "time budget")
    per = pd.read_csv(SUP / "tables/training_seeds.csv")
    keys = ["arm", "fit", "stage"]
    cols = ["complete", "window_pass", "stops", "low_pair", "eligible", "recovered", "steady_end"]
    expected = per.set_index(keys)[cols].sort_index()
    changes = df.groupby(keys)[cols].sum().sort_index()
    pd.testing.assert_frame_equal(changes, expected, check_dtype=False)
    np.testing.assert_allclose(
        df.groupby(keys).band_ms.mean().sort_index(), per.set_index(keys).sort_index().band_ms, rtol=1e-6
    )
    five = pd.read_csv(SUP / "tables/legacy5.csv")
    require(len(five) == 84 and five.n.sum() == 20160, "legacy")
    checks = pd.read_parquet(SUP / "tables/checks.parquet")
    require(
        checks.groupby("batch").size().to_dict() == {"age": 2688, "anchor": 36288, "original": 2688},
        "archive",
    )
    original = checks[checks.batch.eq("original") & checks.fit.eq(42)].groupby("arm").window_pass.sum()
    require(original["SimS"] == 24 and original["SimH"] == 0, "published loading replication")
    data = pd.read_csv(SUP / "audit/servo_fits.csv")
    require(data.n.sum() == 161280, "servo count")
    branch = json.loads((SUP / "receipts/branches_index.json").read_bytes())
    records = branch["records"]
    require(
        len(records) == 1248
        and len({r["file"] for r in records}) == 1248
        and sum(r["rows"] for r in records) == 1248 * 96 * 19,
        "incomplete action branches",
    )
    a = pd.read_csv(SUP / "branches/all.csv")
    require(
        a.offered.sum() == 1248 * 96 * 18
        and a.reached.sum() == sum(r["reached"] for r in records)
        and a.net.eq(a.gain - a.harm).all(),
        "counterfactual totals",
    )
    require((a.reached <= a.offered).all() and (a.gain + a.harm <= a.reached).all(), "action accounting")
    r = pd.read_csv(SUP / "reposition.csv")
    require(
        len(r) == 48
        and r.independent_placement.nunique() == 48
        and r.groupby("arm").first_B3.sum().eq(3).all()
        and r.status.eq("DRAFT_ONLY").all(),
        "repositioning",
    )
    gallery = pd.read_csv(SUP / "traces/examples.csv")
    require(len(gallery) == 56 and gallery.groupby("id").arm.nunique().eq(8).all(), "gallery")
    print(
        "Verified",
        len(sums),
        "file hashes, links, clocks, paired denominators, action outcomes and draft slots.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export", type=Path)
    options = cli.parse_args()
    if options.export:
        export(options.export)
    verify()
