"""Allowlisted, derived D tables and figures. No transports, raw trajectories, weights or operator records."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
TASK = BASE / "research/tasks/FV-04-TRAIN-EVAL"

# Source directories are relative to outputs/fv04. Do not glob a source into the publication.
GROUPS = {
    "original": ("training-ledger", "training.csv precision.csv coverage.csv phases.csv check.json"),
    "law": ("law-D20", "check.json summary.csv inferred.csv verified.csv"),
    "data": ("teacher-through-D20", "attempts.csv audit.json"),
    "field": (
        "part-teacher-review",
        "audit.json cell_standardized.csv cells.csv complete_cells.csv loading_order.csv mean_differences.csv overall.csv sensitivity_b3.csv sensitivity_omitted.csv teacher_split.csv teacher_windows.csv unpaired_differences.csv",
    ),
    "fits": (
        "real-fits",
        "actions.csv by_phase.csv coverage.csv cross.json cross_actions.csv cross_mean.csv extreme_actions.csv fit_checks.csv learning.csv paired_mean.csv paired_seeds.csv results_3.csv results_5.csv runs.csv verified.json",
    ),
    "blind": ("teacher-blind", "blind.json fit.json reproduction.json"),
    "query": ("blind-query", "proof.json reaction.csv summary.csv support.csv per_window.csv"),
    "early": ("teacher-mlp-results", "large_corrections.csv manifest.json means.csv models.csv per_seed.csv"),
    "masked": (
        "d-mlp-all",
        "large_corrections.csv manifest.json means.csv models.csv per_seed.csv motions.csv",
    ),
    "owner": ("d-owner", "audit.json events.csv"),
    "dossier": (
        "dossier-v2",
        "b_order.csv by_window.csv check.json d20_score.json first_load.json per_stage.csv per_visit_delta.csv post_stop.csv sensitivity.csv status.json weighting.csv",
    ),
    "split": ("cross-D", "registry.json splits.csv"),
    "crossed": (
        "cross-D-review",
        "assignment.csv cells.csv differences.csv learning.csv levels.csv paired.csv runs.csv seeds.csv verification.json visits.csv",
    ),
    "diff": (
        "d-extra-review",
        "actions.csv corrections.csv coverage.csv dependencies.csv differences.csv fit_checks.csv learning.csv paired.csv per_seed.csv performance.csv pulses.csv runs.csv same_budget.csv verification.json",
    ),
    "steps": (
        "same-steps-review",
        "learning.csv pairs.csv runs.csv snapshots.csv summary.csv verified.json visits.csv",
    ),
    "spot": (
        "cross-spot",
        "counterexamples.csv first_decisions.csv largest_cross_error.csv shared_clock.csv startup_loopback.csv verification.json",
    ),
}
FIGS = {
    "real-figures": (
        "1751e27664c061d9cc4b21dc1f24d1a861935e76",
        "b_first_load real_ablation teacher_coverage",
    ),
    "d-figures": ("9e10868c93e46ac34247193a41b0a29b8a03d406", "d20_cut d_exposure d_learning"),
    "cross-figures": ("a8786dcc470421bb353329ea7feceb63fb8db1b4", "d_crossed d_steps d_difference"),
}
SUBSET = "data/supported_teacher_25"
SUBROOT = "teacher-through-D20"
EXTRA = {
    "data/manifest.json": f"{SUBROOT}/{SUBSET}/manifest.json",
    "data/fit.json": f"{SUBROOT}/{SUBSET}_relative_fit.json",
    "dossier/interruption_panel.json": "interruption-panel-recheck.json",
}
GZIP = {
    "fits/cross_actions.csv",
    "crossed/assignment.csv",
    "crossed/cells.csv",
    "crossed/learning.csv",
    "crossed/visits.csv",
}
LOCAL_VIEWER = "实测力复核_69条曲线.html"
CHECKS = (
    "training-ledger/check.json",
    "dossier-v2/check.json",
    "d-extra-review/verification.json",
    "part-teacher-review/audit.json",
    "real-fits/verified.json",
    "cross-D-review/verification.json",
    "same-steps-review/verified.json",
    "cross-spot/verification.json",
    "d-mlp-all/manifest.json",
)
TXT = re.compile(
    r"(?i)(?:[a-z]:[\\/]|\\\\|/users/|\bCOM\d+\b|authorization_source|opening_authorization|operator[\-_]observation|authority_id|\b192\.168\.|token\s*[:=]|password|b601_capture_parameters|end_user|tcp:|127\.0\.0\.|github_pat_|ghp_)"
)
FINGERPRINT = "58cb409e6f80867e00efd04d895c08cb916f79b918994a4a42cb5f1cbe1293cb"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def lines(b):
    return b.replace(b"\r\n", b"\n")


def safe(b, suffix):
    if suffix == ".png":
        if not b.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Invalid image")
        return b
    text = lines(b).decode("utf-8-sig")
    if TXT.search(text) or "\0" in text or "Bearer " in text:
        raise ValueError("Not a derived public table")
    if suffix == ".json":
        json.loads(text)
    elif suffix == ".csv":
        data = csv.reader(io.StringIO(text))
        fields = next(data)
        if not fields or any(len(r) != len(fields) for r in data):
            raise ValueError("Ragged CSV")
    else:
        raise ValueError("Not a declared format")
    return text.encode()


def paths():
    output = {}
    for key, (directory, members) in GROUPS.items():
        for name in members.split():
            output[f"teacher/{key}/{name}"] = f"{directory}/{name}"
    output.update({"teacher/" + a: b for a, b in EXTRA.items()})
    for directory, (_, fields) in FIGS.items():
        for name in fields.split():
            output[f"figures/{name}.png"] = f"{directory}/{name}.png"
    return {k + (".gz" if k.removeprefix("teacher/") in GZIP else ""): v for k, v in output.items()}


def compare_sources(root):
    for rel in CHECKS:
        source = root / rel
        obj = load(source)
        for name, sig in (obj.get("files") or obj["sha256"]).items():
            if Path(name).name != name or sha((source.parent / name).read_bytes()) != sig:
                raise ValueError(f"Digest mismatch in {rel}: {name}")
    master = root / SUBROOT
    regen = root / (SUBROOT + "-rebuilt")
    m = load(master / SUBSET / "manifest.json")
    n = load(regen / SUBSET / "manifest.json")
    if m["fingerprint"] != FINGERPRINT or n["fingerprint"] != FINGERPRINT or m["sha256"] != n["sha256"]:
        raise ValueError("Training exposure changed after correction")
    for name, h in {
        **{SUBSET + "/" + k: v for k, v in m["sha256"].items()},
        "attempts.csv": m["attempt_table"],
    }.items():
        if any(sha((p / name).read_bytes()) != h for p in (master, regen)):
            raise ValueError("Changed labels or split")
    if (
        sha((master / "audit.json").read_bytes()) != m["audit"]
        or sha((regen / "audit.json").read_bytes()) != n["audit"]
    ):
        raise ValueError("Missing audit")
    status = load(root / "dossier-v2/status.json")
    if (
        status["test_status"] != "operator_paused"
        or status["unloaded"]
        or not status["D21_read_only"]
        or status["D22_started"]
        or sha((root / "teacher25c/dev-B/operator-correction.json").read_bytes())
        != status["correction_sha256"]
    ):
        raise ValueError("Changed final observation")
    return {
        "original": m["code"],
        "rebuild": n["code"],
        "fingerprint": m["fingerprint"],
        "identical": ["attempts.csv", *m["sha256"]],
        "labels_unchanged": True,
        "partial_through_D20": True,
    }


def check(dest):
    index = load(dest / "teacher/index.json")
    if set(index["files"]) != set(paths()) or index["data"]["fingerprint"] != FINGERPRINT:
        raise ValueError("Incomplete file set")
    for name, src in paths().items():
        record = index["files"][name]
        if record["relative_source"] != src:
            raise ValueError("Changed source")
        content = (dest / name).read_bytes()
        if name.endswith(".gz"):
            if sha(content) != record["packed_hash"]:
                raise ValueError("Compressed file changed")
            content = gzip.decompress(content)
        if sha(safe(content, Path(src).suffix)) != record["sha256"]:
            raise ValueError("Changed table " + name)

    def table(name):
        with (dest / "teacher" / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    ledger = table("field/teacher_windows.csv")
    statuses = load(dest / "teacher/dossier/status.json")
    if (
        len(ledger) != 22
        or len({r["station"] for r in ledger}) != 22
        or statuses["unloaded"]
        or statuses["D22_started"]
        or {r["station"] for r in ledger if r["passed"] != "True"} != {"D14", "D03", "D20"}
        or sum(int(r["accepted"]) for r in ledger) != 3123
        or sum(int(r["labels"]) for r in ledger) != 2825
        or sum(int(r["opening_commanded"]) for r in ledger) != 1309
    ):
        raise ValueError("D denominator changed")
    for key, count, total in (("fits", 50, 142460), ("crossed", 210, 277550), ("diff", 30, 72760)):
        fits = table(key + "/runs.csv")
        if len(fits) != count or sum(int(r["last_updates"]) for r in fits) != total:
            raise ValueError("New training totals")
        for r in fits:
            reload_fields = [k for k in r if "reload" in k and "deg" in k]
            if (
                len(reload_fields) != 3
                or any(float(r[k]) for k in reload_fields)
                or any(
                    not re.fullmatch("[0-9a-f]{64}", r[phase + "_sha256"])
                    for phase in ("best", "budget", "last")
                )
            ):
                raise ValueError("Unverified model")
    steps = table("steps/snapshots.csv")
    if (
        len(steps) != 360
        or len({r["sha256"] for r in steps if r["source"] != "parent"}) != 240
        or any(float(r["max_reload_deg"]) for r in steps)
    ):
        raise ValueError("Continuation evidence mismatch")
    print(
        "verified",
        len(paths()),
        "derived files plus index; 22 attempts; 290 fits; 105 branches; 15 full replays",
    )


def bundle(root, dest):
    data = compare_sources(root)
    files = {}
    for target, raw in paths().items():
        p = root / raw
        if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError("Not a local file")
        content = safe(p.read_bytes(), p.suffix)
        files[target] = content
    viewer = (root / LOCAL_VIEWER).read_bytes()
    if b"__FIELD_RUNS__" in viewer or viewer.count(b'"force":[') != 69:
        raise ValueError("Unexpected viewer")
    index = {
        "code": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=BASE, env=os.environ.copy(), text=True
        ).strip(),
        "relative_to": "outputs/fv04",
        "text_encoding": "utf-8 LF, decompress .gz before checking inner hashes",
        "data": data,
        "viewer_local_only": {
            "name": LOCAL_VIEWER,
            "sha256": sha(viewer),
            "bytes": len(viewer),
            "code": "23858947d21a71a30f269e2be22356923ba34085",
        },
        "figures": {d: v[0] for d, v in FIGS.items()},
        "files": {},
    }
    dest.mkdir(parents=True, exist_ok=False)
    for target, src in paths().items():
        entry = {"relative_source": src, "sha256": sha(files[target])}
        p = dest / target
        p.parent.mkdir(parents=True, exist_ok=True)
        value = files[target]
        if p.suffix == ".gz":
            value = gzip.compress(value, compresslevel=9, mtime=0)
            entry["packed_hash"] = sha(value)
        with p.open("xb") as sink:
            sink.write(value)
        index["files"][target] = entry
    (dest / "teacher/index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    check(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    opts = p.parse_args()
    if opts.verify:
        check(opts.out or TASK)
    else:
        if opts.out is None or opts.root is None:
            p.error("Supply an existing local --root and a new staging --out")
        bundle(opts.root, opts.out)
