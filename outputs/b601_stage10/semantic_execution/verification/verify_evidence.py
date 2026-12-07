"""Verify the final offline evidence from recorded source frames, first-run failures and CPU tests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
PACK = HERE.parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def expect(check, explanation):
    if not check:
        raise ValueError(explanation)


def artifact(path):
    return str(path.resolve().relative_to(REPO).as_posix())


def reviewed(path, source_hashes, sealed=None):
    for name, expected in source_hashes.items():
        file = path / name
        key = Path(name).as_posix()
        actual = sealed[key] if sealed and key in sealed else sha(file)
        expect(actual == expected, f"Changed input: {file}")


def test_results(path):
    cases = list(ElementTree.parse(path).iter("testcase"))
    failed = [
        f"{c.get('classname')}::{c.get('name')}"
        for c in cases
        if c.find("failure") is not None or c.find("error") is not None
    ]
    return {
        "tests": len(cases),
        "failures_or_errors": failed,
        "skips": sum(c.find("skipped") is not None for c in cases),
        "by_test_file": dict(Counter(c.attrib["classname"] for c in cases)),
    }


def check_lifecycle(folder):
    summary = load(folder / "execution_summary.json")
    with (folder / "frame_chain.csv").open(encoding="utf-8-sig", newline="") as f:
        exported = list(csv.DictReader(f))
    seen = {(r["case"], r["method"], int(r["frame"])) for r in exported}
    original = set()
    for strategy, methods in summary.items():
        replay = load(folder / f"{strategy}.json")
        for method, stat in methods.items():
            rows = replay["methods"][method]["rows"]
            tail = rows[-1]
            original.update((strategy, method, r["frame"]) for r in rows)
            expect(
                all(r["physical_force_of_prediction_n"] is None for r in rows),
                "Replay credited with measured outcome",
            )
            if strategy in {"edges", "retransmit"}:
                expect(
                    tail["frame"] == 399
                    and not tail["tick"]["submitted"]
                    and stat["fault"] == "task_condition_expired"
                    and tail["source_ns"] > tail["last_accepted_condition_expires_ns"],
                    "Stale packet survived",
                )
            if strategy == "refresh":
                target = 3.0 if method == "B3_frozen_pointer" else 5.0
                used = [r for r in rows if r["consumed_feedback_target_n"] is not None]
                expect(
                    len(used) == 17
                    and all(
                        r["consumed_feedback_target_n"] == target and r["tick"]["submitted"] for r in used
                    )
                    and stat["fault"] is None
                    and tail["frame"] == 406,
                    "Fresh condition did not drive the expected 17 ticks",
                )
            if strategy == "cancel":
                expect(
                    tail["frame"] == 401
                    and tail["owner_phase"] == "closed"
                    and not tail["tick"]["submitted"]
                    and tail["owner_condition_n_before_tick"] is None
                    and tail["receipt"]["old_packet_after_cancel"]["intent"] == "wrong_attempt",
                    "Cancellation allowed stale execution",
                )
            if strategy == "full_rate_permissions":
                expect(
                    tail["frame"] == 387
                    and not tail["tick"]["submitted"]
                    and not stat["feedback_targets_n_and_ticks"],
                    "Contact succeeded despite absent live permission",
                )
    expect(len(original) == len(exported) and original == seen, "Per-frame chain lost or duplicated events")
    return {"frame_rows": len(seen), "five_strategies": summary}


def check_release(file, sealed):
    result = load(file)
    observed = Counter()
    for row in result["rows"]:
        positive = row["case_id"].endswith("_release")
        key = (row["condition"], positive)
        opened = bool(row["submitted_opening_deg"])
        expect(row["physical_release_observed"] is None, "Memory release treated as a physical outcome")
        expect(
            opened == (positive and row["condition"] == "observer_assisted"), "Unexpected or missing release"
        )
        if opened:
            post = row["post_release"]
            expect(
                row["tick"]["source"] == "release"
                and row["signed_release_travel_close_positive_deg"] < 0
                and post["active_force_n"] is None
                and post["phase_after_commit"] == "released"
                and post["pending_pre_release_receipt"]["intent"] == "pre_release_source",
                "Pre-release grant replayed",
            )
        observed[(key, opened)] += 1
    expect(
        len(result["rows"]) == 40 and sum(v for (_, opened), v in observed.items() if opened) == 4,
        "Release denominator changed",
    )
    reviewed(REPO, result["implementation_sha256"], sealed)
    return {
        "paired_observations": len(result["inputs"]),
        "rows": len(result["rows"]),
        "automatic_positive_submissions": 0,
        "observer_assisted_positive_submissions": 4,
        "negative_variants_without_release": 24,
    }


def check_matches():
    output = {}
    for label, count, matched in (("software_matched_triplet", 1, 0), ("software_matched_triplet_v2", 3, 3)):
        folder = PACK / label
        p = load(folder / "report/report.json")
        manifest = load(folder / "stream/manifest.json")
        expect(
            manifest["metadata"]["backend"] == "fake" and load(folder / "session.json")["backend"] == "fake",
            "Unexpected physical backend",
        )
        reviewed(folder / "stream", {k: v["sha256"] for k, v in manifest["files"].items()})
        expect(
            p["registered_attempts"] == count
            and p["held_references_verified"] == count
            and set(p["horizons_ms"]) == {"20", "100", "200"}
            and all(v["matched"] == matched for v in p["horizons_ms"].values())
            and p["paired_contrasts"] == 2 * matched,
            "Mismatch with independent matched-triplet evidence",
        )
        output[label] = {
            "attempts": count,
            "matched_by_horizon": {h: x["matched"] for h, x in p["horizons_ms"].items()},
            "contrasts": p["paired_contrasts"],
        }
    return output


def main():
    """Write a file-content manifest for one reproducible evaluation bundle."""
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path, help="Final result folder inside verification")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    seal_file = bundle / "development_check/method_freeze.json"
    seal = load(seal_file)
    actual_code = load(bundle / "working_bytes.json")
    sealed = actual_code["files_sha256"]
    reviewed(REPO, seal["files_sha256"], sealed)
    suite = test_results(bundle / "targeted.xml")
    expect(
        suite["tests"] >= 92 and not suite["failures_or_errors"] and not suite["skips"],
        "Targeted suite not green",
    )
    previous = test_results(HERE / "targeted_before_recheck.xml")
    expect(len(previous["failures_or_errors"]) == 1, "Original version-drift regression missing")
    dev = load(bundle / "development_check/check.json")
    records = load(bundle / "development_check/decisions.json")
    expect(
        len(records) == dev["predictions"] == 100
        and dev["public_cases"] == 25
        and dev["physical_attempts"] == 0
        and len({(r["id"], r["method"]) for r in records}) == 100,
        "Development denominator changed",
    )
    by_id = {}
    for r in records:
        key = r["id"]
        same = by_id.setdefault(key, r["shared_input_sha256"])
        expect(
            same == r["shared_input_sha256"] and r["complete_task_pass"] is None,
            "Unequal observations or unsupported task score",
        )
    expect(
        len(by_id) == 25 and dev["decisions_sha256"] == sha(bundle / "development_check/decisions.json"),
        "Wrong development score file",
    )
    expect(
        dev["continuous_owner_sha256"] == sha(bundle / "development_check/continuous_owner.json"),
        "Wrong continuous receipt",
    )
    lifecycle = check_lifecycle(bundle / "lifecycle")
    release = check_release(bundle / "release/paired_release.json", sealed)
    live = HERE / "checkout_now"
    delta = load(live / "after.json")
    expect(load(live / "before.json") == delta, "Current-checkout inputs changed during the retest")
    with ZipFile(live / "changed_files.zip") as archive:
        expect(set(archive.namelist()) == set(delta), "Current-checkout delta is incomplete")
        for path, digest in delta.items():
            expect(
                hashlib.sha256(archive.read(path)).hexdigest() == digest,
                f"Wrong retained current file {path}",
            )
    live_release = check_release(live / "release/paired_release.json", {**sealed, **delta})
    latest = test_results(live / "targeted.xml")
    takeover = test_results(HERE / "takeover_current.xml")
    expect(
        latest["tests"] == 94 and not latest["failures_or_errors"] and not latest["skips"],
        "Checkout regression",
    )
    expect(
        takeover["tests"] == 3 and not takeover["failures_or_errors"] and not takeover["skips"],
        "Pilot takeover failed",
    )
    triplets = check_matches()
    phase = load(PACK / "phase/summary.json")
    reviewed(PACK / "phase", phase["result_sha256"])
    reviewed(REPO, phase["source_sha256"], sealed)
    expect(
        phase["first_wrong"]["frame"] == 388
        and phase["first_wrong"]["observed_phase"] == "hold"
        and phase["exact_active_slot_or_refusal"]
        == {
            "L0/original": 16,
            "L0/explicit_stage_guard": 16,
            "L2/original": 6,
            "L2/explicit_stage_guard": 14,
        },
        "Binding diagnostic changed",
    )
    bc = load(PACK / "frozen_admission/bc_check.json")
    reviewed(REPO, bc["sources_sha256"], sealed)
    expect(
        bc["exit"] == 0
        and not bc["output_created"]
        and bc["preflight"]["learner_enabled"] is False
        and bc["preflight"]["interaction_contract"]["proposal_limit_deg_s"] == 4,
        "Frozen approval leaked into execution",
    )
    sealed_bc = load(bundle / "bc.log")
    expect(
        sealed_bc["bc_sha256"] == bc["preflight"]["bc_sha256"]
        and sealed_bc["learner_enabled"] is False
        and sealed_bc["interaction_contract"]["proposal_limit_deg_s"] == 4
        and not (bundle / "unopened_device_run").exists(),
        "BC read-only recheck mismatch",
    )
    signed_files = set(bundle.rglob("*.json")) | set(bundle.rglob("*.csv")) | set(bundle.glob("*.log"))
    signed_files.add(bundle / "targeted.xml")
    signed_files.update(
        [
            HERE / "targeted.xml",
            HERE / "targeted_before_recheck.xml",
            Path(__file__),
            PACK / "frozen_admission/bc_check.json",
            PACK / "phase/summary.json",
            PACK / "phase/controls.json",
            PACK / "phase/pointer_io.json",
            PACK / "phase/frames.csv",
        ]
    )
    for case in triplets:
        signed_files.update(
            [
                PACK / case / "session.json",
                PACK / case / "stream/manifest.json",
                PACK / case / "report/report.json",
            ]
        )
    expect(sha(bundle / "source_bytes.zip") == actual_code["archive_sha256"], "Archived source bytes changed")
    live_drift = {
        name: sha(REPO / name) if (REPO / name).is_file() else None
        for name, expected in sealed.items()
        if not (REPO / name).is_file() or sha(REPO / name) != expected
    }
    signed_files.update(
        [bundle / "working_bytes.json", bundle / "source_bytes.zip", HERE / "sealed_checks.py"]
    )
    signed_files.update(p for p in live.rglob("*") if p.is_file())
    signed_files.add(HERE / "takeover_current.xml")
    result = {
        "scope": "disconnected CPU/recorded inputs and fake fixtures only",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "bundle": artifact(bundle),
        "method_freeze_sha256": sha(seal_file),
        "source_zip_sha256": actual_code["archive_sha256"],
        "checkout_drift_after_capture": live_drift,
        "tests": suite,
        "checkout_retest": {"tests": latest, "release": live_release, "takeover_subset": takeover},
        "prior_result": previous,
        "semantic_development": {"cases": len(by_id), "predictions": len(records), "summary": dev["summary"]},
        "lifecycle": lifecycle,
        "release": release,
        "phase": phase["exact_active_slot_or_refusal"],
        "software_probe": triplets,
        "archived_bc": bc["preflight"]["bc_sha256"],
        "sha256": {artifact(p): sha(p) for p in sorted(signed_files)},
    }
    (HERE / "acceptance.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"Verified {len(signed_files)} artifacts, {suite['tests']} tests, {len(records)} semantic predictions, {lifecycle['frame_rows']} lifecycle rows"
    )


if __name__ == "__main__":
    main()
