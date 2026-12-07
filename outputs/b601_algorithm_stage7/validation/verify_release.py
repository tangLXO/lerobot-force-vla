"""Freeze (once) or verify the local stage-seven deliverables, hashes, links and test receipts."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
MANIFEST = OUT / "validation/artifacts.json"
REPORTS = (
    "DATASET_AUDIT.md",
    "SHARED_INTERFACE.md",
    "SMALL_BRAIN_RESULTS.md",
    "CONTACT_REPRESENTATION_RESULTS.md",
    "BRAIN_SEMANTICS_RESULTS.md",
    "STAGE7_ALGORITHM_SUMMARY.md",
)
EXPECTED_CONTRACT_SHA = "b0b5de870f402c9a48ef3221282fc4f9e8147aefaf60a061a27cd0a6a87e8bf8"


def digest(path):
    """Read the SHA-256 without loading the whole artifact into memory."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def links_and_tests():
    """Check every local report target and deduplicate passed tests across both environments."""
    links = 0
    for name in REPORTS:
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", (OUT / name).read_text("utf-8")):
            local = unquote(target.split("#")[0]).strip("<>")
            if not local or "://" in local:
                continue
            path = OUT / local
            if path != MANIFEST and not path.exists():
                raise FileNotFoundError(f"{name} refers to {path}")
            links += 1
    tests, skipped = set(), set()
    for xml in ("algorithm_tests.xml", "plotting_regression.xml"):
        for tc in ElementTree.parse(OUT / "validation" / xml).iter("testcase"):
            name = (tc.attrib["classname"], tc.attrib["name"])
            if tc.find("failure") is not None or tc.find("error") is not None:
                raise ValueError(f"Test failed: {name}")
            if tc.find("skipped") is None:
                tests.add(name)
            else:
                skipped.add(name)
    if skipped - tests:
        raise ValueError("A skipped test has no successful replay")
    return links, len(tests)


def release_files():
    """Enumerate canonical algorithm inputs, source files, evidence and delivered weights."""
    files = {OUT / "DATA_CONTRACT.json", *(OUT / n for n in REPORTS)}
    for folder in ("data", "small_brain", "contact", "condition_actions", "semantics", "validation"):
        files.update(p for p in (OUT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    files.discard(MANIFEST)
    for name in ("model", "task_condition", "pilot_data", "pilot_experiment"):
        files.add(ROOT / f"src/lerobot/force_student/{name}.py")
    for pattern in (
        "examples/force_student/stage7_*.py",
        "examples/force_teacher/stage7_semantics*.py",
        "src/lerobot/policies/pi0/stage7_semantics*.py",
        "tests/force_control/test_stage7_pilot*.py",
        "tests/force_control/test_stage7_task_condition.py",
        "tests/policies/pi0_pi05/test_stage7_semantics.py",
    ):
        files.update(ROOT.glob(pattern))
    return sorted(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if digest(OUT / "DATA_CONTRACT.json") != EXPECTED_CONTRACT_SHA:
        raise ValueError("The public data contract changed")
    links, tests = links_and_tests()
    if args.freeze:
        if MANIFEST.exists():
            raise FileExistsError("A frozen release manifest already exists")
        manifest = {
            "stage": 7,
            "contract_version": "1.0.0",
            "task_interface_version": "1.0.0",
            "root": str(ROOT),
            "research_plan_sha256_at_release": digest(ROOT / "RESEARCH_PLAN.md"),
            "local_links_checked": links,
            "unique_targeted_tests_passed": tests,
            "files": {p.relative_to(ROOT).as_posix(): digest(p) for p in release_files()},
        }
        MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    entries = json.loads(MANIFEST.read_bytes())["files"]
    for relative, expected in entries.items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Release hash differs for {relative}")
    print(f"{len(entries)} artifact/source hashes, {links} local links, {tests} unique tests")
