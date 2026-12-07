"""Freeze or verify reports, score files, checkpoints, source code and test receipts for stage eight."""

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
    "STAGE8_ALGORITHM_SUMMARY.md",
    "MULTISCALE_CONTACT_RESULTS.md",
    "LEARNED_FEEDBACK_CLOSED_LOOP.md",
    "SEMANTIC_BINDING_RESULTS.md",
    "PORTABLE_FORCE_VLA_INTERFACE.md",
    "BRAIN_TACTILE_FUSION.md",
)


def digest(path):
    """Compute the SHA-256 of an artifact using a bounded read buffer."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def release_files():
    """Enumerate algorithm-owned deliverables and the previous version's dependency manifest."""
    files = {OUT / name for name in REPORTS}
    for folder in ("multiscale", "closed_loop", "semantics", "portable", "fusion", "validation"):
        files.update(p for p in (OUT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    files.discard(MANIFEST)
    for pattern in (
        "examples/force_student/stage8_*.py",
        "examples/force_teacher/stage8_binding*.py",
        "examples/force_teacher/stage8_brain_tactile.py",
        "src/lerobot/force_student/multiscale_feedback.py",
        "src/lerobot/force_student/portable_feedback.py",
        "src/lerobot/force_student/contact_simulation.py",
        "src/lerobot/policies/pi0/stage8_binding.py",
        "tests/force_control/test_multiscale_feedback.py",
        "tests/force_control/test_stage8_feedback_simulation.py",
        "tests/force_control/test_stage8_portable.py",
        "tests/policies/pi0_pi05/test_stage8_binding.py",
        "outputs/b601_algorithm_stage7/validation/artifacts.json",
        "outputs/b601_algorithm_stage7/DATA_CONTRACT.json",
    ):
        matches = list(ROOT.glob(pattern))
        if not matches:
            raise FileNotFoundError(pattern)
        files.update(matches)
    return sorted(files)


def report_checks():
    """Resolve local report links and read the actual outcomes of the combined targeted test run."""
    count = 0
    for name in REPORTS:
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", (OUT / name).read_text("utf-8")):
            local = unquote(target.partition("#")[0]).strip("<>")
            if not local or "://" in local:
                continue
            path = OUT / local
            if path != MANIFEST and not path.exists():
                raise FileNotFoundError(f"{name}: {local}")
            count += 1
    cases = list(ElementTree.parse(OUT / "validation/targeted.xml").iter("testcase"))
    passed = {(item.attrib["classname"], item.attrib["name"]) for item in cases}
    if (
        len(cases) != len(passed)
        or not passed
        or any(item.find(tag) is not None for item in cases for tag in ("failure", "error", "skipped"))
    ):
        raise ValueError("The combined suite contains repeated, failed, missing, or skipped cases")
    return count, len(passed)


def main():
    """Create a release once, or check every pinned file against its recorded digest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    links, tests = report_checks()
    if args.freeze:
        data = {
            "stage": 8,
            "pilot_data_contract": "1.0.0",
            "portable_task_contract": "1.1.0",
            "research_plan_at_release_sha256": digest(ROOT / "RESEARCH_PLAN.md"),
            "local_report_links": links,
            "targeted_tests_passed": tests,
            "files": {path.relative_to(ROOT).as_posix(): digest(path) for path in release_files()},
        }
        with MANIFEST.open("x", encoding="utf-8") as file:
            file.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    saved = json.loads(MANIFEST.read_bytes())
    for relative, expected in saved["files"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Release hash changed: {relative}")
    if (links, tests) != (saved["local_report_links"], saved["targeted_tests_passed"]):
        raise ValueError("Report or test counts differ from release")
    print(f"Verified {len(saved['files'])} files, {links} report links and {tests} targeted tests.")


if __name__ == "__main__":
    main()
