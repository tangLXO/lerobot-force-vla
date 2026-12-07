"""Archive only the local source bytes that enter the first-round offline acceptance."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]


def main():
    """Record an immutable code sample before running its unchanged normal entry points."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((HERE / "recheck/development_check/method_freeze.json").read_bytes())["files_sha256"]
    release = json.loads((HERE / "recheck/release/paired_release.json").read_bytes())["implementation_sha256"]
    names = {Path(k).as_posix() for k in set(freeze) | set(release) if Path(k).suffix in {".py", ".json"}}
    names.update(
        [
            "src/lerobot/force_control/contact_probe.py",
            "src/lerobot/force_control/async_plan.py",
            "src/lerobot/force_control/runtime.py",
            "src/lerobot/force_control/safety.py",
            "src/lerobot/force_rl/config.py",
            "src/lerobot/force_rl/online.py",
            "src/lerobot/force_rl/session.py",
            "examples/force_student/first_round_physical.py",
            "examples/force_student/stage9b_probe.py",
            "examples/force_student/stage9b_probe_report.py",
            "examples/force_student/stage10_cerebellum.py",
            "examples/force_teacher/stage7/local_runtime.py",
            "examples/force_teacher/semantic_phase_diagnostic.py",
            "outputs/b601_stage10/semantic_execution/field/test_passive_contact.py",
            "outputs/b601_stage10/semantic_execution/field/passive_contact.py",
            "tests/force_control/test_stage9b_probe.py",
            "tests/force_rl/test_frozen_proposal_limit.py",
            "tests/force_rl/test_stage10.py",
            "tests/force_control/test_semantic_release.py",
            "tests/force_control/test_stage8_portable.py",
            "tests/force_control/test_stage8_handover.py",
            "tests/policies/pi0_pi05/test_stage_binding_guard.py",
            "tests/policies/pi0_pi05/test_stage8_binding.py",
        ]
    )
    checks = {}
    archive = folder / "source_bytes.zip"
    with ZipFile(archive, "x", compression=ZIP_STORED) as zf:
        for name in sorted(names):
            obj = (REPO / name).read_bytes()
            checks[name] = hashlib.sha256(obj).hexdigest()
            zf.writestr(name, obj)
    manifest = {"archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "files_sha256": checks}
    (folder / "working_bytes.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Archived {len(names)} local inputs")


if __name__ == "__main__":
    main()
