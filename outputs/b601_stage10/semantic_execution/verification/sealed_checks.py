"""Rebuild and run the normal disconnected entry points using a sealed copy of this checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FIELD = Path("outputs/b601_stage10/semantic_execution/field")
TESTS = [
    "tests/force_control/test_stage9b_probe.py",
    "field_tests/test_passive_contact.py",
    "tests/force_rl/test_frozen_proposal_limit.py",
    "tests/force_rl/test_stage10.py",
    "tests/force_control/test_semantic_release.py",
    "tests/force_control/test_stage8_handover.py",
    "tests/force_control/test_stage8_portable.py",
    "tests/policies/pi0_pi05/test_stage_binding_guard.py",
    "tests/policies/pi0_pi05/test_stage8_binding.py",
]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def capture(bundle):
    """Archive all local Python imports plus the settings and fixtures required by the normal CLI."""
    paths = set()
    for area in ("src/lerobot", "examples/force_teacher", "examples/force_student", "tests"):
        for path in (ROOT / area).rglob("*"):
            if (
                path.is_file()
                and path.suffix.lower() in {".py", ".json", ".yaml", ".yml", ".toml"}
                and "__pycache__" not in path.parts
            ):
                paths.add(path.relative_to(ROOT))
    paths.update(p.relative_to(ROOT) for p in ROOT.glob("b601*.json"))
    paths.update(
        map(
            Path,
            [
                "conftest.py",
                "pyproject.toml",
                "uv.lock",
                FIELD / "passive_contact.py",
                FIELD / "test_passive_contact.py",
            ],
        )
    )
    bundle.mkdir(parents=True, exist_ok=True)
    checks = {}
    with ZipFile(bundle / "source_bytes.zip", "x", compression=ZIP_STORED) as archive:
        for path in sorted(paths):
            data = (ROOT / path).read_bytes()
            archive.writestr(path.as_posix(), data)
            checks[path.as_posix()] = hashlib.sha256(data).hexdigest()
    receipt = {
        "scope": "Local Python code, resources and tests; historical model and data inputs read from the original outputs tree.",
        "archive_sha256": sha(bundle / "source_bytes.zip"),
        "files_sha256": checks,
    }
    (bundle / "working_bytes.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Sealed {len(checks)} files: {receipt['archive_sha256']}")


def run(bundle):
    """Use the project's exact interpreter, snapshot imports and existing on-disk data and model files."""
    receipt = json.loads((bundle / "working_bytes.json").read_bytes())
    if sha(bundle / "source_bytes.zip") != receipt["archive_sha256"]:
        raise ValueError("Sealed source archive changed")
    checkout = Path(tempfile.mkdtemp(prefix="b601-accept-" + receipt["archive_sha256"][:9] + "-"))
    with ZipFile(bundle / "source_bytes.zip") as archive:
        for name, expected in receipt["files_sha256"].items():
            rel = Path(name)
            path = checkout / "field_tests" / rel.name if rel.parent == FIELD else checkout / rel
            data = archive.read(name)
            if not path.resolve().is_relative_to(checkout) or hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected archive member {name}")
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
    import _winapi

    _winapi.CreateJunction(str(ROOT / "outputs"), str(checkout / "outputs"))
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(str, (checkout, checkout / "src"))),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    print(f"Control-free replay checkout {checkout}", flush=True)
    dev = str(bundle / "development_check")
    sem = "examples/force_teacher/first_round_semantics.py"
    historical = ROOT / "outputs/force_rl/rl_frontier_20261110/live02/9dbff02c6430487b8b2f086d1bd7d582/run/rl"
    existing = json.loads((HERE.parent / "frozen_admission/bc_check.json").read_bytes())
    trial = bundle / "bc_trial.json"
    trial.write_text(json.dumps(existing["temporary_trial"], indent=2), encoding="utf-8")
    forbidden = bundle / "unopened_device_run"
    if forbidden.exists():
        raise FileExistsError(forbidden)
    commands = {
        "imports": [
            "-c",
            "from pathlib import Path; import lerobot, lerobot.force_student.portable_feedback as p; assert Path(lerobot.__file__).resolve().is_relative_to(Path.cwd()) and Path(p.__file__).resolve().is_relative_to(Path.cwd()); print(p.__file__)",
        ],
        "freeze": [sem, "--freeze", "--out", dev],
        "lifecycle": [
            "-X",
            "faulthandler",
            "-u",
            sem,
            "--execution-check",
            "--device",
            "cpu",
            "--out",
            str(bundle / "lifecycle"),
        ],
        "development": [
            "-X",
            "faulthandler",
            "-u",
            sem,
            "--check",
            "--include-stage-guard",
            "--device",
            "cpu",
            "--out",
            dev,
        ],
        "release": ["examples/force_teacher/replay_semantic_release.py", "--out", str(bundle / "release")],
        "bc": [
            "examples/force_student/stage10_cerebellum.py",
            "--check",
            "--method",
            "bc",
            "--settings",
            str(HERE.parent / "field/active_draft/owner_settings.json"),
            "--trial",
            str(trial),
            "--config",
            str(historical / "config.json"),
            "--bc",
            str(historical / "bc.pt"),
            "--output",
            str(forbidden),
        ],
        "pytest": ["-m", "pytest", "-q", *TESTS, f"--junitxml={bundle / 'targeted.xml'}"],
    }
    shell_receipts = []
    for name, argv in commands.items():
        # The model-tower runs and pytest execute serially on CPU. These CLIs never request a transport.
        process = subprocess.run(
            [sys.executable, *argv], cwd=checkout, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        text = process.stdout.decode("utf-8", errors="replace")
        (bundle / f"{name}.log").write_text(text, encoding="utf-8")
        shell_receipts.append({"name": name, "argv": [sys.executable, *argv], "exit": process.returncode})
        (bundle / "commands.json").write_text(
            json.dumps(
                {
                    "cwd": str(checkout),
                    "output_data_root": str(ROOT / "outputs"),
                    "pythonpath": env["PYTHONPATH"],
                    "commands": shell_receipts,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(name, process.returncode, flush=True)
        if process.returncode:
            print(text[-3000:], flush=True)
            raise SystemExit(process.returncode)
        if name == "bc":
            checked = json.loads(text)
            if (
                forbidden.exists()
                or checked["learner_enabled"] is not False
                or checked["bc_sha256"] != existing["preflight"]["bc_sha256"]
            ):
                raise RuntimeError("Disconnected frozen check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["capture", "run"])
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    (capture if args.action == "capture" else run)(args.bundle.resolve())
