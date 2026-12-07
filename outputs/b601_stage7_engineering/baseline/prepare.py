"""Validate the frozen comparison locally; optionally stage the job on cluster-login without submitting it."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
S6 = PROJECT / "outputs/b601_stage6"
SAMPLES = S6 / "sampling"
REMOTE = "/cluster/home/USER/runs/force-vla/b601-stage7-engineering-20261202/baseline"
PREVIOUS = "/cluster/home/USER/runs/force-vla/b601-stage6-20261202"


def read_json(path):
    """Read UTF-8 receipts, including older Windows outputs with a BOM."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    """Return a streaming SHA-256 digest of an artifact."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit():
    """Match every historical batch to the frozen uniform schedule and validate input identities."""
    protocol = read_json(SAMPLES / "protocol.json")
    for refs in (
        protocol["selection"]["selection_inputs_sha256"],
        protocol["evaluation"]["reference_file_sha256"],
    ):
        for name, expected in refs.items():
            assert sha(PROJECT / name) == expected, name
    schedule = {}
    for arm, expected in protocol["frozen_schedules_sha256"].items():
        path = SAMPLES / f"{arm}.csv"
        assert sha(path) == expected
        with path.open(encoding="utf-8", newline="") as stream:
            schedule[arm] = list(csv.DictReader(stream))
        assert len(schedule[arm]) == 1000
        assert [(int(r["optimizer_update"]), int(r["batch_index"])) for r in schedule[arm]] == [
            (u, p) for u in range(501, 1001) for p in (0, 1)
        ]
    uniform = S6 / "training/extend"
    log = [
        json.loads(line)
        for line in (uniform / "diagnostics/training_from_500.jsonl").read_text().splitlines()
    ]
    assert [r["step"] for r in log] == list(range(501, 1001))
    assert all(r["lr"] == protocol["common_training"]["lr_constant"] for r in log)
    assert [item for r in log for item in r["windows"]] == [
        [r["run_uid"], int(r["frame"])] for r in schedule["uniform"]
    ]
    assert [r["run_uid"] for r in schedule["uniform"]] == [r["run_uid"] for r in schedule["balanced"]]
    restored = read_json(uniform / "diagnostics/initial.json")
    assert restored["initial_parameter_sha"] == protocol["parent"]["parameter_sha256"]
    state = uniform / "checkpoints/001000/training_state"
    assert read_json(state / "teacher_budget.json") == {
        "micro_batch_steps": 1000,
        "optimizer_updates": 1000,
        "samples_seen": 2000,
    }
    assert read_json(state / "scheduler_state.json")["last_epoch"] == 1000
    historical = read_json(S6 / "job/extend_checkpoints.json")
    assert historical["optimizer"]["all_tensor_steps"] == 1000
    assert historical["observed_extension"]["updates"] == 500
    return {
        "protocol_sha256": sha(SAMPLES / "protocol.json"),
        "source_parent_state": protocol["parent"],
        "frozen_schedule_sha256": protocol["frozen_schedules_sha256"],
        "tested_uniform_updates": len(log),
        "matched_recording_positions": len(schedule["uniform"]),
        "uniform_weight_sha256": historical["files_relative_to_checkpoint"][
            "pretrained_model/model.safetensors"
        ]["sha256"],
        "uniform_state_audit_sha256": sha(S6 / "job/extend_checkpoints.json"),
        "local_teacher_roots_read_only": str(Path.home() / "work/force-vla/data/b601_demos"),
        "cluster_inputs_read_only": {
            "teacher": "/cluster/home/USER/datasets/force-vla/b601_demos",
            "parent_checkpoint": PREVIOUS.replace("stage6-", "stage5-paired500-")
            + "/training/A6/checkpoints/000500",
            "uniform_checkpoint": PREVIOUS + "/training/extend/checkpoints/001000",
            "trainer_source": PREVIOUS + "/source/src",
            "inference_source": PREVIOUS.replace("stage6-", "stage5-native-") + "/training-source/src",
        },
        "cluster_stage7_output": REMOTE,
    }


def stage():
    """Stage only run-specific files and verify original training sources read-only."""
    files = {
        name: HERE / name
        for name in (
            "train_balanced.py",
            "evaluate.py",
            "checkpoint.py",
            "matched_eval.py",
            "closure.sbatch",
            "inference.sbatch",
            "submit.sh",
        )
    }
    files.update(
        {
            f"frozen/{name}": SAMPLES / name
            for name in ("freeze.py", "balanced.csv", "uniform.csv", "protocol.json")
        }
    )
    files["frozen/extend_checkpoints.json"] = S6 / "job/extend_checkpoints.json"
    hashes = [f"{sha(path)}  {name}" for name, path in files.items()]
    frozen_sources = S6 / "job/train.inputs"
    include = (
        "train/stage6_observer.py",
        "train/paired_noise.npy",
        "train/paired_protocol.json",
        "source/src/lerobot/scripts/lerobot_train.py",
        "source/src/lerobot/datasets/teacher_action_view.py",
    )
    for line in frozen_sources.read_text().splitlines():
        digest, name = line.split()
        if name in include:
            hashes.append(f"{digest}  {PREVIOUS}/{name}")
    for name in ("multinoise/probe.py", "multinoise/noise_bank.npz", "multinoise/noise_bank.json"):
        hashes.append(f"{sha(S6 / name)}  {PREVIOUS}/{name}")
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        for name, path in files.items():
            archive.add(path, arcname=name)
        manifest = ("\n".join(hashes) + "\n").encode("ascii")
        entry = tarfile.TarInfo("inputs.sha256")
        entry.size = len(manifest)
        archive.addfile(entry, io.BytesIO(manifest))
    command = (
        f"set -eu; mkdir -p {REMOTE}; cd {REMOTE}; "
        "exec 9>allocation.lock; flock -n 9; "
        'if test -s jobids.txt; then jobs=$(squeue --noheader --format="%i" -u "$(id -un)"); '
        'for id in $(cat jobids.txt); do ! grep -Fxq "$id" <<< "$jobs" || exit 3; done; fi; '
        "tar -xzf -; sha256sum --check inputs.sha256; bash -n closure.sbatch; bash -n inference.sbatch; bash -n submit.sh"
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", "cluster-login", command], input=payload.getvalue(), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="store_true")
    args = parser.parse_args()
    result = audit()
    if args.stage:
        stage()
    (HERE / "input_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=True))
