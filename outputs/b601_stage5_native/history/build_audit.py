"""Rebuild the stage-five historical audit from immutable logs and optional read-only SSH probes."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
STAGE = PROJECT / "outputs/b601_algorithm_stage3/arm/all_history_rel"
BASE_DIGEST = "8229fd9a7c3c2aafc1e223567b61b5fe3e25eef873bb4233928dbee4bd836303"


def read_json(path):
    """Read a UTF-8 JSON receipt, with or without a BOM."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_hash(path):
    """Fingerprint the exact stored file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path, delimiter=","):
    """Read ordered samples and job receipts without changing the input."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def refresh_evidence(host):
    """Run the two read-only CPU probes and fetch the Slurm accounting records."""
    probe = (HERE / "inspect_remote_history.py").read_bytes()
    command = (
        "env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 "
        "OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 "
        "~/work/force-vla/runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python - "
    )
    for arm in ("blind", "history"):
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", host, command + arm],
            input=probe,
            stdout=subprocess.PIPE,
            check=True,
        )
        report = json.loads(result.stdout)
        assert report["experiment"] == arm and report["parameters"]
        (HERE / f"{arm}_parameter_evidence.json").write_bytes(result.stdout)
    result = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            host,
            "sacct -X -j 1890302,1891349 -o JobIDRaw,State,Partition,NodeList,Elapsed,SubmitLine%170 -P",
        ],
        stdout=subprocess.PIPE,
        check=True,
    )
    (HERE / "slurm_jobs.psv").write_bytes(result.stdout)


def draw_stats(draws, frames):
    """Count repeated origins, tail windows and slots with a real demonstration target."""
    assert all(uid in frames and 0 <= frame < frames[uid] for uid, frame in draws)
    counts = Counter(draws)
    return {
        "samples_seen": len(draws),
        "unique_windows": len(counts),
        "repeated_exposures": len(draws) - len(counts),
        "unique_window_frequency": dict(sorted(Counter(counts.values()).items())),
        "windows_with_tail_padding": sum(frame + 50 > frames[uid] for uid, frame in draws),
        "valid_slots": sum(min(50, frames[uid] - frame) for uid, frame in draws),
        "draws_per_run": dict(sorted(Counter(uid for uid, _ in draws).items())),
    }


def module_group(name):
    """Map a registered parameter name to the reported disjoint subsystem."""
    if ".vision_tower." in name:
        return "vision_encoder"
    if ".paligemma." in name:
        return "vlm_except_vision_encoder"
    if ".gemma_expert." in name:
        return "action_expert"
    if name.startswith("history_encoder."):
        return "history_encoder"
    return name.split(".")[1]


def parameter_rows(experiment, raw):
    """Distinguish optimizer membership, freezing, initial archives and proven changes."""
    for p in raw["parameters"]:
        if "changed_elements" in p:
            status = "changed" if p["changed_elements"] else "same"
        elif "archived_setup_sha256" in p:
            status = "frozen; source encoder matches archived setup"
        else:
            status = "frozen; no full final tensor archive"
        yield {
            "experiment": experiment,
            "module": module_group(p["name"]),
            "name": p["name"],
            "shape": "x".join(str(x) for x in p["shape"]),
            "numel": p["numel"],
            "requires_grad": int(p["requires_grad"]),
            "optimizer_group": p["optimizer_group"],
            "final_optimizer_moment_step": p["moment_step"],
            "comparison": status,
            "changed_elements": p.get("changed_elements"),
            "max_abs_change": p.get("max_abs_change"),
            "initial_sha256": p.get("initial_sha256"),
            "final_sha256": p.get("final_sha256"),
            "setup_sha256": p.get("archived_setup_sha256"),
            "dtype": None,
            "has_gradient_at_probe": None,
        }


def native_rows(folder):
    """Convert the actual CUDA probe's zero-update attestations into the same per-tensor table."""
    assert read_json(folder / "pair.json")["passed"]
    for arm in ("A6", "A7"):
        results = read_json(folder / f"{arm}.json")
        assert results["all_parameter_hashes_equal"] and results["gradients_cleared"]
        assert all(len(m["lr"]) == 1 for m in results["microbatches"])
        before = read_json(folder / f"{arm}_parameter_hashes_before.json")
        after = read_json(folder / f"{arm}_parameter_hashes_after.json")
        info = read_json(folder / f"{arm}_parameters.json")
        assert before == after and info.keys() == before.keys()
        for name, p in info.items():
            yield {
                "experiment": arm,
                "module": module_group(name),
                "name": name,
                "shape": "x".join(str(x) for x in p["shape"]),
                "numel": math.prod(p["shape"]),
                "requires_grad": int(p["requires_grad"]),
                "optimizer_group": 0 if p["in_optimizer"] else None,
                "final_optimizer_moment_step": None,
                "comparison": "same; H100 zero updates",
                "changed_elements": 0,
                "max_abs_change": 0,
                "initial_sha256": before[name],
                "final_sha256": after[name],
                "setup_sha256": None,
                "dtype": p["dtype"],
                "has_gradient_at_probe": int(p["has_grad"]),
            }


def build(runs, index, native_dir=None):
    """Reconcile the split, updates, sample order, loss and optimizer evidence before export."""
    archive_blind = runs / "pi0-b601-no-tactile-20261201"
    curriculum = runs / "pi0-b601-release-sampling-20261201"
    jobs = {r["JobIDRaw"]: r for r in csv_rows(HERE / "slurm_jobs.psv", "|")}
    probe = {k: read_json(HERE / f"{k}_parameter_evidence.json") for k in ["blind", "history"]}
    blind = read_json(archive_blind / "training.json")
    history = read_json(STAGE / "receipt.json")
    assert probe["blind"]["base_model_sha256"] == BASE_DIGEST
    assert all(
        x["files_sha256"]["code/examples/force_teacher/teacher_pilot_index.json"] == file_hash(index)
        for x in probe.values()
    )
    entries = read_json(index)["episodes"]
    train_runs = set(history["train_runs"])
    held_runs = set(history["held_runs"])
    frames = {r["run_uid"]: r["frames"] for r in entries if r["run_uid"] in train_runs}
    assert set(frames) == train_runs == set(blind["training_release_runs"])
    assert len(train_runs) == 8 and len(held_runs) == 2 and not train_runs & held_runs
    assert file_hash(STAGE / "draws.csv") == history["draws_sha256"]
    assert file_hash(curriculum / "sampling.csv") == blind["schedule_sha"]
    assert (
        file_hash(PROJECT / "examples/force_teacher/train_b601_arm_plan.py")
        == probe["history"]["files_sha256"]["runs/b601-algorithm-stage3-arm/train_b601_arm_plan.py"]
    )
    for archive, rec, root_key, files in [
        (
            archive_blind,
            probe["blind"],
            "runs/pi0-b601-no-tactile-20261201",
            [
                "no_tactile_training.csv",
                "training.json",
                "no_tactile_heads.safetensors",
                "train_no_tactile.py",
            ],
        ),
        (
            STAGE,
            probe["history"],
            "runs/b601-algorithm-stage3-arm/all_history_rel",
            [
                "training.csv",
                "receipt.json",
                "weights.safetensors",
                "draws.csv",
                "history_encoder.safetensors",
            ],
        ),
    ]:
        for filename in files:
            assert file_hash(archive / filename) == rec["files_sha256"][root_key + "/" + filename]
    blind_log = csv_rows(archive_blind / "no_tactile_training.csv")
    selection = [x for x in csv_rows(curriculum / "sampling.csv") if x["arm"] == "new"]
    reference = csv_rows(curriculum / "new_training.csv")
    for i, (row, s, ref) in enumerate(zip(blind_log, selection, reference, strict=True), start=1):
        assert int(row["step"]) == i and row["lr"] == ref["lr"]
        assert all(
            row[k] == s[k] == ref[k]
            for k in ("run_uid", "frame", "draw", "valid_steps", "hold_steps", "crosses_release")
        )
    blind_draws = [(r["run_uid"], int(r["frame"])) for r in blind_log]
    hist_log = csv_rows(STAGE / "training.csv")
    hist_draw = csv_rows(STAGE / "draws.csv")
    actual = [(r["uid"], int(r["frame"])) for r in hist_draw]
    pool = [(uid, t) for uid, n in frames.items() for t in range(0, n, 25)]
    rng = np.random.default_rng(41821)
    first_two_permutations = list(rng.permutation(len(pool))) + list(rng.permutation(len(pool)))
    assert actual == [pool[i] for i in first_two_permutations[:512]]
    assert [int(x["step"]) for x in hist_log] == list(range(1, 257))
    assert [int(x["step"]) for x in hist_draw] == [i for i in range(1, 257) for _ in range(2)]
    assert len(blind_log) == 512 and all(float(x["shape_loss"]) == 0 for x in hist_log)
    for exp, log in (("blind", blind_log), ("history", hist_log)):
        discrepancy = max(abs(float(x["loss"]) - float(x["motion_loss"]) - float(x["mode_bce"])) for x in log)
        assert discrepancy < 1e-5, (exp, discrepancy)
    params = [p for arm in ("blind", "history") for p in parameter_rows(arm, probe[arm])]
    if native_dir is not None:
        params.extend(native_rows(native_dir))
    with (PROJECT / "TRAINABLE_PARAMETERS.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(params[0]))
        w.writeheader()
        w.writerows(params)
    training = {}
    for arm, rec, draws, job, batch, log in (
        ("blind", blind, blind_draws, blind["job"], 1, blind_log),
        ("history", history, actual, history["job"], 2, hist_log),
    ):
        current = [x for x in params if x["experiment"] == arm]
        assert all(x["comparison"] == "changed" for x in current if x["requires_grad"])
        stable = jobs[job]
        assert stable["State"] == "COMPLETED"
        training[arm] = dict(
            slurm=stable,
            device=rec.get("device", rec.get("gpu")),
            job_reported_torch=rec.get("torch"),
            archived_interpreter_torch_on_cpu_replay=probe[arm]["torch"],
            source=probe[arm]["package_source"],
            code_data_environment_index_commit="3f1330c88a65cf43c1722e98494014bc47df8b7a",
            source_version_evidence=f"outputs/b601_stage5_native/history/{arm}_parameter_evidence.json#/files_sha256",
            operator="custom PyTorch update loop",
            optimizer_updates=len(log),
            microbatch_steps=len(log),
            microbatch_size=batch,
            accumulation=1,
            **draw_stats(draws, frames),
            observation=["front RGB", "wrist RGB", "verbatim task", "7 measured joint angles"]
            + ([] if arm == "blind" else ["current bilateral force", "causal 1.5 s native force history"]),
            action_target="50 successful 7-axis targets in degrees; seven-dimensional flow supervision",
            loss="mean over examples of valid-slot mean of seven-axis mean flow error + valid-slot mean hold-mode BCE",
            action_encoding=(
                "absolute all seven, train-only per-axis mean and std"
                if arm == "blind"
                else "six target-minus-source angles / absolute training std; gripper centered on train mean / train std"
            ),
            optimizer_state_evidence=probe[arm]["optimizer_evidence"],
            optimizer_group_at_audit=probe[arm]["optimizer_group"],
            clip_grad_norm=1.0,
            optimizer_group_tensor_count=sum(x["optimizer_group"] is not None for x in current),
            optimizer_group_numel=sum(x["numel"] for x in current if x["optimizer_group"] is not None),
            trainable_tensors=sum(x["requires_grad"] for x in current),
            trainable_numel=sum(x["numel"] for x in current if x["requires_grad"]),
            changed_trainable_tensors=sum(x["comparison"] == "changed" for x in current),
            lr_schedule=(
                {
                    "type": "cosine_decay_with_warmup",
                    "configured_warmup": 1000,
                    "configured_decay": 30000,
                    "effective_warmup": 17,
                    "effective_decay": 512,
                    "logged_first": float(log[0]["lr"]),
                    "logged_last": float(log[-1]["lr"]),
                    "logged_peak": max(float(x["lr"]) for x in log),
                    "final_state": probe[arm]["scheduler_final_state"],
                }
                if arm == "blind"
                else {"type": "constant", "lr": 4e-5, "scheduler_calls": 0}
            ),
            sampling=(
                {
                    "seed": 20261201,
                    "episode_sampler_seed": 42,
                    "recipe": "release-focused precomputed new schedule",
                    "draw_type_counts": dict(Counter(x["draw"] for x in log)),
                    "sha256": blind["schedule_sha"],
                }
                if arm == "blind"
                else {
                    "seed": 41821,
                    "stride": 25,
                    "candidate_windows": len(pool),
                    "recipe": "concatenate shuffled permutations; replay matched every (run, frame) in order",
                    "sha256": history["draws_sha256"],
                }
            ),
            base_initialization_seed=42,
            per_update_rng=("42 + 199 * step, step=1..512" if arm == "blind" else "4200 + zero_based_step"),
            inference=(
                {"seed": 417, "full_recording_mode_steps": 1, "selected_frame_inference_steps": 10}
                if arm == "blind"
                else {
                    "comparison_steps": [2, 10],
                    "runtime_selected": 2,
                    "fixed_noise_seed": 417,
                    "history_sensitivity_seeds": [417, 13, 1403],
                }
            ),
            processor_path_used_for_labels_and_images="runs/pi0-b601-tactile-20261127-7a21/training-v2/checkpoints/000016/pretrained_model",
            initialization_head_signature=probe[arm]["initial_head_signature"],
            restore=(
                {
                    "delta": "runs/pi0-b601-no-tactile-20261201/no_tactile_heads.safetensors",
                    "tensor_signature": blind["head_signature"],
                }
                if arm == "blind"
                else {
                    "delta": "runs/b601-algorithm-stage3-arm/all_history_rel/weights.safetensors",
                    "tensor_signature": history["weights_sha256"],
                    "history_encoder_file": "history_encoder.safetensors",
                    "history_encoder_pretraining_updates": history["history_pretraining_updates"],
                    "history_encoder_signature": history["history_encoder_sha"],
                    "shape_auxiliary_weight": history["shape_weight"],
                }
            ),
            entrypoint_argv=(
                ["train_no_tactile.py"]
                if arm == "blind"
                else [
                    "train_b601_arm_plan.py",
                    "--selection",
                    "selection.json",
                    "--output",
                    "all_history_rel",
                    "--scope",
                    "expert",
                    "--history-b",
                    "--updates",
                    "256",
                    "--async-origins",
                    "origins.json",
                    "--relative",
                ]
            ),
            historical_receipt=rec,
            inherited_policy_config=probe[arm]["inherited_policy_config"],
        )
    result = {
        "scope": "Historical reconstruction. Current-pass optimizer updates: zero.",
        "project_root_remote": "~/work/force-vla",
        "interpreter": "runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python",
        "base": {"path": "pretrained/pi0_base/model.safetensors", "sha256": BASE_DIGEST},
        "data": {
            "index_sha256": file_hash(index),
            "train_runs": frames,
            "development_runs": {e["run_uid"]: e["frames"] for e in entries if e["run_uid"] in held_runs},
        },
        "history": training,
    }
    (PROJECT / "CURRENT_TRAINING_CONFIG.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    return training


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--runs", type=Path, default=Path.home() / "work/force-vla/runs")
    cli.add_argument(
        "--index",
        type=Path,
        default=Path.home()
        / ".codex/worktrees/force-vla-training-sync/lerobot-force-vla/examples/force_teacher/teacher_pilot_index.json",
    )
    cli.add_argument(
        "--refresh-from",
        metavar="SSH_HOST",
        help="Repeat the CPU read-only checks against that server first.",
    )
    cli.add_argument(
        "--native-dir",
        type=Path,
        help="Directory containing a passing pair.json and matching A6/A7 GPU receipts.",
    )
    args = cli.parse_args()
    if args.refresh_from:
        refresh_evidence(args.refresh_from)
    if args.native_dir is None:
        candidates = [
            path.parent
            for path in HERE.parent.rglob("pair.json")
            if read_json(path).get("passed") and (path.parent / "A7_parameters.json").is_file()
        ]
        if len(candidates) > 1:
            cli.error("Multiple passing A6/A7 pairs found; select one with --native-dir")
        if candidates:
            args.native_dir = candidates[0]
    results = build(args.runs, args.index, args.native_dir)
    for name, entry in results.items():
        print(
            name,
            {
                k: entry[k]
                for k in (
                    "samples_seen",
                    "unique_windows",
                    "windows_with_tail_padding",
                    "valid_slots",
                    "optimizer_updates",
                    "trainable_tensors",
                    "changed_trainable_tensors",
                    "trainable_numel",
                )
            },
        )
