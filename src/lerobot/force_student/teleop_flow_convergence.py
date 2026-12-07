"""Run the paired D-group convergence experiment on the archived logs only."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from .contact_ablation import datasets
from .teleop_flow_convergence_audit import audit_run
from .teleop_flow_convergence_metrics import score_epoch, with_prediction, write_convergence_report
from .teleop_flow_convergence_state import ConvergenceState
from .teleop_flow_experiment import (
    fingerprint,
    job_key,
    jobs_for,
    partition,
    prediction_data,
    read_json,
    verify_files,
    write_json,
)
from .teleop_flow_model import FlowGRU, checkpoint_identity, flow_loss
from .train_teleop import normalization, sha, tensors

BRANCHES = {"shared": (60, 0.001), "constant": (180, 0.001), "reduced": (180, 0.0003)}
ORDER_SEED = 20261119


def save_tensor(path, value):
    """Publish the tensor archive before marking its epoch complete."""
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def save_arrays(path, **arrays):
    """Publish NumPy columns without leaving a partially written archive."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez(file, **arrays)
    tmp.replace(path)


def verified_path(root, record, key):
    """Resolve an artifact path and verify its saved digest."""
    path = root / record[key]
    if sha(path) != record[key + "_sha256"]:
        raise ValueError(f"Changed {key}: {path}")
    return path


def freeze_protocol(prepared, archive, root, jobs, order):
    """Bind the experiment to the original artifacts and current executable sources."""
    old_protocol = read_json(archive / "protocol.json")
    old_report = read_json(archive / "report.json")
    if not old_report["complete"]:
        raise ValueError("Prior flow experiment is incomplete")
    for path, digest in old_protocol["fingerprints"].items():
        if sha(Path(path)) != digest:
            raise ValueError(f"Prior experiment input changed: {path}")
    inputs = {Path(p) for p in old_protocol["fingerprints"]}
    inputs.update((archive / "protocol.json", archive / "report.json", prepared / "manifest.json"))
    records = {}
    for record in old_report["records"]:
        if record["seed"] not in (43, 44) or (record["arm"], record["method"]) == ("A", "flow"):
            continue
        checkpoint = archive / record["checkpoint"]
        if sha(checkpoint) != record["sha256"]:
            raise ValueError(f"Changed checkpoint: {checkpoint}")
        predictions = archive / record["predictions"]
        if sha(predictions) != record["prediction_sha256"]:
            raise ValueError(f"Changed archived predictions: {predictions}")
        inputs.update((checkpoint, predictions))
        records[job_key(record), record["method"]] = record
    package = Path(__file__).parent
    inputs.update(package.glob("teleop_flow_convergence*.py"))
    inputs.add(package.parent / "force_control/capture_annotations.py")
    evidence = {str(path.resolve()): fingerprint(path) for path in sorted(inputs)}
    protocol = {
        "jobs": jobs,
        "branch_order": order,
        "branches": {name: {"last_epoch": end, "learning_rate": lr} for name, (end, lr) in BRANCHES.items()},
        "order_seed": ORDER_SEED,
        "epochs_for_comparison": [60, 120, 180],
        "recovery_interval": 10,
        "diagnostic": "256 evenly spaced training rows per phase; fixed standard normal and uniform times",
        "diagnostic_rng_seed": ORDER_SEED,
        "prediction": "CPU FP32 zero start 8 steps, MSE field loss on fixed train diagnostic",
        "precision": "FP32 TF32 off, deterministic cuDNN",
        "prepared": str(prepared.resolve()),
        "archive": str(archive.resolve()),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(),
        "evidence": evidence,
    }
    path = root / "protocol.json"
    if path.exists():
        if read_json(path) != protocol:
            raise ValueError("The existing result directory belongs to a different protocol")
    else:
        write_json(path, protocol)
    return evidence, records


class EpochEvaluation:
    """Hold identical CPU inputs and a fixed loss probe for every epoch of a pair."""

    def __init__(self, root, entries, rows, norm):
        """Cache normalized inputs and bind predictions to immutable raw row provenance."""
        self.model = FlowGRU().eval()
        self.norm = norm
        self.inputs = {}
        self.metadata = {}
        self.artifacts = {}
        for split, subset in entries.items():
            x, y = tensors(subset, norm, "cpu")
            self.inputs[split] = x
            labels = np.concatenate([entry["y"] for entry in subset])
            data = prediction_data(labels, subset, rows)
            self.metadata[split] = data
            path = root / f"{split}_rows.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as old:
                    if set(old.files) != data.keys() or any(
                        not np.array_equal(old[key], values) for key, values in data.items()
                    ):
                        raise ValueError(f"Existing row metadata differs: {path}")
            else:
                save_arrays(path, **data)
            self.artifacts[f"{split}_rows"] = path
            if split == "train":
                self.diagnostic = self.fixed_probe(root, x, y, data["groups"])
        self.digests = {f"{key}_sha256": sha(path) for key, path in self.artifacts.items()}

    @staticmethod
    def fixed_probe(root, x, y, groups):
        """Freeze a phase-balanced, read-only diagnostic independent of training RNGs."""
        pools = [np.flatnonzero(groups == stage) for stage in range(4)]
        index = np.concatenate([pool[np.linspace(0, len(pool) - 1, 256, dtype=int)] for pool in pools])
        generator = torch.Generator(device="cpu").manual_seed(ORDER_SEED)
        noise = torch.randn(len(index), generator=generator)
        times = torch.rand(len(index), generator=generator)
        path = root / "fixed_probe.npz"
        arrays = {"index": index, "noise": noise.numpy(), "flow_time": times.numpy()}
        if path.exists():
            with np.load(path, allow_pickle=False) as old:
                if any(not np.array_equal(old[key], value) for key, value in arrays.items()):
                    raise ValueError(f"Fixed diagnostic changed: {path}")
        else:
            save_arrays(path, **arrays)
        return x[index], y[index], noise, times

    @torch.inference_mode()
    def measure(self, model):
        """Convert normalized model output to degree offsets and score real submitted targets."""
        self.model.load_state_dict(model.state_dict())
        predictions = {}
        for split, x in self.inputs.items():
            # Match the archived CPU evaluation's batch layout for exact epoch-60 checks.
            values = torch.cat([self.model.sample(self.model.encode(batch)) for batch in x.split(512)])
            predictions[split] = (
                values.numpy().astype(np.float64) * self.norm["action_scale"] + self.norm["action_mean"]
            )
            if not np.isfinite(predictions[split]).all():
                raise ValueError("Nonfinite predicted action")
        fixed_loss = float(flow_loss(self.model, *self.diagnostic))
        return predictions, fixed_loss


def verify_epoch_60(state, predictions, archive, record, curves):
    """Require the reproduced baseline to match prior weights, predictions and losses."""
    old = torch.load(archive / record["checkpoint"], map_location="cpu", weights_only=True)
    weights = state.model.state_dict()
    if weights.keys() != old["state_dict"].keys() or any(
        not torch.equal(value.cpu(), old["state_dict"][key]) for key, value in weights.items()
    ):
        raise ValueError(f"Epoch 60 did not exactly reproduce weights: {record['checkpoint']}")
    with np.load(archive / record["predictions"], allow_pickle=False) as pred:
        if not np.array_equal(predictions["held"], pred["prediction"]):
            raise ValueError(f"Epoch 60 did not exactly reproduce held predictions: {record['checkpoint']}")
    if curves != record["curve"]:
        raise ValueError(f"Epoch 60 did not reproduce the training curve: {record['checkpoint']}")


def epoch_record(root, folder, job, branch, state, evaluator, meta, inputs):
    """Save predictions, weights, and the periodic complete recovery snapshot."""
    predictions, fixed_loss = evaluator.measure(state.model)
    record = {
        **job,
        **meta,
        "branch": branch,
        "lr": state.learning_rate,
        "fixed_loss": fixed_loss,
        **evaluator.digests,
        **{key: str(path.relative_to(root)) for key, path in evaluator.artifacts.items()},
        **{
            split: score_epoch(with_prediction(evaluator.metadata[split], pred))
            for split, pred in predictions.items()
        },
    }
    weights = folder / "weights.pt"
    save_tensor(
        weights,
        {
            **checkpoint_identity("D"),
            "normalization": evaluator.norm,
            "job": job,
            "training_episodes": sorted(set(evaluator.metadata["train"]["episode_uid"].tolist())),
            "fingerprints": inputs,
            "state_dict": evaluator.model.state_dict(),
            "epoch": state.epoch,
            "branch": branch,
            "learning_rate": state.learning_rate,
        },
    )
    path = folder / "predictions.npz"
    save_arrays(path, **predictions)
    for key, file in (("weights", weights), ("predictions", path)):
        record[key] = str(file.relative_to(root))
        record[key + "_sha256"] = sha(file)
    record.update(recovery=None, recovery_sha256=None)
    if state.epoch % 10 == 0:
        path = folder / "recovery.pt"
        save_tensor(path, state.snapshot())
        record.update(recovery=str(path.relative_to(root)), recovery_sha256=sha(path))
    return record, predictions


def run_branch(root, job_root, job, branch, state, evaluator, inputs, archive, old):
    """Restore the most recent complete state and verify any replayed partial interval."""
    end, lr = BRANCHES[branch]
    start = 1 if branch == "shared" else 61
    folder = job_root / branch
    records = []
    for epoch in range(start, end + 1):
        marker = folder / f"epoch_{epoch:03d}" / "record.json"
        if not marker.exists():
            break
        records.append(read_json(marker))
    if len(records) == end - start + 1:
        return records
    last = next((r for r in reversed(records) if r["recovery"]), None)
    if last is None and branch != "shared":
        last = read_json(job_root / "shared/epoch_060/record.json")
    if last is not None:
        snapshot = torch.load(verified_path(root, last, "recovery"), map_location="cpu", weights_only=True)
        state.restore(snapshot, learning_rate=lr)
    if not start - 1 <= state.epoch <= end:
        raise ValueError(f"Wrong starting epoch for {branch}: {state.epoch}")
    for epoch in range(state.epoch + 1, end + 1):
        meta = state.train_epoch()
        epoch_folder = folder / f"epoch_{epoch:03d}"
        if epoch < start + len(records):
            old_epoch = records[epoch - start]
            saved = torch.load(
                verified_path(root, old_epoch, "weights"), map_location="cpu", weights_only=True
            )
            if any(meta[k] != old_epoch[k] for k in meta) or any(
                not torch.equal(v.cpu(), saved["state_dict"][k]) for k, v in state.model.state_dict().items()
            ):
                raise ValueError(f"Resumed epoch did not replay exactly: {epoch_folder}")
            continue
        epoch_folder.mkdir(parents=True, exist_ok=True)
        record, predictions = epoch_record(root, epoch_folder, job, branch, state, evaluator, meta, inputs)
        if branch == "shared" and epoch == 60:
            verify_epoch_60(
                state, predictions, archive, old, [r["train_loss"] for r in records] + [meta["train_loss"]]
            )
            record["archived_epoch_60_exact"] = True
        write_json(epoch_folder / "record.json", record)
        records.append(record)
        if epoch % 30 == 0:
            print(f"{job_key(job)} {branch}: {epoch}/{end}", flush=True)
    return records


def run(prepared, archive, root):
    """Train the six pairs, audit the saved artifacts, and publish the report."""
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise ValueError("Use the existing CUDA training environment")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    data, _ = datasets(prepared)
    jobs = [j for j in jobs_for(data) if j["arm"] == "D" and j["seed"] in (43, 44)]
    rng = np.random.default_rng(ORDER_SEED)
    rng.shuffle(jobs)
    order = {job_key(j): rng.permutation(("constant", "reduced")).tolist() for j in jobs}
    evidence, old_records = freeze_protocol(prepared, archive, root, jobs, order)
    inputs = {key: value["sha256"] for key, value in evidence.items()}
    manifest = read_json(prepared / "manifest.json")
    sources = {entry["episode_uid"]: Path(entry["source"]) for entry in manifest["episodes"]}
    rows = {
        uid: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for uid, path in sources.items()
    }
    records = []
    for job in jobs:
        key = job_key(job)
        old = old_records[key, "flow"]
        train, held = partition(data, job)
        norm = normalization(train)
        if old["held"] != job["held"] or old["normalization"] != norm:
            raise ValueError(f"Archive split or normalization differs: {key}")
        job_root = root / key
        job_root.mkdir(exist_ok=True)
        evaluator = EpochEvaluation(job_root, {"train": train, "held": held}, rows, norm)
        state = ConvergenceState(train, norm, job["seed"])
        for branch in ("shared", *order[key]):
            records.extend(run_branch(root, job_root, job, branch, state, evaluator, inputs, archive, old))
        print(f"Finished {key}, {len(records)}/1800 epoch records", flush=True)
    verify_files(evidence)
    write_json(root / "epochs.json", records)

    print("Training complete. Auditing saved checkpoints and predictions.", flush=True)
    audit_run(root, records, archive, sources, prepared=prepared)
    write_convergence_report(root, records, archive)
    verify_files(evidence)
    write_json(
        root / "complete.json", {"complete": True, "epoch_records": len(records), "paired_jobs": len(jobs)}
    )


def main():
    """Start or resume only an explicitly named offline results directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / ".run.lock", timeout=0):
        run(args.prepared, args.archive, args.output)


if __name__ == "__main__":
    main()
