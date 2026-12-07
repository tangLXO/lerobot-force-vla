"""Run and resume the offline scalar flow-matching comparison against archived GRUs."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .contact_ablation import ContactSampler, datasets, details
from .sweep_teleop import SweepGRU, cpu_prediction, shorten
from .teleop_contract import TeleopContract
from .teleop_flow_model import FlowGRU, checkpoint_identity, flow_loss, load_flow_checkpoint
from .train_teleop import normalization, sha, split_plan, tensors

ARMS = ("A", "D")
SEEDS = (42, 43, 44)
EPOCHS = 60
BATCH = 128
ORDER_SEED = 20261117
CONTRACT = TeleopContract("trend7", "measured_offset", history=5)


def read_json(path):
    """Read experiment metadata without platform-dependent text decoding."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    """Atomically publish progress after a complete and verified job."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def fingerprint(path):
    """Record both content and modification time for the source integrity audit."""
    return {"sha256": sha(path), "mtime_ns": path.stat().st_mtime_ns}


def verify_files(evidence):
    """Fail closed on edits to any frozen input."""
    for name, expected in evidence.items():
        if fingerprint(Path(name)) != expected:
            raise ValueError(f"Frozen input changed: {name}")


def jobs_for(data):
    """Pair arms by the original episode fold and initialization seed."""
    return [
        {"arm": arm, "seed": seed, "split": split, "held": held}
        for split, held in split_plan(data[False])[:3]
        for arm in ARMS
        for seed in SEEDS
    ]


def job_key(job):
    """Build a stable filename stem from the archived comparison coordinates."""
    return f"{job['arm']}_{job['split']}_seed{job['seed']}"


def partition(data, job):
    """Preserve the archived row order in both train and held-out tensors."""
    episodes = data[job["arm"] == "D"]
    return (
        shorten([e for e in episodes if e["uid"] not in job["held"]], 5),
        shorten([e for e in episodes if e["uid"] in job["held"]], 5),
    )


def paths_for(root, record):
    """Locate the original baseline weights and predictions."""
    checkpoint = root / record["checkpoint"]
    return checkpoint, checkpoint.with_name(checkpoint.stem + "_predictions.npz")


def archive_inputs(prepared, baseline, output):
    """Create a fresh evidence inventory or reuse the pre-edit snapshot."""
    manifest_path = prepared / "manifest.json"
    report_path = baseline / "report.json"
    archive = read_json(report_path)
    if not archive["complete"]:
        raise ValueError("Incomplete baseline archive")
    records = {job_key(r): r for r in archive["results"] if r["arm"] in ARMS}
    if len(records) != 18:
        raise ValueError("Expected exactly 18 archived regression results")
    manifest = read_json(manifest_path)
    sources = {item["episode_uid"]: Path(item["source"]) for item in manifest["episodes"]}
    inputs = [manifest_path, report_path, baseline / "summary.json", *sources.values()]
    inputs.extend(
        prepared / item["contract"] / (item["episode_uid"] + ".npz") for item in manifest["episodes"]
    )
    for record in records.values():
        inputs.extend(paths_for(baseline, record))
    package = Path(__file__).parent
    inputs.extend(
        package / f"{module}.py"
        for module in ("contact_ablation", "sweep_teleop", "train_teleop", "teleop_contract", "data")
    )
    inputs.append(package.parent / "policies/common/flow_matching.py")
    snapshot_path = output / "input_snapshot.json"
    if snapshot_path.exists():
        snapshot = read_json(snapshot_path)
        if not {str(path.resolve()) for path in inputs} <= snapshot.keys():
            raise ValueError("Input snapshot does not cover the selected experiment")
    else:
        output.mkdir(parents=True, exist_ok=False)
        snapshot = {str(path.resolve()): fingerprint(path) for path in dict.fromkeys(inputs)}
        write_json(snapshot_path, snapshot)
    verify_files(snapshot)
    return records, sources, snapshot


def regression_prediction(baseline, record, job, train, test):
    """Verify original hashes, training identity, and every held-out prediction."""
    path, predictions = paths_for(baseline, record)
    if sha(path) != record["sha256"] or sha(predictions) != record["prediction_sha256"]:
        raise ValueError(f"Baseline artifact digest mismatch: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    norm = checkpoint["normalization"]
    if (
        checkpoint["job"] != job
        or checkpoint["training_episodes"] != [e["uid"] for e in train]
        or record["normalization"] != norm
        or normalization(train) != norm
    ):
        raise ValueError(f"Baseline training identity mismatch: {path}")
    model = SweepGRU(128, 2).eval()
    model.load_state_dict(checkpoint["state_dict"])
    prediction, _ = cpu_prediction(model, test, norm)
    with np.load(predictions, allow_pickle=False) as saved:
        if not all(np.array_equal(saved[k], v) for k, v in details(prediction, test).items()):
            raise ValueError(f"Baseline predictions no longer match exactly: {path}")
    return model, norm, prediction


def fit_flow(train, norm, job):
    """Train with the archived sampler and independent noise and flow-time streams."""
    seed = job["seed"]
    torch.manual_seed(seed)
    model = FlowGRU()
    torch.manual_seed(seed)
    reference = SweepGRU(128, 2)
    if not all(
        torch.equal(a, b) for a, b in zip(model.gru.parameters(), reference.gru.parameters(), strict=True)
    ):
        raise ValueError("Flow and regression encoders have different initial weights")
    model.cuda().train()
    x, y = tensors(train, norm, "cuda")
    groups = np.concatenate([e["groups"] for e in train])
    pools = [np.flatnonzero(groups == i) for i in range(4)]
    rng = np.random.default_rng(seed + 1000)
    noise_rng = torch.Generator(device="cuda").manual_seed(seed + 2000)
    time_rng = torch.Generator(device="cuda").manual_seed(seed + 3000)
    sampler = ContactSampler(train, seed) if job["arm"] == "D" else None
    adam = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    batches = (len(y) + BATCH - 1) // BATCH
    curve = []
    order_hash = hashlib.sha256()
    for _ in range(EPOCHS):
        total = 0.0
        for _ in range(batches):
            indices = np.concatenate([rng.choice(pool, 32, replace=True) for pool in pools])
            rng.shuffle(indices)
            if sampler is not None:
                indices = sampler(indices)
            order_hash.update(indices.astype("<i8", copy=False).tobytes())
            ix = torch.as_tensor(indices, device="cuda")
            noise = torch.randn(BATCH, device="cuda", generator=noise_rng)
            flow_time = torch.rand(BATCH, device="cuda", generator=time_rng)
            adam.zero_grad(set_to_none=True)
            loss = flow_loss(model, x[ix], y[ix], noise, flow_time)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite flow training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            adam.step()
            total += loss.item()
        curve.append(total / batches)
    return model.cpu().eval(), curve, batches, order_hash.hexdigest()


@torch.inference_mode()
def flow_prediction(model, test, norm, steps):
    """Generate one scalar per logged observation window on CPU."""
    x, _ = tensors(test, norm, "cpu")
    pred = torch.cat([model.sample(model.encode(batch), steps=steps) for batch in x.split(512)])
    result = pred.numpy().astype(np.float64) * norm["action_scale"] + norm["action_mean"]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite flow inference")
    return result


def prediction_data(pred, test, raw_rows):
    """Store the candidate and its raw reference provenance alongside the score columns."""
    out = details(pred, test)
    rows = [raw_rows[e["uid"]][int(i)] for e in test for i in e["indices"]]
    keys = {
        "measured_deg": "q_measured_deg",
        "q_prev_sent_deg": "q_prev_sent_deg",
        "q_sent_deg": "q_sent_deg",
        "close_sign": "close_sign",
        "tick_id": "tick_id",
        "decision_anchor_ns": "decision_anchor_ns",
        "force_mean_N": "force_mean_N",
        "force_target_N": "force_target_effective_N",
        "run_uid": "run_uid",
    }
    out.update({name: np.array([r[key] for r in rows]) for name, key in keys.items()})
    out["candidate_deg"] = np.array([CONTRACT.action(r, float(v)) for r, v in zip(rows, pred, strict=True)])
    return out


def run(prepared, baseline, output, stage):
    """Run training and evaluation in separate phases with resumable per-job records."""
    torch.set_num_threads(1)
    if stage == "train" and not torch.cuda.is_available():
        raise ValueError("Use the project's existing CUDA environment for training")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    archive, raw_sources, snapshot = archive_inputs(prepared, baseline, output)
    data, _ = datasets(prepared)
    jobs = jobs_for(data)
    train_order = list(jobs)
    np.random.default_rng(ORDER_SEED).shuffle(train_order)
    timing_order = [(job_key(j), method) for j in jobs for method in ("regression", "flow")]
    np.random.default_rng(ORDER_SEED + 1).shuffle(timing_order)
    module_paths = [Path(__file__), Path(__file__).with_name("teleop_flow_model.py")]
    fingerprints = {
        **{p: v["sha256"] for p, v in snapshot.items()},
        **{str(p.resolve()): sha(p) for p in module_paths},
    }
    protocol = {
        "training_order": train_order,
        "timing_order": [list(x) for x in timing_order],
        "order_seed": ORDER_SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "sampler": "archived four-stage draws, 32 per stage; D exact 8 and other 24 within contact",
        "rng_seed_offsets": {"sample_order": 1000, "noise": 2000, "flow_time": 3000, "D_replacement": 9000},
        "optimizer": {"name": "AdamW", "lr": 0.001, "weight_decay": 0.0001, "grad_clip": 1.0},
        "models": {arm: checkpoint_identity(arm) for arm in ARMS},
        "main_steps": 8,
        "diagnostic_steps": [4, 16],
        "random_points": 128,
        "precision": "FP32, TF32 disabled",
        "timing_cpu_threads": 1,
        "timing_warmup": 1000,
        "timing_samples": 10000,
        "timing_path_p99_budget_ms": 5.0,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "fingerprints": fingerprints,
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        if read_json(protocol_path) != protocol:
            raise ValueError("Experiment protocol changed; use a new output directory")
    else:
        write_json(protocol_path, protocol)
    report_path = output / "report.json"
    report = read_json(report_path) if report_path.exists() else {"complete": False, "records": []}
    records = {(job_key(r), r["method"]): r for r in report["records"]}
    if len(records) != len(report["records"]):
        raise ValueError("Duplicate result record")
    raw_rows = {
        uid: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for uid, path in raw_sources.items()
    }

    def save_progress():
        report["records"] = list(records.values())
        write_json(report_path, report)

    for job in jobs:
        key = job_key(job)
        train, test = partition(data, job)
        old = archive[key]
        _, norm, pred = regression_prediction(baseline, old, job, train, test)
        if (key, "regression") not in records:
            path = output / f"{key}_regression_predictions.npz"
            np.savez_compressed(path, **prediction_data(pred, test, raw_rows))
            original, original_prediction = paths_for(baseline, old)
            records[key, "regression"] = {
                **job,
                "method": "regression",
                "checkpoint": str(original.resolve()),
                "sha256": old["sha256"],
                "predictions": path.name,
                "prediction_sha256": sha(path),
                "archived_predictions": str(original_prediction.resolve()),
                "archived_prediction_sha256": old["prediction_sha256"],
                "baseline_replay_exact": True,
                "training_episodes": [e["uid"] for e in train],
                "normalization": norm,
            }
    save_progress()
    print(f"18 archived regression models verified exactly. Stage: {stage}", flush=True)

    for job in train_order:
        key = job_key(job)
        if (key, "flow") in records:
            r = records[key, "flow"]
            if (
                sha(output / r["checkpoint"]) != r["sha256"]
                or sha(output / r["predictions"]) != r["prediction_sha256"]
            ):
                raise ValueError(f"Existing flow result changed: {key}")
            continue
        if stage != "train":
            raise ValueError(f"Training stage incomplete: {key}")
        start = time.perf_counter()
        train, test = partition(data, job)
        norm = records[key, "regression"]["normalization"]
        model, curve, batches, order_hash = fit_flow(train, norm, job)
        pred = flow_prediction(model, test, norm, 8)
        path = output / f"{key}_flow.pt"
        checkpoint = {
            **checkpoint_identity(job["arm"]),
            "normalization": norm,
            "state_dict": model.state_dict(),
            "job": job,
            "training_episodes": [e["uid"] for e in train],
            "fingerprints": fingerprints,
        }
        torch.save(checkpoint, path)
        loaded, _ = load_flow_checkpoint(path, arm=job["arm"])
        if not np.array_equal(flow_prediction(loaded, test, norm, 8), pred):
            raise ValueError(f"Flow checkpoint reload prediction mismatch: {key}")
        out = prediction_data(pred, test, raw_rows)
        out["prediction_steps4"] = flow_prediction(loaded, test, norm, 4)
        out["prediction_steps16"] = flow_prediction(loaded, test, norm, 16)
        predictions = output / f"{key}_flow_predictions.npz"
        np.savez_compressed(predictions, **out)
        records[key, "flow"] = {
            **job,
            "method": "flow",
            "checkpoint": path.name,
            "sha256": sha(path),
            "predictions": predictions.name,
            "prediction_sha256": sha(predictions),
            "normalization": norm,
            "training_episodes": checkpoint["training_episodes"],
            "cpu_reload_exact": True,
            "curve": curve,
            "batches_per_epoch": batches,
            "sample_order_sha256": order_hash,
            "seconds": time.perf_counter() - start,
        }
        save_progress()
        print(f"{len(records) - 18}/18 flow models complete: {key}", flush=True)
    verify_files(snapshot)
    if stage == "evaluate":
        evaluate(output, report, records, jobs, data, raw_rows, raw_sources, timing_order, snapshot)


def evaluate(output, report, records, jobs, data, raw_rows, raw_sources, timing_order, snapshot):
    """Measure CPU latency after training and audit the entire comparison."""
    from .teleop_flow_diagnostics import benchmark, random_diagnostics
    from .teleop_flow_evaluation import write_evaluation

    by_key = {job_key(j): j for j in jobs}
    for index, (key, method) in enumerate(timing_order, 1):
        record = records[key, method]
        if "timing" in record:
            continue
        job = by_key[key]
        _, test = partition(data, job)
        norm = record["normalization"]
        path = output / record["checkpoint"]
        if method == "flow":
            model, _ = load_flow_checkpoint(path, arm=job["arm"])
            random = random_diagnostics(model, norm=norm, episodes=test, output=output / f"{key}_random.npz")
            record.update(
                random=random, random_predictions=random["path"], random_prediction_sha256=random["sha256"]
            )
        else:
            model = SweepGRU(128, 2).eval()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
        record["timing"] = benchmark(
            model, arm=job["arm"], method=method, norm=norm, episodes=test, raw_rows=raw_rows
        )
        write_json(output / "report.json", report)
        print(f"{index}/36 measured: {key} {method}", flush=True)
    verify_files(snapshot)
    write_evaluation(output, report, raw_sources)
    report.update(complete=True, source_integrity_verified=True)
    write_json(output / "report.json", report)


def main():
    """Run either experiment phase against an explicit output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("train", "evaluate"), required=True)
    args = parser.parse_args()
    run(args.prepared, args.baseline, args.output, args.stage)


if __name__ == "__main__":
    main()
