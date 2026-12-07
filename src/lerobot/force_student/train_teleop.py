"""Offline factorial training of teleop GRU contracts; never imports hardware owners."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .model import ForceStudent
from .teleop_contract import TeleopContract

STAGES = ("approach", "contact", "hold", "opening")


def write_json(path, value):
    """Persist progress after each completed model, rejecting NaN evidence."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    """Bind reports to exact source and cache contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stages(rows):
    """Label retrospective evaluation strata, never model features."""
    times = np.array([r["decision_anchor_ns"] for r in rows], dtype=np.int64)
    group = np.array(
        [{"FOLLOW": 0, "FORCE_TRACK": 2, "FOLLOW_WAIT_CLEAR": 3}.get(r.get("phase"), -1) for r in rows]
    )
    alignment = np.array([r.get("delta_contact_deg", 0) != 0 for r in rows])
    for index in np.flatnonzero(alignment):
        group[np.abs(times - times[index]) <= 200_000_000] = 1
    return group, alignment


def load_episodes(prepared):
    """Verify original logs and all four caches before using any labels."""
    manifest = json.loads((prepared / "manifest.json").read_text())
    if manifest.get("complete") is not True:
        raise ValueError("incomplete prepared data")
    episodes, evidence = {}, {}
    for item in manifest["episodes"]:
        source = Path(item["source"])
        if sha(source) != item["source_sha256"]:
            raise ValueError("original control log changed")
        evidence[str(source)] = {"sha256": sha(source), "mtime_ns": source.stat().st_mtime_ns}
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        cache = prepared / item["contract"] / (item["episode_uid"] + ".npz")
        evidence[str(cache)] = {"sha256": sha(cache), "mtime_ns": cache.stat().st_mtime_ns}
        with np.load(cache, allow_pickle=False) as archive:
            values = dict(archive)
        mask = values["supervised"]
        indices = np.flatnonzero(mask)
        group, alignment = stages(rows)
        contract_info = next(c for c in manifest["contracts"] if c["name"] == item["contract"])
        contract = TeleopContract(contract_info["inputs"], contract_info["output"])
        contract.validate_identity({k: v for k, v in contract_info.items() if k != "name"})
        expected = np.array([contract.action(rows[i]) for i in indices])
        if not np.array_equal(values["labels"][mask], expected):
            raise ValueError("cached labels differ from actual submissions")
        windows = values["windows"]
        if windows.shape != (len(rows), 20, len(contract.features) + 1) or not np.isfinite(windows).all():
            raise ValueError("invalid window shape or values")
        used = set()
        for i in indices:
            used.update(i - 19 + j for j in np.flatnonzero(windows[i, :, -1]))
        if min(used) < 0 or len(item["run_uids"]) != 1:
            raise ValueError("ambiguous history or run identity")
        episode = {
            "uid": item["episode_uid"],
            "run": item["run_uids"][0],
            "x": windows[mask],
            "y": expected,
            "unique": windows[sorted(used), -1, :-1],
            "indices": indices,
            "groups": group[mask],
            "alignment": alignment[mask],
            "dt": np.array([rows[i]["dt_control_s"] for i in indices]),
            "lead": np.array(
                [
                    rows[i]["close_sign"] * (rows[i]["q_prev_sent_deg"] - rows[i]["q_measured_deg"])
                    for i in indices
                ]
            ),
        }
        if np.any(episode["groups"] < 0):
            raise ValueError("unclassified supervised phase")
        episodes.setdefault(item["contract"], []).append(episode)
    baseline = next(iter(episodes.values()))
    for entries in episodes.values():
        for a, b in zip(
            sorted(baseline, key=lambda e: e["uid"]), sorted(entries, key=lambda e: e["uid"]), strict=True
        ):
            if a["uid"] != b["uid"] or not np.array_equal(a["indices"], b["indices"]):
                raise ValueError("factorial arms do not share supervised samples")
    return manifest, episodes, evidence


def split_plan(episodes):
    """Three paired episode folds, two run diagnostics, then final all-data fit."""
    runs = sorted({e["run"] for e in episodes})
    by_run = {run: sorted(e["uid"] for e in episodes if e["run"] == run) for run in runs}
    if len(runs) != 2 or any(len(ids) != 3 for ids in by_run.values()):
        raise ValueError("this protocol requires the reviewed two runs with three episodes each")
    return (
        [(f"episode_fold{i}", [by_run[r][i] for r in runs]) for i in range(3)]
        + [(f"run_holdout{i}", by_run[r]) for i, r in enumerate(runs)]
        + [("all_train", [])]
    )


def normalization(episodes):
    """Use each training observation once; never fit on held-out episodes."""
    x = np.concatenate([e["unique"] for e in episodes])
    y = np.concatenate([e["y"] for e in episodes])
    scale = x.std(0)
    return {
        "feature_mean": x.mean(0).tolist(),
        "feature_scale": np.where(scale > 1e-12, scale, 1).tolist(),
        "action_mean": float(y.mean()),
        "action_scale": float(y.std()) if y.std() > 1e-12 else 1.0,
    }


def tensors(episodes, norm, device):
    """Normalize valid entries only, keeping missing history exactly zero."""
    x = np.concatenate([e["x"] for e in episodes]).copy()
    x[:, :, :-1] = np.where(
        x[:, :, -1:] != 0, (x[:, :, :-1] - norm["feature_mean"]) / norm["feature_scale"], 0
    )
    y = (np.concatenate([e["y"] for e in episodes]) - norm["action_mean"]) / norm["action_scale"]
    return torch.tensor(x, dtype=torch.float32, device=device), torch.tensor(
        y, dtype=torch.float32, device=device
    )


def metrics(prediction, episodes, output):
    """Compare both output representations in final-target degrees, without simulation."""
    y = np.concatenate([e["y"] for e in episodes])
    dt = np.concatenate([e["dt"] for e in episodes])
    lead = np.concatenate([e["lead"] for e in episodes])
    groups = np.concatenate([e["groups"] for e in episodes])
    alignment = np.concatenate([e["alignment"] for e in episodes])
    scale = dt if output == "reference_velocity" else np.ones_like(dt)
    error = (prediction - y) * scale
    delta = prediction * dt if output == "reference_velocity" else prediction - lead
    answer = {}
    masks = {
        "all": np.ones(len(y), dtype=bool),
        **{name: groups == i for i, name in enumerate(STAGES)},
        "alignment_exact": alignment,
    }
    for name, mask in masks.items():
        if mask.any():
            a = np.abs(error[mask])
            answer[name] = {
                "n": int(mask.sum()),
                "mae_deg": float(a.mean()),
                "p95_deg": float(np.percentile(a, 95)),
                "max_deg": float(a.max()),
                "closing_fraction": float((delta[mask] > 0).mean()),
            }
    answer["balanced_stage_mae_deg"] = float(np.mean([answer[s]["mae_deg"] for s in STAGES if s in answer]))
    return answer


def fit(
    contract,
    training,
    testing,
    seed,
    epochs,
    device,
    *,
    model_factory=None,
    fixed_normalization=None,
    batch_sampler=None,
):
    """Fixed-budget GRU regression with identical balanced sampling across arms."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    norm = normalization(training) if fixed_normalization is None else fixed_normalization
    x, y = tensors(training, norm, device)
    tx, _ = tensors(testing, norm, device)
    groups = np.concatenate([e["groups"] for e in training])
    pools = [np.flatnonzero(groups == i) for i in range(4)]
    if any(not len(p) for p in pools):
        raise ValueError("missing training stage")
    rng = np.random.default_rng(seed + 1000)
    model = (
        ForceStudent("gru", features=contract.features) if model_factory is None else model_factory()
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    curve = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for _ in range((len(y) + 127) // 128):
            indices = np.concatenate([rng.choice(p, 32, replace=True) for p in pools])
            rng.shuffle(indices)
            if batch_sampler is not None:
                indices = batch_sampler(indices)
            ix = torch.tensor(indices, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.smooth_l1_loss(model(x[ix]), y[ix])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()
        curve.append(total / ((len(y) + 127) // 128))
    model.eval()
    with torch.inference_mode():
        pred = torch.cat([model(batch) for batch in tx.split(512)]).cpu().numpy().astype(float)
    pred = pred * norm["action_scale"] + norm["action_mean"]
    if not np.isfinite(pred).all():
        raise ValueError("nonfinite evaluation")
    return model.cpu(), norm, curve, pred


def run(prepared, output, device="cuda", epochs=60, seeds=(42, 43, 44)):
    """Execute the frozen protocol and persist every model, prediction and source identity."""
    if epochs < 1 or not seeds:
        raise ValueError("positive epochs and seeds required")
    torch.set_num_threads(1)
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    manifest, datasets, evidence = load_episodes(prepared)
    plan = split_plan(next(iter(datasets.values())))
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "complete": False,
        "torch": torch.__version__,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "epochs": epochs,
        "seeds": list(seeds),
        "splits": plan,
        "prepared_manifest_sha256": sha(prepared / "manifest.json"),
        "source_code_sha256": sha(Path(__file__)),
        "evidence": evidence,
        "claim": "Teacher-forced offline imitation; no closed-loop or independent hardware claim.",
        "sampling": "equal 32 per stage per batch128; ceil(train_n/128) batches per epoch",
        "results": [],
    }
    write_json(output / "report.json", report)
    for name, held in plan:
        for info in manifest["contracts"]:
            contract = TeleopContract(info["inputs"], info["output"])
            entries = sorted(datasets[info["name"]], key=lambda e: e["uid"])
            training = [e for e in entries if e["uid"] not in held]
            testing = [e for e in entries if e["uid"] in held] if held else training
            for seed in seeds:
                started = time.perf_counter()
                model, norm, curve, pred = fit(contract, training, testing, seed, epochs, device)
                prefix = f"{name}_{info['name']}_seed{seed}"
                checkpoint = {
                    **contract.identity,
                    "model": "gru",
                    "normalization": norm,
                    "state_dict": model.state_dict(),
                    "seed": seed,
                    "epochs": epochs,
                    "training_episodes": [e["uid"] for e in training],
                    "split": name,
                    "purpose": "offline_only_not_owner_integrated",
                }
                path = output / (prefix + ".pt")
                torch.save(checkpoint, path)
                loaded = torch.load(path, map_location="cpu", weights_only=True)
                reload = ForceStudent("gru", features=contract.features).eval()
                reload.load_state_dict(loaded["state_dict"])
                check, _ = tensors(testing, norm, "cpu")
                with torch.inference_mode():
                    a, b = model(check[:32]), reload(check[:32])
                if not torch.equal(a, b):
                    raise ValueError("checkpoint reload changed prediction")
                np.savez_compressed(
                    output / (prefix + "_predictions.npz"),
                    prediction=pred,
                    episode_uid=np.concatenate([np.repeat(e["uid"], len(e["y"])) for e in testing]),
                    row_index=np.concatenate([e["indices"] for e in testing]),
                )
                record = {
                    "split": name,
                    "contract": info["name"],
                    "seed": seed,
                    "training_episodes": checkpoint["training_episodes"],
                    "test_episodes": [e["uid"] for e in testing],
                    "normalization": norm,
                    "curve": curve,
                    "metrics": metrics(pred, testing, contract.output),
                    "checkpoint": path.name,
                    "sha256": sha(path),
                    "reload_exact": True,
                    "seconds": time.perf_counter() - started,
                }
                report["results"].append(record)
                write_json(output / "report.json", report)
                print(
                    prefix,
                    "MAE_deg=",
                    round(record["metrics"]["all"]["mae_deg"], 4),
                    "seconds=",
                    round(record["seconds"], 1),
                    flush=True,
                )
    for path, recorded in evidence.items():
        if sha(Path(path)) != recorded["sha256"] or Path(path).stat().st_mtime_ns != recorded["mtime_ns"]:
            raise ValueError("source/cache changed during training")
    report.update(complete=True, source_integrity_verified=True)
    write_json(output / "report.json", report)
    return report


def main():
    """Run the reviewed four-arm protocol with an explicit new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    run(args.prepared, args.output, args.device)


if __name__ == "__main__":
    main()
