"""Compare multi-contact GRUs on a fixed, run-disjoint development split."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from multicontact_data import build, read_json, sha, write_csv

from lerobot.force_student.causal import FEATURES, CausalRegressionInference
from lerobot.force_student.multicontact import VARIANTS, MultiContactGRU


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def groups(rows):
    error = np.array([row["target"] - row["force"] for row in rows])
    lead = np.array([row["lead"] for row in rows])
    air = np.array([row["air"] for row in rows])
    objects = np.array([row["object"] for row in rows])
    large = lead > max(row["lead"] for row in rows if row["source"] != "multicontact")
    return {
        "all": np.ones(len(rows), bool),
        "bottle": objects == "bottle",
        "plush": objects == "plush",
        "under": error > 0.5,
        "over": error < -0.5,
        "large_lead": large,
        "large_under": large & (error > 0.5),
        "large_over": large & (error < -0.5),
        "large_plush_under": large & (objects == "plush") & (error > 0.5),
        "air": air,
        "air_under": air & (error > 0.5),
        "air_over": air & (error < -0.5),
    }


def score(rows, predictions, subsets):
    deltas = np.array([r["truth"] for r in rows])
    run = np.array([r["run"] for r in rows])
    tick = np.array([r["tick"] for r in rows])
    reports = []
    for scope, pool in subsets.items():
        for group, selection in groups(rows).items():
            ix = np.flatnonzero(pool & selection)
            if not len(ix):
                reports.append({"scope": scope, "group": group, "n": 0})
                continue
            truth, pred = deltas[ix], predictions[ix]
            err = abs(truth - pred)
            runs = np.unique(run[ix])
            bouts = sum(1 + np.sum(np.diff(np.sort(tick[ix][run[ix] == k])) != 1) for k in runs)
            material = (abs(truth) > 0.02) & (abs(pred) > 0.02)
            reports.append(
                {
                    "scope": scope,
                    "group": group,
                    "n": len(ix),
                    "runs": len(runs),
                    "contiguous_bouts": int(bouts),
                    "mae_deg": float(err.mean()),
                    "macro_run_mae_deg": float(np.mean([err[run[ix] == k].mean() for k in runs])),
                    "p95_deg": float(np.percentile(err, 95)),
                    "mean_truth_deg": float(truth.mean()),
                    "mean_pred_deg": float(pred.mean()),
                    "both_material": int(material.sum()),
                    "opposite": int((material & (truth * pred < 0)).sum()),
                    "teacher_material": int((abs(truth) > 0.02).sum()),
                    "correct_direction": int(
                        ((abs(truth) > 0.02) & (abs(pred) > 0.02) & (truth * pred > 0)).sum()
                    ),
                }
            )
    return reports


@torch.inference_mode()
def rates(model, x, objects):
    model.eval()
    return torch.cat([model(x[block], objects[block])[0] for block in torch.arange(len(x)).split(256)]).cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    source = read_json(args.repo / "b601_student_default.json")
    ckpt = args.repo / source["checkpoint"]
    if sha(ckpt) != source["sha256"]:
        raise ValueError("Frozen baseline digest differs")
    original = torch.load(ckpt, map_location="cpu", weights_only=True)
    norm = original["normalization"]
    inputs, rows, sources, exposure = build(args.repo, args.runs, norm)
    source_name = np.array([r["source"] for r in rows])
    train = np.array([r["split"] == "train" for r in rows])
    old = source_name != "multicontact"
    train_ix = np.flatnonzero(train)
    subsets = {"base_and_prior": old, "multi_train": train & ~old, "development": ~train}
    for uid in sorted({r["run"] for r in rows if r["split"] != "train"}):
        subsets["dev_" + uid] = np.array([r["run"] == uid for r in rows])
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "windows.csv", rows)
    x = torch.tensor(inputs, device=args.device)
    dt = np.array([r["dt"] for r in rows])
    target = np.array([r["truth"] / r["dt"] for r in rows])
    y = torch.tensor(
        (target - norm["action_mean_deg_s"]) / norm["action_scale_deg_s"],
        dtype=torch.float32,
        device=args.device,
    )
    parts = np.array([[r["i_deg"] / r["dt"], r["p_deg"] / r["dt"]] for r in rows])
    aux_mean, aux_std = parts[train].mean(axis=0), parts[train].std(axis=0)
    aux = torch.tensor((parts - aux_mean) / aux_std, dtype=torch.float32, device=args.device)
    ids = torch.tensor(
        np.where([r["object"] == "plush" for r in rows], 1.0, -1.0), dtype=torch.float32, device=args.device
    )
    # Equal aggregate mass for the original corpus and new recordings. Every
    # real train row occurs once per epoch; no state-specific oversampling.
    mass = np.where(old, train.sum() / (2 * old.sum()), train.sum() / (2 * (train & ~old).sum()))
    weight = torch.tensor(mass, dtype=torch.float32, device=args.device)
    epochs, batch, lr, seeds = 16, 256, 0.0003, (42, 43)
    baseline = MultiContactGRU("total").to(args.device)
    baseline.policy.load_state_dict(original["state_dict"])

    def deltas(model):
        return (rates(model, x, ids).numpy() * norm["action_scale_deg_s"] + norm["action_mean_deg_s"]) * dt

    frozen = deltas(baseline)
    result = {"frozen": score(rows, frozen, subsets), "zero": score(rows, np.zeros_like(frozen), subsets)}
    predictions = {"frozen": frozen}
    config = {
        "epochs": epochs,
        "batch_size": batch,
        "seeds": seeds,
        "adamw_lr": lr,
        "weight_decay": 0.01,
        "selection": "fixed last epoch",
        "loss": "weighted normalized velocity MSE; auxiliary normalized I/P MSE weight 0.25",
        "row_weight": "1/2 prior corpus, 1/2 eight newly added training runs; all real rows once per epoch",
        "aux_mean_deg_s": aux_mean.tolist(),
        "aux_std_deg_s": aux_std.tolist(),
        "freeze_sha256": source["sha256"],
        "target_values_valid_history_N": exposure,
        "large_lead_threshold_deg": max(r["lead"] for r in rows if r["source"] != "multicontact"),
        "sources": sources,
        "feature_names": FEATURES,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "train_counts": dict(Counter(source_name[train])),
        "train_runs": sorted({r["run"] for r in rows if r["split"] == "train"}),
        "dev_runs": sorted({r["run"] for r in rows if r["split"] != "train"}),
        "variants": VARIANTS,
        "code_hashes": {
            str(path): sha(path)
            for path in (
                Path(__file__),
                Path(__file__).with_name("multicontact_data.py"),
                args.repo / "src/lerobot/force_student/multicontact.py",
            )
        },
    }
    write_json(args.out / "protocol.json", config)
    for seed in seeds:
        for variant in VARIANTS:
            started = time.perf_counter()
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = MultiContactGRU(variant).to(args.device)
            model.policy.load_state_dict(original["state_dict"])
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
            batches = hashlib.sha256()
            for _ in range(epochs):
                order = rng.permutation(train_ix)
                batches.update(order.astype("<i8").tobytes())
                model.train()
                for start in range(0, len(order), batch):
                    ix = torch.as_tensor(order[start : start + batch], device=args.device)
                    rate, ip = model(x[ix], ids[ix])
                    error = (rate - y[ix]).square()
                    if ip is not None:
                        error = error + 0.25 * (ip - aux[ix]).square().mean(-1)
                    optimizer.zero_grad(set_to_none=True)
                    (weight[ix] * error).mean().backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
            name = f"{variant}_s{seed}"
            path = args.out / (name + ".pt")
            trained = deltas(model)
            metadata = {"variant": variant, "seed": seed, "base_sha256": source["sha256"], "epoch": epochs}
            if model.object_bias is None:
                export = {
                    k: original[k]
                    for k in (
                        "contract",
                        "model",
                        "features",
                        "history",
                        "action_unit",
                        "positive_direction",
                        "normalization",
                    )
                }
                torch.save(dict(**export, state_dict=model.local_state_dict(), multicontact=metadata), path)
                restored = CausalRegressionInference(path)
                with torch.inference_mode():
                    cpu_rate = torch.cat(
                        [restored.model(b) for b in torch.from_numpy(inputs).split(256)]
                    ).numpy()
            else:
                torch.save(
                    {
                        "contract": "b601_multicontact_object_v1",
                        "features": FEATURES,
                        "history": 20,
                        "normalization": norm,
                        "object_codes": {"bottle": -1, "plush": 1},
                        "aux_mean_deg_s": aux_mean.tolist(),
                        "aux_std_deg_s": aux_std.tolist(),
                        "multicontact": metadata,
                        "state_dict": model.cpu().state_dict(),
                    },
                    path,
                )
                restored = MultiContactGRU(variant)
                restored.load_state_dict(torch.load(path, weights_only=True)["state_dict"])
                cpu_rate = rates(restored, torch.from_numpy(inputs), ids.cpu()).numpy()
            restored_delta = (cpu_rate * norm["action_scale_deg_s"] + norm["action_mean_deg_s"]) * dt
            reload_diff = float(np.max(abs(restored_delta - trained)))
            if reload_diff > 2e-4 or not np.isfinite(restored_delta).all():
                raise ValueError(f"CPU export differs from trained model by {reload_diff} degrees")
            predictions[name] = restored_delta
            result[name] = score(rows, restored_delta, subsets)
            write_json(
                args.out / (name + ".json"),
                dict(
                    **metadata,
                    weights_sha256=sha(path),
                    order_sha256=batches.hexdigest(),
                    seconds=time.perf_counter() - started,
                    cpu_export_max_diff_deg=reload_diff,
                ),
            )
            write_json(args.out / "metrics.json", result)
            np.savez_compressed(args.out / "predictions.npz", **predictions)
            print(
                name,
                "held-out MAE",
                next(
                    r["mae_deg"] for r in result[name] if r["scope"] == "development" and r["group"] == "all"
                ),
                flush=True,
            )
    if sha(ckpt) != source["sha256"]:
        raise ValueError("Frozen weights changed during the comparison")


if __name__ == "__main__":
    main()
