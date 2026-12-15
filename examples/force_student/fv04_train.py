"""Reproducible paired action-only BC. Development rollouts select checkpoints, never the test suite."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, development, revision, rollout, save_json, selection
from fv04_data import load_cache
from torch.nn import functional

from lerobot.force_student.fv04 import (
    ABLATIONS,
    METHODS,
    NORMALIZATION,
    FeedbackNet,
    Scales,
    load_policy,
    specification,
)
from lerobot.force_student.pilot_data import sha256_file


@dataclass(frozen=True)
class Schedule:
    method: str
    seed: int
    lr: float = 3e-4
    batch: int = 128
    sampling: str = "shuffle"
    wd: float = 0.01
    validation: int = 5
    minimum: int = 100
    patience: int = 5
    lr_factor: float = 0.3
    normalization: str = NORMALIZATION


def init_seed(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tensor_hash(values):
    return hashlib.sha256(values.detach().contiguous().numpy().tobytes()).hexdigest()


def flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def train_step(model, opt, z, y):
    opt.zero_grad(set_to_none=True)
    pred = model.normalized_action(z)
    loss = functional.smooth_l1_loss(pred, y)
    loss.backward()
    opt.step()
    return loss.detach()


def fitting_rows(table, y):
    """Draw a signed subset. Preserve the original draw whenever it already covers both directions."""
    good = (table.split == "train") & (abs(y) > 0.03)
    picked = []
    for name in ("loading", "underforce_recovery", "overforce_correction"):
        idx = np.flatnonzero(good & (table.phase == name))
        if len(idx):
            picked.extend(np.random.default_rng(87).choice(idx, min(len(idx), 12), replace=False).tolist())
    for sign in (-1, 1):
        if not picked or not (y[picked] * sign > 0).any():
            candidates = np.flatnonzero(
                good
                & table.phase.isin(["loading", "underforce_recovery", "overforce_correction"])
                & (y * sign > 0)
            )
            if not len(candidates):
                raise ValueError("Insufficient signed, nonzero examples to fit")
            picked.append(int(candidates[0]))
    return picked


def fit_check(directory, out, *, normalization=NORMALIZATION):
    """A separate fit on nontrivial training cases; no optimization state enters the comparison."""
    x, y, table, info = load_cache(directory)
    return fit_check_arrays(x, y, table, info, out, normalization=normalization)


def fit_check_arrays(x, y, table, info, out, *, normalization=NORMALIZATION):
    """The same signed optimization check can run without opening any development file."""
    picked = fitting_rows(table, y)
    valid = table.split.eq("train").to_numpy()
    scales = Scales.fit(x[valid], y[valid], normalization=normalization)
    results = []
    for method in METHODS:
        init_seed(42)
        net = FeedbackNet(method, scales, normalization=normalization)
        opt = torch.optim.AdamW(net.parameters(), lr=0.001)
        before = flat(net)
        z = net.normalize(torch.from_numpy(x[picked]))
        label = torch.from_numpy(y[picked])
        initial = float((net.normalized_action(z).detach() * net.scale + net.offset - label).abs().mean())
        started = time.perf_counter()
        grad = None
        for step in range(1, 1201):
            loss = train_step(net, opt, z, (label - net.offset) / net.scale)
            if step == 1:
                grad = float(torch.cat([p.grad.ravel() for p in net.parameters()]).norm())
            if step % 20 == 0:
                pred = net.normalized_action(z).detach() * net.scale + net.offset
                mae = float((pred - label).abs().mean())
                sign = float((pred.sign() == label.sign()).float().mean())
                if mae < 0.01 and sign == 1.0:
                    break
        after = flat(net)
        results.append(
            {
                "source": info["source"],
                "method": method,
                "n": len(picked),
                "initial_mae_deg": initial,
                "final_mae_deg": mae,
                "sign_accuracy": sign,
                "initial_gradient_norm": grad,
                "updates": step,
                "loss": float(loss),
                "change_l2": float((after - before).norm()),
                "seconds": time.perf_counter() - started,
            }
        )
        print(results[-1], flush=True)
    save_json(out, {"revision": revision(), "train_rows": picked, "results": results})
    if not all(
        r["final_mae_deg"] < r["initial_mae_deg"] * 0.25
        and r["sign_accuracy"] >= 0.9
        and r["initial_gradient_norm"] > 0
        and r["change_l2"] > 0
        for r in results
    ):
        raise ValueError("Basic fit or action sign failed")


def epoch_indices(table, config, generator):
    n = len(table)
    if config.sampling == "shuffle":
        return torch.randperm(n, generator=generator)
    if config.sampling == "balanced":
        # Replace 50% of the natural distribution by a uniform draw over build/hold/recovery.
        phase = table.phase.replace({"underforce_recovery": "recovery", "overforce_correction": "recovery"})
        counts = phase.value_counts()
        probs = (0.5 / n) + (0.5 / len(counts)) / phase.map(counts).astype(float).to_numpy()
        return torch.multinomial(torch.from_numpy(probs), n, replacement=True, generator=generator)
    raise ValueError("Unknown sampler")


def grasp_keys(frame):
    """A long-running Owner may save several independent episodes in a single run."""
    if "selection_uid" in frame:
        return frame["selection_uid"]
    return frame["grasp_uid"] if "grasp_uid" in frame else frame["run_uid"]


def validate(net, x, y, dev, simulation):
    """Real runs vote equally. Synthetic selection uses only the 18 matched development rollouts."""
    pred = net.predict(x)
    error = abs(y - pred)
    mae = float(error.mean())
    grasp_mae = float(pd.Series(error).groupby(grasp_keys(dev).to_numpy()).mean().mean())
    mask = abs(y) > 0.01
    signed = float((np.sign(pred[mask]) == np.sign(y[mask])).mean()) if mask.any() else None
    metrics = {"dev_action_mae_deg": mae, "dev_grasp_mae_deg": grasp_mae, "dev_sign_001": signed}
    if simulation == "open":
        from fv04_fast import validation

        losses, experiment = validation(net)
        metrics.update(experiment)
    elif simulation == "workspace":
        from fv04_workspace import validate_workspace

        losses, experiment = validate_workspace(net)
        metrics.update(experiment)
    elif simulation:
        table, _ = rollout(development(), net.predict_batch)
        losses = selection(table)[:3] + [float(table.mae_planned_penalized_N.mean())]
        metrics.update(
            dev_protection=int(table.protection.sum()),
            dev_build=int(table.build_ok.sum()),
            dev_mae_N=losses[-1],
            dev_band=float(table.in_band_fraction_planned.mean()),
            dev_pre_stable=int(table.pre_stable.sum()),
        )
    else:
        losses = [grasp_mae]
    return losses, metrics, pred


def atomic_save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def meaningful(current, prior, delta):
    return (
        prior is None
        or current[:-1] < prior[:-1]
        or (current[:-1] == prior[:-1] and current[-1] <= prior[-1] - delta)
    )


def progress_key(key, track, epoch, simulation, cfg):
    """Extend while improving. After a plateau, reduce LR once and observe at least one full patience."""
    if track["best"] is None or key < track["best"]:
        track.update(best=key, best_epoch=epoch)
    if meaningful(key, track["reference"], 0.0005 if simulation else 0.0001):
        track.update(reference=key, wait=0)
    else:
        track["wait"] += 1
    if epoch < cfg.minimum or track["wait"] < cfg.patience:
        return "continue"
    if track["reduced_at"] is None:
        track.update(reduced_at=epoch, wait=0)
        return "reduce"
    return "plateau_after_reduction"


def engine_hash():
    files = [
        "examples/force_student/fv04_train.py",
        "examples/force_student/fv04_bench.py",
        "examples/force_student/fv04_data.py",
        "src/lerobot/force_student/fv04.py",
        "src/lerobot/force_student/model.py",
        "src/lerobot/force_student/contact_simulation.py",
        "src/lerobot/force_student/multiscale_feedback.py",
        "examples/force_student/stage9a_benchmark.py",
        "examples/force_student/stage8_feedback_protocol.py",
        "outputs/b601_stage9a/protocol.json",
    ]
    return hashlib.sha256(
        b"".join((ROOT / f).read_bytes().replace(b"\r\n", b"\n") for f in files)
    ).hexdigest()


def fit(directory, out, cfg, *, resume=False, until=None):
    """Run full passes, resumable at validation boundaries. Every checkpoint includes its optimizer and RNG."""
    code = revision()
    if (
        cfg.method not in METHODS + ABLATIONS
        or cfg.batch < 1
        or cfg.validation < 1
        or cfg.patience < 1
        or cfg.minimum <= 0
    ):
        raise ValueError("Bad training configuration")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=resume)
    init_seed(cfg.seed)
    x, y, meta, data = load_cache(directory)
    train = meta.split.eq("train").to_numpy()
    simulation = (
        "workspace"
        if data["source"] == "workspace"
        else data["source"] in ("sim", "family", "recovery", "adaptive")
    )
    if data["source"] in ("open_fixed", "open_adaptive", "open_b"):
        simulation = "open"
    train_meta = meta[train].reset_index(drop=True)
    dev_meta = meta[~train].reset_index(drop=True)
    scales = Scales.fit(x[train], y[train], normalization=cfg.normalization)
    net = FeedbackNet(cfg.method, scales, normalization=cfg.normalization)
    z = net.normalize(torch.from_numpy(x[train]))
    label = (torch.from_numpy(y[train]) - net.offset) / net.scale
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    initial = flat(net)
    generator = torch.Generator().manual_seed(100_000 + cfg.seed)
    config = asdict(cfg)
    run = {
        "config": config,
        "engine": engine_hash(),
        **(
            {"workspace": sha256_file(ROOT / "examples/force_student/fv04_workspace.py")}
            if simulation == "workspace"
            else {}
        ),
        **(
            {k: sha256_file(ROOT / f"examples/force_student/fv04_{k}.py") for k in ("fast", "workspace")}
            if simulation == "open"
            else {}
        ),
        "source": data["source"],
        "fingerprint": data["fingerprint"],
        "initial_sha256": tensor_hash(initial),
        "parameters": initial.numel(),
        "training_rows": int(train.sum()),
        "dev_rows": int((~train).sum()),
        "training_uids": sorted(grasp_keys(train_meta).unique().tolist()),
        "dev_uids": sorted(grasp_keys(dev_meta).unique().tolist()),
        "torch": str(torch.__version__),
        "python": sys.version.split()[0],
        "device": "cpu",
        "n_threads": torch.get_num_threads(),
    }
    track = {"best": None, "reference": None, "best_epoch": None, "wait": 0, "reduced_at": None}
    curve = []
    step = epoch = 0
    elapsed = 0.0
    versions = [code]
    last = out / "last.pt"
    if resume and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["run"] != run:
            raise ValueError("Resume would change data, initialization, source, or schedule")
        if state["stop"] == "plateau_after_reduction":
            return summarize_training(out)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        generator.set_state(state["shuffle_rng"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        track, curve = state["track"], state["curve"]
        epoch, step = state["epoch"], state["updates"]
        elapsed = state["seconds"]
        versions = list(dict.fromkeys(state["provenance"]["versions"] + [code]))
    save_json(out / "run.json", {**run, "versions": versions})
    t0 = time.perf_counter()
    while True:
        epoch += 1
        net.train()
        order = epoch_indices(train_meta, cfg, generator)
        train_loss = torch.tensor(0.0)
        lr = opt.param_groups[0]["lr"]
        for idx in order.split(cfg.batch):
            loss = train_step(net, opt, z.index_select(0, idx), label.index_select(0, idx))
            train_loss += loss * len(idx)
            step += 1
        if not torch.isfinite(train_loss):
            raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
        if epoch % cfg.validation:
            continue
        net.eval()
        key, metrics, pred = validate(net, x[~train], y[~train], dev_meta, simulation)
        status = progress_key(key, track, epoch, simulation, cfg)
        if status == "reduce":
            for group in opt.param_groups:
                group["lr"] *= cfg.lr_factor
        with torch.inference_mode():
            train_error = torch.cat(
                [
                    (net.normalized_action(z0) - v).abs() * net.scale
                    for z0, v in zip(z.split(4096), label.split(4096), strict=True)
                ]
            )
        seconds = elapsed + time.perf_counter() - t0
        changed = flat(net) - initial
        record = {
            "epoch": epoch,
            "updates": step,
            "lr": lr,
            "train_loss": float(train_loss / len(order)),
            "train_mae_deg": float(train_error.mean()),
            "key": key,
            "seconds": seconds,
            "change_l2": float(changed.norm()),
            "changed_parameters": int(changed.count_nonzero()),
            "order_sha256": tensor_hash(order),
            "status": status,
            **metrics,
        }
        curve.append(record)
        provenance = {
            "versions": versions,
            "source": run["source"],
            "fingerprint": run["fingerprint"],
            "epoch": epoch,
            "updates": step,
            "seed": cfg.seed,
            "engine": run["engine"],
        }
        state = {
            "run": run,
            "model": net.state_dict(),
            "optimizer": opt.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "shuffle_rng": generator.get_state(),
            "python_rng": random.getstate(),
            "track": track,
            "curve": curve,
            "epoch": epoch,
            "updates": step,
            "seconds": seconds,
            "stop": status,
            "provenance": provenance,
            "specification": specification(cfg.method, cfg.normalization),
            "before_reload": torch.from_numpy(pred.copy()),
        }
        if track["best_epoch"] == epoch:
            atomic_save(state, out / "best.pt")
        if epoch == cfg.minimum:
            atomic_save(state, out / "budget.pt")
        atomic_save(state, last)
        save_json(out / "curve.json", curve)
        print(
            cfg.method,
            cfg.seed,
            epoch,
            step,
            f"{key[-1]:.7g}",
            track["best_epoch"],
            status,
            round(seconds, 1),
            flush=True,
        )
        if status == "plateau_after_reduction":
            break
        if until is not None and epoch >= until:
            return None
    return summarize_training(out)


def summarize_training(out):
    last = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    run = last["run"]
    info = {
        "method": run["config"]["method"],
        "source": run["source"],
        "seed": run["config"]["seed"],
        "config": run["config"],
        "training_rows": run["training_rows"],
        "dev_rows": run["dev_rows"],
        "parameters": run["parameters"],
        "initial_sha256": run["initial_sha256"],
        "fingerprint": run["fingerprint"],
        "versions": last["provenance"]["versions"],
        "reduced_at": last["track"]["reduced_at"],
        "seconds": last["seconds"],
        "stop": last["stop"],
    }
    for name in ("best", "last", "budget"):
        path = out / f"{name}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        info[name] = {**checkpoint["curve"][-1], "sha256": sha256_file(path)}
    if last["track"]["best_epoch"] != info["best"]["epoch"]:
        raise ValueError("Best model pointer differs from saved curve")
    save_json(out / "summary.json", info)
    return info


def action_metrics(y, p):
    """Report strict nonzero sign accuracy as well as a deadband diagnostic."""
    out = {
        "rows": len(y),
        "mae_deg": float(abs(p - y).mean()),
        "signed_bias_deg": float((p - y).mean()),
        "magnitude_bias_deg": float((abs(p) - abs(y)).mean()),
        "pred_abs_deg": float(abs(p).mean()),
        "label_abs_deg": float(abs(y).mean()),
        "near_zero_pred": float((abs(p) <= 0.01).mean()),
    }
    for suffix, tol in (("nonzero", 0), ("above001", 0.01)):
        use = abs(y) > tol
        out[suffix] = int(use.sum())
        out[f"sign_{suffix}"] = float((np.sign(p[use]) == np.sign(y[use])).mean()) if use.any() else None
        out[f"mae_{suffix}_deg"] = float(abs(p[use] - y[use]).mean()) if use.any() else None
    return out


def predict_table(meta, y, pred):
    rows = []
    keys = grasp_keys(meta)
    for uid in ["ALL", *keys.unique()]:
        sub = meta if uid == "ALL" else meta[keys == uid]
        for group in ["ALL", *sorted(sub.phase.unique())]:
            selected = sub if group == "ALL" else sub[sub.phase == group]
            ids = selected.index.to_numpy()
            rows.append({"uid": uid, "phase": group, **action_metrics(y[ids], pred[ids])})
    return pd.DataFrame(rows)


def replay(directory, out):
    """Reload in a fresh interpreter and match every development output of each retained checkpoint."""
    torch.set_num_threads(1)
    x, y, meta, receipt = load_cache(directory)
    dev = meta.split.eq("dev").to_numpy()
    report = {}
    summary = json.loads((out / "summary.json").read_bytes())
    predictions = {}
    if receipt["source"] not in (
        "sim",
        "family",
        "recovery",
        "adaptive",
        "workspace",
        "open_fixed",
        "open_adaptive",
        "open_b",
    ):
        predictions.update(
            zero=np.zeros_like(y[dev]),
            median=np.full_like(y[dev], np.median(y[~dev])),
            mean=np.full_like(y[dev], y[~dev].mean()),
        )
    for name in ("best", "last", "budget"):
        path = out / f"{name}.pt"
        if sha256_file(path) != summary[name]["sha256"]:
            raise ValueError("Checkpoint identity mismatch")
        model, contract, origin = load_policy(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        if receipt["fingerprint"] != origin["fingerprint"] or origin["source"] != receipt["source"]:
            raise ValueError("Wrong cache for this checkpoint")
        before = state["before_reload"].numpy()
        predicted = model.predict(x[dev])
        np.testing.assert_array_equal(predicted, before)
        predictions[name] = predicted
        report[name] = {
            "max_abs_deg": float(abs(predicted - before).max()),
            "rows": int(dev.sum()),
            "sha256": summary[name]["sha256"],
            "unit": contract.action_unit,
        }
    save_json(
        out / "reload.json",
        {"versions": summary["versions"], "reload_version": revision(), "checkpoints": report},
    )
    if "zero" in predictions:
        held = meta[dev].reset_index(drop=True)
        pd.concat(
            [predict_table(held, y[dev], p).assign(predictor=method) for method, p in predictions.items()]
        ).to_csv(out / "actions.csv", index=False)
        held.assign(**predictions).to_csv(out / "dev_predictions.csv", index=False)
    print(
        "Verified in a new process", out.name, report["best"]["rows"], "decisions per checkpoint", flush=True
    )


def run_pair(directory, out, cfg, resume=False, until=None):
    start = time.perf_counter()
    result = fit(directory, out, cfg, resume=resume, until=until)
    if result is not None:
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(directory), str(out)], check=True, cwd=ROOT
        )
        print(
            "Completed",
            out.name,
            "including startup and reload",
            round(time.perf_counter() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]))
