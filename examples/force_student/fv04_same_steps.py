"""Matched continuation from already trained 700-step checkpoints, isolated from deployment and selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import revision, save_json
from fv04_crossed import BASE, DEV, SEEDS, SOURCE, original, split_paths, task_dir, validate_registry
from fv04_crossed_review import exposure, views
from fv04_data import load_cache
from fv04_regrasp_report import emit
from fv04_train import Schedule, epoch_indices, flat, init_seed, tensor_hash, train_step

from lerobot.force_student.fv04 import RELATIVE, FeedbackNet, Scales
from lerobot.force_student.pilot_data import sha256_file

MODELS = ("MLP-Summary", "MLP-History", "MLP-Delta")
PLAN = "afb3ffc0fc178f95605cda9daa11a164b10d6669"
POINTS = ("step700", "samples208k", "step1700")


def load(f):
    return json.loads(f.read_bytes())


def location(root):
    return root / "teacher-through-D20", root / "cross-D"


def inputs(root, name, model, seed):
    data, subset = location(root)
    if name == "full":
        cache = data / "data" / SOURCE
        key = "diff_actual" if model == "MLP-Delta" else "actual"
        ref = data / key / SOURCE / f"{model}_s{seed}"
    else:
        cache = split_paths(subset, name)[1]
        ref = task_dir(subset, name, model, seed)
    x, y, t, m = load_cache(cache)
    sig = load(ref / "summary.json")["budget"]["sha256"]
    if sha256_file(ref / "budget.pt") != sig:
        raise ValueError("Changed parent snapshot")
    snap = torch.load(ref / "budget.pt", weights_only=True, map_location="cpu")
    if (
        snap["run"]["fingerprint"] != m["fingerprint"]
        or snap["updates"] != (1700 if name == "full" else 700)
        or snap["run"]["config"] != asdict(Schedule(model, seed, normalization=RELATIVE))
        or snap["epoch"] != 100
        or m.get("parent", BASE) != BASE
        or not all(h["lr"] == 3e-4 for h in snap["curve"])
    ):
        raise ValueError("Unmatched checkpoint")
    return x, y, t, m, snap, sig


def identical(optimizer, net, rng, parent):
    state = net.state_dict()
    if not all(torch.equal(q, parent["model"][k]) for k, q in state.items()):
        raise ValueError("Model replay difference")
    opt = optimizer.state_dict()["state"]
    for key, v in parent["optimizer"]["state"].items():
        if not all(torch.equal(opt[key][i], q) for i, q in v.items()):
            raise ValueError("Adam replay difference")
    if (
        not torch.equal(rng.get_state(), parent["shuffle_rng"])
        or not torch.equal(torch.get_rng_state(), parent["torch_rng"])
        or random.getstate() != parent["python_rng"]
    ):
        raise ValueError("Different RNG")
    return len(state)


def extend(root, out, name, method, seed):
    folder = task_dir(out, name, method, seed)
    folder.mkdir(parents=True, exist_ok=False)
    x, y, t, m, prior, sig = inputs(root, name, method, seed)
    train = t.split.eq("train").to_numpy()
    cfg = Schedule(method, seed, normalization=RELATIVE)
    init_seed(seed)
    net = FeedbackNet(method, Scales.fit(x[train], y[train], normalization=RELATIVE), normalization=RELATIVE)
    if tensor_hash(flat(net)) != prior["run"]["initial_sha256"]:
        raise ValueError("Different initialization")
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    rng = torch.Generator().manual_seed(100000 + seed)
    meta = t[train].reset_index(drop=True)
    if name == "full":
        step = epoch = presented = 0
    else:
        net.load_state_dict(prior["model"])
        opt.load_state_dict(prior["optimizer"])
        rng.set_state(prior["shuffle_rng"])
        torch.set_rng_state(prior["torch_rng"])
        random.setstate(prior["python_rng"])
        for g in opt.param_groups:
            g["lr"] = cfg.lr
        step = 700
        epoch = 100
        presented = len(meta) * epoch
        identical(opt, net, rng, prior)
    z = net.normalize(torch.from_numpy(x[train]))
    labels = (torch.from_numpy(y[train]) - net.offset) / net.scale
    identity = {
        "plan": PLAN,
        "code": revision(),
        "block": name,
        "method": method,
        "seed": seed,
        "fingerprint": m["fingerprint"],
        "parent_sha256": sig,
        "parent_post100_lr": float(prior["optimizer"]["param_groups"][0]["lr"]),
        "start_updates": step,
        "train_rows": len(meta),
        "lr": cfg.lr,
    }
    snapshots = {}
    history = []
    started = time.perf_counter()
    schedule = hashlib.sha256()

    def save(label, order, batch_index):
        net.eval()
        before = net.predict(x[~train])
        path = folder / (label + ".pt")
        content = {
            "metadata": identity,
            "step": step,
            "epoch": epoch,
            "presented": presented,
            "decision": label,
            "batch_index": batch_index,
            "epoch_order": order,
            "order_sha256": schedule.hexdigest(),
            "model": net.state_dict(),
            "optimizer": opt.state_dict(),
            "shuffle_rng": rng.get_state(),
            "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            "before": torch.from_numpy(before.copy()),
        }
        with path.open("xb") as sink:
            torch.save(content, sink)
        snapshots[label] = {
            "step": step,
            "epoch": epoch,
            "batch_index": batch_index,
            "presented": presented,
            "sha256": sha256_file(path),
            "order_sha256": schedule.hexdigest(),
        }
        net.train()

    while step < 1700:
        epoch += 1
        net.train()
        order = epoch_indices(meta, cfg, rng)
        if (
            epoch <= 100
            and epoch % 5 == 0
            and tensor_hash(order) != prior["curve"][epoch // 5 - 1]["order_sha256"]
        ):
            raise ValueError("Non-matching training order")
        for i, idx in enumerate(order.split(cfg.batch), 1):
            schedule.update(idx.numpy().tobytes())
            loss = train_step(net, opt, z.index_select(0, idx), labels.index_select(0, idx))
            step += 1
            presented += len(idx)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite objective")
            if step % 100 == 0 or step == 1700:
                net.eval()
                history.append(
                    {
                        "step": step,
                        "presented": presented,
                        "train_mae_deg": float(abs(net.predict(x[train]) - y[train]).mean()),
                        "familiar_mae_deg": float(abs(net.predict(x[~train]) - y[~train]).mean()),
                    }
                )
                net.train()
            if step == 700:
                save("step700", order, i)
            if name != "full" and presented >= 208000 and "samples208k" not in snapshots:
                save("samples208k", order, i)
            if step == 1700:
                save("step1700", order, i)
                break
    if name == "full":
        if presented != 208000:
            raise ValueError("Mismatch in presentations")
        same = identical(opt, net, rng, prior)
    else:
        if not (208000 <= snapshots["samples208k"]["presented"] < 208128):
            raise ValueError("Unmatched presentation budget")
        same = None
    save_json(
        folder / "receipt.json",
        {
            **identity,
            "matched_full_tensors": same,
            "elapsed": time.perf_counter() - started,
            "snapshots": snapshots,
            "curve": history,
        },
    )
    return step - identity["start_updates"]


def roster(registry, seeds):
    for seed in seeds:
        for key in ("full", *registry["sets"]):
            for model in MODELS:
                yield key, model, seed


def train(root, out, jobs, seeds):
    reg = validate_registry(*location(root))
    if len(set(seeds)) != len(seeds) or not set(seeds).issubset(SEEDS):
        raise ValueError("Wrong study")
    todo = list(roster(reg, seeds))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        fs = {pool.submit(extend, root, out, *task): task for task in todo}
        total = 0
        for i, f in enumerate(as_completed(fs), 1):
            total += f.result()
            print(i, len(todo), fs[f], total, flush=True)


def examine(root, out, key, dev):
    name, method, seed = key
    folder = task_dir(out, *key)
    x, y, t, m, prior, sig = inputs(root, *key)
    receipt = load(folder / "receipt.json")
    if (
        receipt["plan"] != PLAN
        or receipt["fingerprint"] != m["fingerprint"]
        or receipt["parent_sha256"] != sig
        or (receipt["block"], receipt["method"], receipt["seed"]) != key
    ):
        raise ValueError("Wrong replay")
    use = t.split.eq("train").to_numpy()
    net = FeedbackNet(
        method, Scales.fit(x[use], y[use], normalization=RELATIVE), normalization=RELATIVE
    ).eval()
    results = []
    snapshots = []
    fx, fy, ft = dev
    for label in POINTS:
        source = "step1700" if label == "samples208k" and name == "full" else label
        parent = label == "step700" and name != "full"
        if parent:
            checkpoint = prior
            expected = sig
            count = 100 * use.sum()
            step = 700
            before = prior["before_reload"]
            order = "registered_parent"
        else:
            path = folder / (source + ".pt")
            expected = receipt["snapshots"][source]["sha256"]
            if sha256_file(path) != expected:
                raise ValueError("Wrong branch state")
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            step = checkpoint["step"]
            count = checkpoint["presented"]
            before = checkpoint["before"]
            order = checkpoint["order_sha256"]
            if (
                checkpoint["metadata"]["parent_sha256"] != sig
                or checkpoint["decision"] != source
                or checkpoint["metadata"]["seed"] != seed
                or checkpoint["metadata"]["method"] != method
                or any(int(u["step"]) != step for u in checkpoint["optimizer"]["state"].values())
            ):
                raise ValueError("Wrong optimizer or replay state")
        if (
            (label == "step700" and step != 700)
            or (label == "step1700" and step != 1700)
            or (label == "samples208k" and not 208000 <= count < 208128)
        ):
            raise ValueError("Unmatched anchor")
        net.load_state_dict(checkpoint["model"], strict=True)
        np.testing.assert_array_equal(net.predict(x[~use]), before.numpy())
        pred = net.predict(fx)
        if not np.isfinite(pred).all():
            raise ValueError("Invalid prediction")
        config = {"block": name, "method": method, "seed": seed, "anchor": label}
        snapshots.append(
            {
                **config,
                "source": ("parent" if parent else source),
                "sha256": expected,
                "step": step,
                "rows_seen": count,
                "order_sha256": order,
                "max_reload_deg": 0.0,
            }
        )
        for s, ix in ft.groupby("station").indices.items():
            cell = next(c for c, v in DEV.items() if s in v)
            tag = exposure(name[:2], cell) if name != "full" else "familiar"
            if (s in set(t.loc[~use, "station"])) != (tag == "familiar"):
                raise ValueError("Classification mismatch")
            ae = abs(pred[ix] - fy[ix])
            largest = ix[ae.argmax()]
            results.append(
                {
                    **config,
                    "station": s,
                    "cell": cell,
                    "exposure": tag,
                    "mae_deg": float(ae.mean()),
                    "after10_deg": float(ae[10:].mean()),
                    "max_abs_deg": float(ae.max()),
                    "max_tick": int(ft.tick_id.iat[largest]),
                    "target_N": float(ft.target_N.iat[largest]),
                    "force_N": float(fx[largest, :2].mean()),
                    "delta_deg": float(fy[largest]),
                    "pred_deg": float(pred[largest]),
                    "first_tick": int(ft.tick_id.iat[ix[0]]),
                    "first_pred_deg": float(pred[ix[0]]),
                    "first_delta_deg": float(fy[ix[0]]),
                }
            )
    row = {k: v for k, v in receipt.items() if k not in ("snapshots", "curve")}
    curve = [{"block": name, "method": method, "seed": seed, **v} for v in receipt["curve"]]
    return row, snapshots, results, curve


def summarize(f):
    d = f.copy()
    d["schedule"] = d.block.map(lambda v: ("full",) if v == "full" else views(v))
    x = d.explode("schedule")
    index = ["schedule", "anchor", "method", "seed", "exposure"]
    cols = ["mae_deg", "after10_deg"]
    grouped = x.groupby([*index, "cell", "station"], as_index=False)[cols].mean()
    plan = (
        grouped[grouped.exposure.eq("familiar")]
        .groupby(index, as_index=False)
        .agg(mae_deg=("mae_deg", "mean"), after10_deg=("after10_deg", "mean"), n=("station", "nunique"))
    )
    if not plan.n.eq(5).all():
        raise ValueError("Missing visit")
    cell = (
        grouped.groupby([*index, "cell"], as_index=False)[cols]
        .mean()
        .groupby(index, as_index=False)
        .agg(mae_deg=("mae_deg", "mean"), after10_deg=("after10_deg", "mean"), n=("cell", "nunique"))
    )
    if not cell.n.eq(3).all():
        raise ValueError("Missing cell")
    a = pd.concat(
        [plan.assign(weighting="five_visits"), cell.assign(weighting="three_cells")], ignore_index=True
    )
    outputs = []
    for col in cols:
        p = a.pivot(
            index=["schedule", "anchor", "seed", "exposure", "weighting"], columns="method", values=col
        )
        p["delta_less_summary"] = p["MLP-Delta"] - p["MLP-Summary"]
        p["history_less_summary"] = p["MLP-History"] - p["MLP-Summary"]
        outputs.append(p.reset_index().assign(metric=col))
    pairs = pd.concat(outputs, ignore_index=True)
    keys = ["schedule", "anchor", "exposure", "weighting", "metric"]
    avg = pairs.groupby(keys, as_index=False).agg(
        **{name: (name, "mean") for name in MODELS},
        delta_less_summary=("delta_less_summary", "mean"),
        d_min=("delta_less_summary", "min"),
        d_max=("delta_less_summary", "max"),
        delta_lower=("delta_less_summary", lambda a: a.lt(0).sum()),
        history_less_summary=("history_less_summary", "mean"),
        h_min=("history_less_summary", "min"),
        h_max=("history_less_summary", "max"),
        history_lower=("history_less_summary", lambda a: a.lt(0).sum()),
        seeds=("seed", "nunique"),
    )
    if not avg.seeds.eq(5).all():
        raise ValueError("Wrong seed pairing")
    return pairs, avg


def review(root, out, dest):
    torch.set_num_threads(1)
    reg = validate_registry(*location(root))
    fx, fy, ft, _ = original(location(root)[0])
    d = ft.split.eq("dev").to_numpy()
    data = (fx[d], fy[d], ft[d].reset_index(drop=True))
    runs = []
    points = []
    visits = []
    curves = []
    for key in roster(reg, SEEDS):
        r, p, v, c = examine(root, out, key, data)
        runs.append(r)
        points.extend(p)
        visits.extend(v)
        curves.extend(c)
    runs = pd.DataFrame(runs)
    points = pd.DataFrame(points)
    visits = pd.DataFrame(visits)
    if (
        len(runs) != 120
        or len(points) != 360
        or len(visits) != 1800
        or runs.code.nunique() != 1
        or points.groupby(["block", "anchor", "seed"]).order_sha256.nunique().max() != 1
        or not runs[runs.block.eq("full")].matched_full_tensors.gt(0).all()
        or points[points.source.ne("parent")].sha256.nunique() != 240
    ):
        raise ValueError("Missing matched evidence")
    pairs, avg = summarize(visits)
    dest.mkdir(parents=True, exist_ok=False)
    for key, table in (
        ("runs", runs),
        ("snapshots", points),
        ("visits", visits),
        ("learning", pd.DataFrame(curves)),
        ("pairs", pairs),
        ("summary", avg),
    ):
        emit(table, dest / (key + ".csv"))
    save_json(
        dest / "verified.json",
        {
            "protocol": PLAN,
            "fit": runs.code.iat[0],
            "review": revision(),
            "branches": 105,
            "additional_updates": 105000,
            "replay_only": 15,
            "replay_updates": 25500,
            "new_snapshots": 240,
            "reload_max_deg": 0,
            "parent": BASE,
            "sha256": {f.name: sha256_file(f) for f in sorted(dest.glob("*.csv"))},
        },
    )
    print(
        avg.query("metric=='mae_deg' and weighting=='five_visits'")[
            ["schedule", "anchor", *MODELS, "delta_less_summary"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "review"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dest", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    a = p.parse_args()
    if a.mode == "train":
        train(a.root, a.out, a.jobs, a.seeds)
    else:
        if a.dest is None:
            p.error("Use a new --dest for the review")
        review(a.root, a.out, a.dest)
