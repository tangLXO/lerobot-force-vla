"""Independently identify the fixed-budget model without even opening a development placement.

The pre-validation probe is deliberately not a policy export. The standard full run stays authoritative.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import revision, save_json
from fv04_data import load_cache
from fv04_static_data import SOURCE, authorized_series, rejected_start, trajectory
from fv04_train import Schedule, epoch_indices, fit_check_arrays, flat, init_seed, tensor_hash, train_step

from lerobot.force_student.fv04 import METHODS, RELATIVE, FeedbackNet, Scales
from lerobot.force_student.pilot_data import sha256_file


def training_material(root):
    x, ys, ledger = [], [], []
    for site, r, grant in islice(authorized_series(root), 16):
        if r["split"] != "train" or int(r["station"][1:]) > 16:
            raise ValueError("Development access in training-only reproduction")
        if r["station"] == "D14":
            entry = rejected_start(root, site, grant)
        else:
            entry, obs, table = trajectory(root, site / r["station"], r, grant)
            if table is not None:
                x.append(obs)
                ys.append(table)
        ledger.append(entry)
    labels = pd.concat(ys, ignore_index=True)
    validate_prefix(labels, ledger)
    return np.concatenate(x), labels.delta_deg.to_numpy(dtype="f4"), labels, ledger


def validate_prefix(labels, ledger):
    allowed = {v["station"] for v in ledger if v["passed"]}
    if (
        len(ledger) != 16
        or {r["station"] for r in ledger} != {f"D{n:02}" for n in range(1, 17)}
        or len({r["run_uid"] for r in ledger}) != 16
        or {r["station"] for r in ledger if not r["passed"]} != {"D03", "D14"}
        or set(labels.station) != allowed
        or labels.session.nunique() != 2
        or not labels.split.eq("train").all()
        or labels.duplicated(["run_uid", "tick_id"]).any()
        or not labels.demo_label_valid.eq(True).all()
        or not labels.controller.eq("fixed_ip").all()
        or labels.groupby("station").size().to_dict()
        != {r["station"]: r["labels"] for r in ledger if r["passed"]}
        or not labels.slot.isin(["A", "B"]).all()
        or not labels.groupby("session").slot.nunique().eq(1).all()
    ):
        raise ValueError("Different training cohort")
    for r in ledger:
        if r["passed"]:
            samples = labels[labels.station == r["station"]]
            if not all(samples[k].eq(r[k]).all() for k in ("run_uid", "session", "target_N", "grasp_uid")):
                raise ValueError("Mismatched training trajectory")


def run_check(x, y, labels, method, dest, *, seed=42):
    """Fit the predetermined 100 passes before any development-dependent LR reduction."""
    cfg = Schedule(method, seed, normalization=RELATIVE)
    init_seed(cfg.seed)
    net = FeedbackNet(method, Scales.fit(x, y, normalization=RELATIVE), normalization=RELATIVE)
    z = net.normalize(torch.from_numpy(x))
    label = (torch.from_numpy(y) - net.offset) / net.scale
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    generator = torch.Generator().manual_seed(100_000 + cfg.seed)
    initial = tensor_hash(flat(net))
    started = time.perf_counter()
    curve = []
    updates = 0
    for epoch in range(1, cfg.minimum + 1):
        net.train()
        order = epoch_indices(labels, cfg, generator)
        for ix in order.split(cfg.batch):
            loss = train_step(net, opt, z.index_select(0, ix), label.index_select(0, ix))
            updates += 1
        if not torch.isfinite(loss):
            raise ValueError("Non-finite fixed-budget fit")
        if epoch % cfg.validation == 0:
            net.eval()
            curve.append(
                {
                    "epoch": epoch,
                    "updates": updates,
                    "order_sha256": tensor_hash(order),
                    "train_mae_deg": float(np.abs(net.predict(x) - y).mean()),
                }
            )
    path = dest / (method + ".pt")
    with path.open("xb") as f:
        torch.save(
            {
                "model": net.state_dict(),
                "optimizer": opt.state_dict(),
                "shuffle_rng": generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "fit_only": True,
                "config": asdict(cfg),
            },
            f,
        )
    return {
        "method": method,
        "updates": updates,
        "curve": curve,
        "seconds": time.perf_counter() - started,
        "initial": initial,
        "tensor_hash": tensor_hash(flat(net)),
        "sha256": sha256_file(path),
    }


def fit(root, dest):
    x, y, labels, ledger = training_material(root)
    dest.mkdir(parents=True, exist_ok=False)
    fit_check_arrays(x, y, labels, {"source": SOURCE}, dest / "fit.json", normalization=RELATIVE)
    result = []
    for method in METHODS:
        row = run_check(x, y, labels, method, dest)
        result.append(row)
        print(method, row["updates"], row["curve"][-1], flush=True)
    save_json(
        dest / "blind.json",
        {
            "code": revision(),
            "models": result,
            "x": tensor_hash(torch.from_numpy(x)),
            "y": tensor_hash(torch.from_numpy(y)),
            "ledger": ledger,
            "operator_qualified_actions": len(x),
        },
    )


def compare(data, dest):
    a = json.loads((dest / "blind.json").read_bytes())
    x, y, meta, info = load_cache(data / "data" / SOURCE)
    train = meta.split.eq("train").to_numpy()
    if (
        a["x"] != tensor_hash(torch.from_numpy(x[train]))
        or a["y"] != tensor_hash(torch.from_numpy(y[train]))
        or [k["method"] for k in a["models"]] != list(METHODS)
    ):
        raise ValueError("Different training inputs")
    table = []
    for r in a["models"]:
        path = dest / (r["method"] + ".pt")
        if sha256_file(path) != r["sha256"]:
            raise ValueError("Unexpected blind weights")
        run = data / "actual" / SOURCE / (r["method"] + "_s42")
        state = torch.load(path, map_location="cpu", weights_only=True)
        budget = torch.load(run / "budget.pt", map_location="cpu", weights_only=True)
        curve = json.loads((run / "curve.json").read_bytes())[: len(r["curve"])]
        if (
            len(curve) != len(r["curve"])
            or any(u["order_sha256"] != v["order_sha256"] for u, v in zip(curve, r["curve"], strict=True))
            or r["updates"] != budget["updates"]
            or set(state["model"]) != set(budget["model"])
            or not all(torch.equal(t, budget["model"][k]) for k, t in state["model"].items())
        ):
            raise ValueError("Mismatch after development exposure")
        table.append(
            {
                "method": r["method"],
                "seed": 42,
                "updates": r["updates"],
                "blind": r["sha256"],
                "budget": sha256_file(run / "budget.pt"),
                "equal_tensors": len(state["model"]),
            }
        )
    save_json(
        dest / "reproduction.json", {"code": revision(), "full_data": info["fingerprint"], "results": table}
    )
    print("Equal post-training tensors", table, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("fit", "compare"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.command == "fit":
        fit(a.root, a.dest)
    else:
        compare(a.root, a.dest)
