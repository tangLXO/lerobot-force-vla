"""Post-Hoc D-batch split study. No device, deployment, simulated plant or reconstructed supervision."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_bench import revision, save_json
from fv04_data import checked_cache, load_cache
from fv04_regrasp_report import emit
from fv04_train import Schedule, fit, replay

from lerobot.force_student.fv04 import METHODS, RELATIVE
from lerobot.force_student.pilot_data import sha256_file

BASE = "58cb409e6f80867e00efd04d895c08cb916f79b918994a4a42cb5f1cbe1293cb"
PROTOCOL = "37a187e933c6ec7040f09c7d29f363f3309a57d5"
SOURCE = "supported_teacher_25"
SETS = ("AA", "AB", "BA", "BB")
DEV = {"A2": ("D18", "D24"), "A3": ("D17", "D23"), "B2": ("D19",)}
STUDENTS = (*METHODS, "MLP-Delta")
SEEDS = tuple(range(42, 47))
FILES = ("attempts.csv", "audit.json")


def original(data):
    x, y, t, r = load_cache(data / "data" / SOURCE)
    if r["fingerprint"] != BASE or r["counts"] != {"train": 2080, "dev": 745} or len(r["runs"]) != 19:
        raise ValueError("Expected the adjudicated pre-D21 development snapshot")
    return x, y, t, r


def allocation(ledger):
    """Keep entire eligible demonstrations. Both goals must be present, and each has three recordings."""
    table = pd.DataFrame(ledger["runs"])
    slots = table[table.split.eq("train")]
    groups = slots.groupby(["instance", "target_N"], sort=False).station.agg(tuple).to_dict()
    if {f"{k}{int(n)}": len(v) for (k, n), v in groups.items()} != {"A2": 3, "A3": 4, "B2": 4, "B3": 3}:
        raise ValueError("Unexpected cell sizes")
    reg = {}
    for rule in ("first", "last"):
        for combo in SETS:
            name = combo if rule == "first" or combo == "AB" else combo + "-last"
            cells = tuple(f"{k}{n}" for n, k in enumerate(combo, 2))
            train = []
            for n, k in enumerate(combo, 2):
                g = groups[k, n]
                train.extend(g[:3] if rule == "first" else g[-3:])
            validate = [s for c in DEV if c in cells for s in DEV[c]]
            query = [s for c in DEV if c not in cells for s in DEV[c]]
            if (
                len(set(train + validate + query)) != 11
                or not validate
                or not query
                or set(validate + query) != set(table.loc[table.split.eq("dev"), "station"])
            ):
                raise ValueError("Overlapping or missing recording")
            block = {"combo": combo, "train": train, "validation": validate, "holdout": query}
            if name in reg and reg[name] != block:
                raise ValueError("Shared subset changed")
            reg[name] = block
    if len(reg) != 7 or len({tuple(b["train"]) for b in reg.values()}) != 7:
        raise ValueError("Incorrect reuse")
    return reg


def split_paths(dest, key):
    root = dest / "splits" / key
    return root, root / "data" / SOURCE


def confirm_view(cache, x, y, labels, part, base):
    u, v, table, meta = load_cache(cache)
    if meta["scope"] != part or meta["parent"] != BASE or meta["protocol"] != PROTOCOL:
        raise ValueError("Not a registered D subset")
    known = part["train"] + part["validation"]
    active = labels.station.isin(known)
    old = labels[active].reset_index(drop=True)
    np.testing.assert_array_equal(u, x[active])
    np.testing.assert_array_equal(v, y[active])
    keys = [
        "station",
        "episode_uid",
        "split",
        "session",
        "tick_id",
        "anchor_ns",
        "write_ns",
        "grasp_uid",
        "phase",
    ]
    pd.testing.assert_frame_equal(table[keys], old[keys])
    seen = table[table.split == "train"]
    new = table[table.split == "dev"]
    if (
        not 889 <= len(seen) <= 894
        or set(seen.station) != set(part["train"])
        or set(new.station) != set(part["validation"])
        or set(table.station).intersection(part["holdout"])
        or set(new.session).intersection(seen.session)
        or seen.groupby("target_N").station.nunique().to_dict() != {2: 3, 3: 3}
        or not all(
            (k, int(n)) in set(zip(seen.slot, seen.target_N, strict=True))
            for k, n in new[["slot", "target_N"]].drop_duplicates().itertuples(index=False, name=None)
        )
        or meta["runs"] != [r for r in base["runs"] if r["station"] in known]
    ):
        raise ValueError("Improper fit scope")
    return meta


def prepare(data, dest):
    x, y, t, ledger = original(data)
    plan = allocation(ledger)
    dest.mkdir(parents=True, exist_ok=False)
    registry = {}
    panel = []
    for key, part in plan.items():
        root, cache = split_paths(dest, key)
        root.mkdir(parents=True)
        for name in FILES:
            (root / name).write_bytes((data / name).read_bytes())
        known = part["train"] + part["validation"]
        info = {k: ledger[k] for k in ["attempt_table", "audit", "selection_rule", "source"]}
        info.update(
            parent=BASE,
            scope=part,
            protocol=PROTOCOL,
            runs=[r for r in ledger["runs"] if r["station"] in known],
        )
        sel = t.station.isin(known)
        checked_cache(cache, x[sel], t[sel], info)
        m = confirm_view(cache, x, y, t, part, ledger)
        registry[key] = {
            "scope": part,
            "fingerprint": m["fingerprint"],
            "manifest": sha256_file(cache / "manifest.json"),
            "counts": m["counts"],
        }
        for role in ["train", "validation", "holdout"]:
            for s in part[role]:
                frame = t[t.station.eq(s)]
                panel.append(
                    {
                        "block": key,
                        "role": role,
                        "station": s,
                        "instance": frame.slot.iat[0],
                        "target_N": int(frame.target_N.iat[0]),
                        "rows": len(frame),
                        "fingerprint": m["fingerprint"],
                    }
                )
    emit(pd.DataFrame(panel), dest / "splits.csv")
    save_json(
        dest / "registry.json",
        {
            "code": revision(),
            "parent": BASE,
            "protocol": PROTOCOL,
            "sets": registry,
            "split_hash": sha256_file(dest / "splits.csv"),
        },
    )
    for k, v in registry.items():
        print(k, v["counts"], v["scope"])


def validate_registry(data, dest):
    x, y, t, base = original(data)
    plan = allocation(base)
    r = json.loads((dest / "registry.json").read_bytes())
    if (
        set(r["sets"]) != set(plan)
        or r["parent"] != BASE
        or r["protocol"] != PROTOCOL
        or r["split_hash"] != sha256_file(dest / "splits.csv")
    ):
        raise ValueError("Changed study labels")
    for key, part in plan.items():
        cache = split_paths(dest, key)[1]
        item = r["sets"][key]
        if item["scope"] != part or item["manifest"] != sha256_file(cache / "manifest.json"):
            raise ValueError("Subset membership changed")
        meta = confirm_view(cache, x, y, t, part, base)
        if item["fingerprint"] != meta["fingerprint"] or item["counts"] != meta["counts"]:
            raise ValueError("Mismatched data")
    return r


def task_dir(dest, key, method, seed):
    return dest / "models" / key / f"{method}_s{seed}"


def execute(dest, key, method, seed, mode, resume):
    cache = split_paths(dest, key)[1]
    path = task_dir(dest, key, method, seed)
    if mode == "train":
        result = fit(cache, path, Schedule(method, seed, normalization=RELATIVE), resume=resume)
        if result["stop"] != "plateau_after_reduction" or result["budget"]["updates"] != 700:
            raise ValueError("Training convergence or planned budget changed")
        return result["last"]["updates"]
    if (path / "reload.json").exists() and not resume:
        raise ValueError("Existing independent reload evidence")
    replay(cache, path)
    return 3


def tasks(registry, seeds=SEEDS):
    for seed in seeds:
        for key in registry["sets"]:
            for method in STUDENTS:
                yield key, method, seed


def run(mode, data, dest, seeds, jobs, resume):
    if mode == "prepare":
        prepare(data, dest)
        return
    r = validate_registry(data, dest)
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds).issubset(SEEDS):
        raise ValueError("Unexpected paired seed")
    jobs_to_run = list(tasks(r, seeds))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = {pool.submit(execute, dest, *cfg, mode, resume): cfg for cfg in jobs_to_run}
        total = 0
        for i, k in enumerate(as_completed(results), 1):
            total += k.result()
            print("complete", mode, i, "of", len(results), results[k], "cumulative", total, flush=True)
    print("total", mode, len(jobs_to_run), total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "train", "reload"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    run(**vars(p.parse_args()))
