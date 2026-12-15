"""Verified, frozen FV04 panel and original loading comparison. File inputs only."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import fv04_response as response
import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, TASK, revision, save_json
from fv04_data import load_cache
from fv04_evaluate import checkpoint
from fv04_response_guard import ADAPT_SHA

from lerobot.force_student.fv04 import RELATIVE, TARGET, Scales, load_policy
from lerobot.force_student.pilot_data import sha256_file

ASSETS = ROOT / "outputs/fv04"
TEACHER = "supported_teacher_25"
CLASSIC = {"T": (2.0, 25.0), "F": (0.5, 18.0), "A": (0.5, 12.0)}
MLPS = {
    "SimS": "MLP-Summary",
    "SimH": "MLP-History",
    "DS": "MLP-Summary",
    "DH": "MLP-History",
    "DD": "MLP-Delta",
}
SEEDS = tuple(range(42, 47))
ARMS = [(m, 0) for m in CLASSIC] + [(m, s) for m in MLPS for s in SEEDS]
GUARD = ASSETS / "bottles/response-guard-v2"
DEV = ASSETS / "bottles/response-dev"
BASE = "b8c0b1563de745afd8895e9b2ad041b46a3e07a5"


def read(path):
    return json.loads(path.read_bytes())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def emit(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n", float_format="%.15g")


@lru_cache
def calibration():
    index = read(GUARD / "index.json")
    tune = GUARD / "gains.json"
    check(sha256_file(tune) == index["files"]["gains.json"], "gains")
    selected = read(tune)["selected"]
    path = DEV / "adaptive.json"
    check(sha256_file(path) == ADAPT_SHA, "calibration")
    ref = selected["reference"]
    check(
        selected["fixed"] == list(CLASSIC["F"])
        and selected["adaptive"] == list(CLASSIC["A"])
        and read(path) == {"schema": "b601.adaptive_ip/1", **asdict(response.estimate_config(ref))},
        "gain or estimator mismatch",
    )
    return ref


@lru_cache
def registry():
    runs = {}
    for table, prefix in (
        ("tables", ASSETS),
        ("teacher/fits", ASSETS / "teacher-through-D20"),
        ("teacher/diff", ASSETS / "teacher-through-D20"),
    ):
        for row in pd.read_csv(TASK / table / "runs.csv").itertuples():
            if row.group not in ("aligned/open_b", f"actual/{TEACHER}", f"diff_actual/{TEACHER}"):
                continue
            for key, method in MLPS.items():
                if row.method == method and (row.group == "aligned/open_b") == key.startswith("Sim"):
                    check((key, row.train_seed) not in runs, "duplicate checkpoint")
                    runs[key, row.train_seed] = (prefix / row.root, row)
    check(set(runs) == set(ARMS[3:]), "unexpected roster")
    return runs


@lru_cache(maxsize=6)
def model(m, seed):
    folder, row = registry()[m, seed]
    path, sig = checkpoint(folder.parent, folder.name, "best")
    check(sig == row.best_sha256 and row.best_max_reload_deg == 0, "registry vs local SHA")
    net, _, info = load_policy(path)
    check(
        info["fingerprint"] == row.data_sha256
        and info["engine"] == row.engine_sha256
        and info["epoch"] == row.best_epoch
        and info["updates"] == row.best_updates
        and info["seed"] == seed
        and net.method == MLPS[m]
        and row.sampler == "shuffle"
        and info["source"] == ("open_b" if m.startswith("Sim") else TEACHER)
        and net.normalization == RELATIVE == row.normalization,
        "checkpoint provenance",
    )
    return net


def audit(out):
    # Keep the offline controller imports minimal in spawned simulation workers.
    from fv04_real_owner import verify

    calibration()
    rows = []
    for sim in (True, False):
        cache = ASSETS / ("aligned_clock/data/open_b" if sim else f"teacher-through-D20/data/{TEACHER}")
        x, y, labels, source = load_cache(cache)
        train = labels.split.eq("train").to_numpy()
        check(np.array_equal(x[:, TARGET], labels.target_N.to_numpy(dtype=x.dtype)), "target substitution")
        if sim:
            check(source["gains"] == [2, 25] and source["teacher"] == "reference_B", "sim law")
        else:
            check(
                set(labels.gain_source) == {"ForceTeacher_2_25"}
                and labels.demo_label_valid.all()
                and not set(labels.station) & {"D03", "D20"}
                and np.allclose(
                    y, labels.close_sign * (labels.q_sent_raw_deg - labels.q_prev_raw_deg), atol=1e-6
                ),
                "real labels",
            )
        scales = Scales.fit(x[train], y[train], normalization=RELATIVE)
        for m, seed in ARMS[3:]:
            if m.startswith("Sim") != sim:
                continue
            folder, row = registry()[m, seed]
            net = model(m, seed)
            check(
                row.data_sha256 == source["fingerprint"]
                and train.sum() == row.training_rows
                and (~train).sum() == row.dev_rows,
                "training split",
            )
            if not sim and seed == 42:
                check(verify(folder.parent, MLPS[m], row.data_sha256)[1] == row.best_sha256, "Owner identity")
            if sim:
                check(
                    response.load(ASSETS, "aligned/open_b", MLPS[m], seed)[1] == row.best_sha256, "V identity"
                )
            for attr in ("mean", "std", "offset", "scale"):
                check(torch.equal(getattr(net, attr), torch.as_tensor(getattr(scales, attr))), attr)
            probe = x[~train][:128]
            with torch.no_grad():
                z = net.normalize(torch.from_numpy(probe))
                decoded = net.action(z).flatten() * np.float32(scales.scale) + np.float32(scales.offset)
                check(np.array_equal(net.predict(probe), decoded.numpy()), "action decode")
            rows.append(
                {
                    "arm": m,
                    "seed": seed,
                    "method": net.method,
                    "relative_path": folder.relative_to(ASSETS).as_posix(),
                    "best_sha256": row.best_sha256,
                    "cache": row.data_sha256,
                    "training": row.fit_commits,
                    "epoch": row.best_epoch,
                    "updates": row.best_updates,
                    "normalization": row.normalization,
                    "offset_deg": float(net.offset),
                    "scale_deg": float(net.scale),
                    "slots": int(net.gate.sum()),
                    "unit": source["unit"],
                    "sign": "positive_close",
                    "train_n": int(train.sum()),
                    "dev_n": int((~train).sum()),
                    "train_N": str(np.unique(x[train, TARGET]).tolist()),
                    "dev_N": str(np.unique(x[~train, TARGET]).tolist()),
                    "decode_max_abs_deg": 0,
                }
            )
    emit(pd.DataFrame(rows), out / "checkpoints.csv")


def original():
    all_cases = response.cases("evaluation")
    indices = [
        i
        for i, c in enumerate(all_cases)
        if c.trial.target_n == 3 and 0 < response.EXTRA[int(c.trial.profile.name[-2:])][4] <= 3
    ]
    check(len(indices) == 96, "original denominator")
    return np.asarray(indices), tuple(all_cases[i] for i in indices)


def archived(m, seed, indices):
    if m == "T":
        base, file, ledger = DEV, "original_B_original_B_0", "complete.json"
    else:
        alias = {"F": "fixed_joint_0", "A": "adaptive_joint_0"}.get(m)
        file = "loading_" + (alias or f"aligned_open_b_{MLPS[m]}_{seed}")
        base, ledger = GUARD, "index.json"
    rec = next(r for r in read(base / ledger)["receipts"] if r["name"] == file)
    for suffix, k in (("csv", "scores"), ("npz", "arrays")):
        check(sha256_file(base / f"{file}.{suffix}") == rec[k if m == "T" else suffix], file)
    df = pd.read_csv(base / f"{file}.csv").iloc[indices].reset_index(drop=True)
    check((df.goal_N == 3).all() and df.transition_N.between(0.01, 3).all(), "wrong archive")
    if m in MLPS:
        check(rec["source"] == registry()[m, seed][1].best_sha256, "original weight")
    with np.load(base / f"{file}.npz", allow_pickle=False) as archive:
        tape = {
            k: array[:, indices] if k in ("active", "measured", "delta", "proposed") else array[indices]
            for k, array in archive.items()
        }
    return df, tape, rec


def validate_seed42(m, rows, tape, items, seed):
    # Replicate just the two published seed-42 results. Other old arms directly reuse their traces.
    replica, a = response.rollout(items, "aligned/open_b", None, calibration(), net=model(m, seed))
    for key in ("passed", "field_band_pass", "trigger_raw", "end_stable", "complete"):
        check(np.array_equal(replica[key], rows[key]), f"replica {key}")
    check(replica.passed.sum() == (24 if m == "SimS" else 0) and replica.end_stable.all(), "published counts")
    return {
        k: float(np.max(abs(a[k].astype(float) - tape[k].astype(float))))
        for k in ("raw", "delta", "reference", "q", "valid", "proposed", "active")
    }


def old_job(job):
    m, seed, out = job
    torch.set_num_threads(1)
    indices, items = original()
    ref = calibration()
    sig = {}
    diffs = {}
    if m.startswith("D"):
        rows, tape = response.rollout(items, m, None, ref, net=model(m, seed))
        rows["case"] = indices
    else:
        rows, tape, sig = archived(m, seed, indices)
        if m.startswith("Sim") and seed == 42:
            diffs = validate_seed42(m, rows, tape, items, seed)
    check(
        np.array_equal(rows.case, indices) and np.array_equal(rows.trigger_raw, tape["dynamic_transition"]),
        "legacy IDs",
    )
    band = (
        (abs(tape["raw"].astype(float).mean(2) - 3)[:, :-1] <= 0.25)
        & tape["valid"][:, :-1]
        & tape["valid"][:, 1:]
    ).sum(1) / 1200
    check(np.allclose(band, rows.band, rtol=0, atol=1e-12), "legacy native score")
    file = out / f"{m}_{seed}"
    rows = rows.loc[:, :"max_fall_N"].assign(arm=m, fit=seed)
    emit(rows, file.with_suffix(".csv"))
    np.savez_compressed(file.with_suffix(".npz"), **tape)
    return {
        "arm": m,
        "fit": seed,
        "passed": int(rows.passed.sum()),
        "stable": int(rows.end_stable.sum()),
        "rows_sha": sha256_file(file.with_suffix(".csv")),
        "arrays_sha": sha256_file(file.with_suffix(".npz")),
        "archive": sig,
        "replicated_max_abs": diffs,
    }


def main(out, jobs):
    start = time.perf_counter()
    out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    audit(out)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        receipts = list(pool.map(old_job, [(m, s, out) for m, s in ARMS]))
    save_json(
        out / "index.json",
        {
            "code": revision(),
            "base": BASE,
            "seconds": time.perf_counter() - start,
            "weights": sha256_file(out / "checkpoints.csv"),
            "receipts": receipts,
        },
    )
    print([(r["arm"], r["fit"], r["passed"], r["stable"]) for r in receipts], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=6)
    main(**vars(cli.parse_args()))
