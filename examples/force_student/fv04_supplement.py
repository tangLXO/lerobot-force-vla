"""Run the registered offline supplement. Existing trials are never overwritten."""

from __future__ import annotations

import argparse
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import fv04_bench as bench
import fv04_response as response
import numpy as np
import pandas as pd
import torch
from fv04_disturbances import ANCHORS, EVENTS, ON, contacts, controller, run, scenes, spec
from fv04_panel import ARMS, CLASSIC, MLPS, calibration, check, emit, model, original, read
from fv04_window import score
from stage8_feedback_protocol import SETTINGS

from lerobot.force_student.contact_simulation import Trial
from lerobot.force_student.pilot_data import sha256_file

PARTS = {"original": 1, "age": 1, "main": 12, "anchor": 1, "legacy": 1}


def source96(root, m, seed):
    path = root / "original"
    rec = next(r for r in read(path / "index.json")["receipts"] if (r["arm"], r["fit"]) == (m, seed))
    file = path / f"{m}_{seed}"
    for ext, key in ((".npz", "arrays_sha"), (".csv", "rows_sha")):
        check(sha256_file(file.with_suffix(ext)) == rec[key], "96 trace")
    with np.load(file.with_suffix(".npz")) as f:
        return pd.read_csv(file.with_suffix(".csv")), dict(f)


def age_job(root, m, seed, age):
    t, tape = source96(root, m, seed)
    _, items = original()
    if age:
        idx = np.flatnonzero(t.position_age_ms.to_numpy() > 0.051)
        adjusted = tuple(replace(items[i], age_ns=50_000, approach_age_ns=items[i].age_ns) for i in idx)
        group = "adaptive" if m == "A" else "fixed"
        net = model(m, seed) if m in MLPS else None
        b, a = response.rollout(adjusted, group, CLASSIC.get(m), calibration(), net=net)
        for key in ("reset_force_N", "reset_delta", "first_feedback_N", "first_decision_ms"):
            check(np.allclose(t.loc[idx, key], b[key], rtol=0, atol=1e-10), key)
        for key in b.columns:
            if key != "case":
                t.loc[idx, key] = b[key].to_numpy()
        for key, array in a.items():
            if key in ("active", "measured", "delta", "proposed"):
                tape[key][:, idx] = array
            else:
                tape[key][idx] = array
    t = score(t, tape, ["build_change"] * 96, 6, 2_600_000)
    t["stage"] = "build"
    t["event"] = "build_change"
    t["id"] = t.case
    return t, tape


def old_five(m, seed):
    cases = []
    for i, (p, _, _) in enumerate(contacts()):
        if i % 3 == 0:
            for target, sign, r in product((2, 2.5, 3), (-1, 0, 1), range(5)):
                cases.append(Trial(p, float(target), sign, 830000 + 100 * i + r))
    t, tape = bench.rollout(cases, controller(m, seed, len(cases)), traces=True)
    # The old force_set column assumes training at 3 N and 5 N. Preserve it only as a legacy label.
    t = t.rename(columns={"force_set": "legacy_force_set", "contact": "split", "profile": "contact"})
    t["id"] = t.case
    return t, tape


def inputs(batch, part):
    if batch == "anchor":
        return scenes([i for i, (p, _, _) in enumerate(contacts()) if p.family == "soft"], field=True)
    return scenes(range(4 * part, 4 * (part + 1)))


def verify_pairing(items, tape):
    # Feature budgets and complete trajectories up to (not including) the onset of each disturbance.
    n = len(EVENTS)
    idx = np.arange(len(items))
    base = idx - idx % n
    j0 = tape["dynamic_transition"] - tape["onset"] - 1
    prefix = np.where(tape["dynamic_transition"] < 0, 1200, j0)
    ref = tape["raw"][base]
    mask = np.arange(1200) < prefix[:, None]
    check(np.array_equal(tape["raw"][mask], ref[mask]), "unmatched pre-event native history")
    earlier = np.arange(150)[:, None] * 8 < np.where(
        tape["dynamic_transition"] >= 0, tape["dynamic_transition"], 1200
    )
    for key in ("delta", "proposed"):
        check(np.array_equal(tape[key][earlier], tape[key][:, base][earlier]), "unmatched controls")
    check(np.array_equal(tape["onset"], tape["onset"][base]), "prefix clock")
    check(np.array_equal(tape["measured"][0], tape["measured"][0, idx - idx % (2 * n)]), "age altered reset")
    # At a displacement edge the paired trajectories still have identical q and noise.
    for pos, sign in ((6, -1), (7, 1)):
        sub = idx[pos::n]
        sub = sub[tape["dynamic_transition"][sub] == ON]
        jump = (tape["raw"][sub, j0[sub]] - ref[sub, j0[sub]]).mean(1)
        check((sign * jump >= -1e-6).all(), "wrong pulse polarity")


def fresh(m, seed, batch, part):
    items = inputs(batch, part)
    t, tape = run(items, m, seed)
    if batch == "main":
        verify_pairing(items, tape)
    t = score(
        t,
        tape,
        [c.event for c in items],
        np.array([c.ramp for c in items]),
        np.array([c.write_ns for c in items]),
    )
    t["id"] = np.arange(len(items)) + len(items) * part
    return t, tape


def job(arg):
    start = time.perf_counter()
    torch.set_num_threads(1)
    root, out, m, seed, batch, part = arg
    file = out / f"{batch}_{part:02}_{m}_{seed}"
    if file.with_suffix(".json").exists():
        entry = read(file.with_suffix(".json"))
        for ext in ("parquet", "npz"):
            check(sha256_file(file.with_suffix("." + ext)) == entry[ext], "partial output mismatch")
        return entry
    if batch in ("original", "age"):
        t, tape = age_job(root, m, seed, batch == "age")
    elif batch == "legacy":
        t, tape = old_five(m, seed)
    else:
        t, tape = fresh(m, seed, batch, part)
    t = t.assign(arm=m, fit=seed, batch=batch, shard=part)
    t.to_parquet(file.with_suffix(".parquet"), index=False)
    # Keep complete native samples/control histories locally. The repository receives derived ledgers.
    np.savez_compressed(file.with_suffix(".npz"), **tape)
    rec = {
        "batch": batch,
        "part": part,
        "arm": m,
        "seed": seed,
        "rows": len(t),
        "file": file.name,
        "seconds": time.perf_counter() - start,
        "npz": sha256_file(file.with_suffix(".npz")),
        "parquet": sha256_file(file.with_suffix(".parquet")),
    }
    bench.save_json(file.with_suffix(".json"), rec)
    return rec


def allocation(out):
    rows = []
    for batch in ("main", "anchor"):
        for i in range(PARTS[batch]):
            z = spec(inputs(batch, i))
            z["id"] = len(z) * i + np.arange(len(z))
            rows.append(z.assign(batch=batch, shard=i))
    layout = pd.concat(rows, ignore_index=True)
    check(not layout.duplicated(["batch", "id"]).any(), "duplicate scenarios")
    layout.to_parquet(out / "layout.parquet", index=False)
    emit(layout.drop_duplicates("name")[[*layout.columns[:11], "damping", "block"]], out / "profiles.csv")
    anchors = []
    v = pd.read_csv(bench.TASK / "pair/fixed_position_attempts.csv")
    d = pd.read_csv(bench.TASK / "teacher/field/teacher_windows.csv")
    for name, (hi, lo, ramp) in ANCHORS.items():
        data = v if name == "V13" else d
        r = data.loc[data.station == name].iloc[0]
        check(
            np.allclose((hi, lo), (r.dip_from_N, r.dip_to_N), rtol=0, atol=1e-8)
            and round((r.dip_end_ms - r.dip_begin_ms) / 2.5) == ramp,
            "stationary anchor mismatch",
        )
        anchors.append(
            r[
                [
                    "station",
                    "impulse_drop20_N",
                    "dip_from_N",
                    "dip_to_N",
                    "dip_begin_ms",
                    "dip_end_ms",
                    "approx_dip_motion_deg",
                    "band",
                    "complete",
                    "passed",
                ]
            ]
        )
    emit(pd.DataFrame(anchors), out / "anchors.csv")


def main(root, jobs, resume):
    start = time.perf_counter()
    torch.set_num_threads(1)
    old = read(root / "original/index.json")
    check(len(old["receipts"]) == len(ARMS), "replicate original first")
    out = root / "expanded"
    manifest = out / "protocol.json"
    if resume:
        protocol = read(manifest)
        check(
            protocol["code"] == bench.revision()
            and protocol["layout"] == sha256_file(out / "layout.parquet"),
            "mismatched restart",
        )
    else:
        out.mkdir(parents=True, exist_ok=False)
        allocation(out)
        protocol = {
            "code": bench.revision(),
            "previous": sha256_file(root / "original/index.json"),
            "weights": old["weights"],
            "adaptive_reference": calibration(),
            "arms": ARMS,
            "layout": sha256_file(out / "layout.parquet"),
            "legacy": asdict(SETTINGS),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": torch.__version__,
            "jobs": jobs,
            "physical": False,
        }
        bench.save_json(manifest, protocol)
    check(sha256_file(root / "original/checkpoints.csv") == protocol["weights"], "different weights")
    tasks = [(root, out, m, s, b, p) for b, n in PARTS.items() for p in range(n) for m, s in ARMS]
    receipts = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for r in pool.map(job, tasks):
            receipts.append(r)
            if len(receipts) % 14 == 0:
                print(
                    r["file"],
                    len(receipts),
                    "/",
                    len(tasks),
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
    bench.save_json(
        out / "index.json",
        {
            "code": bench.revision(),
            "protocol": sha256_file(manifest),
            "seconds": time.perf_counter() - start,
            "receipts": receipts,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--jobs", type=int, default=7)
    cli.add_argument("--resume", action="store_true")
    main(**vars(cli.parse_args()))
