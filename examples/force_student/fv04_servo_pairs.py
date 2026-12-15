"""Post-hoc independent replication of soft-contact reversals with a one-factor servo contrast."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import revision, save_json
from fv04_disturbances import Scene, run, spec
from fv04_panel import ARMS, ASSETS, TEACHER, check, read
from fv04_window import score

from lerobot.force_student.contact_simulation import ContactProfile, Trial
from lerobot.force_student.pilot_data import sha256_file

EVENTS = ("none", "build_change", "build_shift", "build_sag", "post_change")


def design():
    # The cached age histogram only sets the readback clock. No recorded force enters the plant.
    cache = ASSETS / "teacher-through-D20/data" / TEACHER
    check(sha256_file(cache / "x.npy") == read(cache / "manifest.json")["sha256"]["x.npy"], "age cache")
    train = pd.read_csv(cache / "labels.csv").split.eq("train")
    ages = np.rint(np.load(cache / "x.npy")[train, 6].astype(float) * 1e9).astype(int)
    check(ages.min() >= 0 and ages.max() < 1_000_000, "D age units")
    rows = []
    for i in range(24):
        rng = np.random.default_rng(2026121626 + 113 * i)
        p = ContactProfile(
            f"R{i:02}",
            "soft",
            "servo",
            rng.uniform(0.21, 0.38),
            rng.uniform(0.01, 0.22),
            rng.uniform(0.03, 0.22),
            rng.uniform(0.28, 0.92),
            rng.uniform(0.045, 0.095),
            int(rng.integers(3, 10)),
            rng.uniform(65, 83),
            rng.uniform(0.003, 0.012),
        )
        slower = replace(p, servo_s=rng.uniform(0.125, 0.23))
        damping = (0.0, 0.003, 0.009)[i % 3]
        for j, loss in enumerate(rng.permutation([0.025, 0.115, 0.14, 0.28, 0.45, 0.65])):
            seed = 890000 + 100 * i + j
            phase = int(rng.integers(300_000, 2_450_000))
            write = int(rng.integers(1_100_000, 4_200_000))
            gap = rng.uniform(3, 11)
            surface = rng.uniform(-246.5, -240.0)
            ramp = int(rng.integers(7, 9))
            trigger = rng.uniform(0.84, 0.96)
            gain = rng.uniform(0.65, 1.5)
            age = int(rng.choice(ages))
            for goal, a, event, prof in product((2.75, 3.0), (age, 14_100_000), EVENTS, (p, slower)):
                rows.append(
                    Scene(
                        Trial(prof, goal, 0, seed),
                        surface,
                        gap,
                        a,
                        phase,
                        write,
                        approach_age_ns=50_000,
                        damping=damping,
                        event=event,
                        threshold=trigger * goal,
                        low_n=loss * goal,
                        ramp=ramp,
                        multiplier=gain,
                    )
                )
    for one, two in zip(rows[::2], rows[1::2], strict=True):
        check(
            one
            == replace(
                two,
                trial=replace(
                    two.trial, profile=replace(two.trial.profile, servo_s=one.trial.profile.servo_s)
                ),
            ),
            "unpaired servo",
        )
    return tuple(rows)


def work(task):
    out, part, m, seed, items = task
    torch.set_num_threads(1)
    f = out / f"{m}_{seed}_{part}.parquet"
    hdr = f.with_suffix(".json")
    if hdr.exists():
        meta = read(hdr)
        check(sha256_file(f) == meta["table"], "servo resume")
        return meta
    t, tape = run(items, m, seed)
    t = score(
        t,
        tape,
        [c.event for c in items],
        np.array([c.ramp for c in items]),
        np.array([c.write_ns for c in items]),
    )
    t["id"] = part * len(t) + np.arange(len(t))
    t["arm"], t["fit"] = m, seed
    t["event"] = [c.event for c in items]
    t["speed"] = ["fast" if c.trial.profile.servo_s < 0.125 else "slow" for c in items]
    t["lag"] = np.where(t.position_age_ms > 1, "old", "D_clock")
    t.to_parquet(f, index=False, compression="zstd")
    meta = {"file": f.name, "table": sha256_file(f), "n": len(t)}
    save_json(hdr, meta)
    return meta


def main(out, jobs, resume):
    start = time.perf_counter()
    rows = design()
    if resume:
        protocol = read(out / "protocol.json")
        check(
            protocol["code"] == revision() and protocol["layout"] == sha256_file(out / "layout.parquet"),
            "resume",
        )
    else:
        out.mkdir(parents=True, exist_ok=False)
        spec(rows).to_parquet(out / "layout.parquet", index=False)
        protocol = {
            "code": revision(),
            "layout": sha256_file(out / "layout.parquet"),
            "jobs": jobs,
            "physical": False,
        }
        save_json(out / "protocol.json", protocol)
    tasks = [(out, i, m, s, rows[i * 1440 : (i + 1) * 1440]) for i in range(4) for m, s in ARMS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records = []
        for rec in pool.map(work, tasks):
            records.append(rec)
            if len(records) % 14 == 0:
                print(len(records), "/", len(tasks), round(time.perf_counter() - start, 1), flush=True)
    save_json(out / "index.json", {**protocol, "receipts": records, "seconds": time.perf_counter() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    main(**vars(parser.parse_args()))
