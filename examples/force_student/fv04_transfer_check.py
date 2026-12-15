"""One frozen follow-up on slower simulated contact. Also run the separate public B replication."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, TASK, revision, save_json
from fv04_fast import CFG, Start, baseline, design, run
from fv04_fast_eval import CLASSICS, CORRECTED, EXTRA, PRIMARY, load, tuning
from fv04_stress import stress_inputs

from lerobot.force_student.contact_simulation import RAW_NS, ContactProfile, Trial
from lerobot.force_student.fv04 import METHODS
from lerobot.force_student.pilot_data import sha256_file

B = "aligned/open_b"
LOCK = TASK / "TRANSFER_CHECK.json"
# k, curvature, relaxation fraction/time, servo time, motor delay (native periods), velocity and noise.
PROFILES = (
    (0.39, 0.11, 0.14, 0.58, 0.074, 4, 42, 0.008),
    (0.46, 0.08, 0.11, 0.76, 0.156, 5, 60, 0.012),
    (0.525, 0.18, 0.06, 0.43, 0.209, 4, 48, 0.006),
    (0.59, 0.24, 0.16, 0.48, 0.107, 7, 50, 0.004),
    (0.64, 0.12, 0.08, 0.82, 0.176, 6, 57, 0.009),
    (0.70, 0.05, 0.19, 0.85, 0.229, 4, 47, 0.018),
    (0.76, 0.21, 0.14, 0.32, 0.134, 7, 62, 0.012),
    (0.825, 0.17, 0.12, 0.52, 0.067, 4, 50, 0.014),
    (0.90, 0.13, 0.05, 0.63, 0.185, 6, 56, 0.009),
    (0.98, 0.22, 0.08, 0.41, 0.115, 3, 59, 0.005),
    (1.07, 0.08, 0.11, 0.74, 0.221, 8, 51, 0.008),
    (1.16, 0.19, 0.18, 0.57, 0.086, 6, 45, 0.015),
)
FILES = (
    "examples/force_student/fv04_transfer_check.py",
    "examples/force_student/fv04_fast.py",
    "examples/force_student/fv04_fast_eval.py",
    "examples/force_student/fv04_workspace.py",
    "examples/force_student/fv04_bench.py",
    "examples/force_student/stage8_feedback_protocol.py",
    "examples/force_student/stage8_feedback.py",
    "examples/force_student/fv04_stress.py",
    "examples/force_student/fv04_evaluate.py",
    "examples/force_student/stage9a_benchmark.py",
    "examples/force_student/stage7_contact.py",
    "src/lerobot/force_student/contact_simulation.py",
    "src/lerobot/force_student/fv04.py",
    "src/lerobot/force_student/multiscale_feedback.py",
    "src/lerobot/force_student/portable_feedback.py",
    "src/lerobot/force_student/model.py",
)


def followup():
    cases = []
    for i, p in enumerate(PROFILES):
        profile = ContactProfile(f"held_{i:02}", "soft" if p[0] < 0.8 else "firm", "new_slow", *p)
        for f, gap, noise, pulse in itertools.product((2.5, 4.5, 5.0), (4.5, 13.5), range(4), (-1, 0, 1)):
            seed = 23871 + noise
            gen = np.random.default_rng(840050 + seed + i * 4000 + int(gap * 100))
            contact = float(gen.uniform(-242.0, -182.0))
            phase = int(gen.integers(350_000, 2_450_000))
            lag = int(gen.integers(1_250_000, 4_500_000))
            if phase + lag >= p[5] * RAW_NS:
                raise ValueError("Invalid response clock")
            age = (40_000, 650_000, 5_500_000, 14_600_000)[(noise + i + int(gap < 5)) % 4]
            cases.append(Start(Trial(profile, f, pulse, seed), contact, gap, age, phase, lag))
    return tuple(cases)


def suite(mode):
    if mode == "followup":
        return followup()
    if mode == "stress":
        return stress_inputs()
    if mode == "check":
        return design("check")
    raise ValueError("Invalid development check")


def choices(mode):
    groups = [*CORRECTED, B] if mode == "followup" else [B]
    common = [("classic", k, 0) for k in CLASSICS] + [("pilot", "MLP-Summary", 42)]
    if mode == "stress":
        # Keep all five seeds/methods of the 2/50 reference paired with all five B seeds.
        groups = [CORRECTED[0], B]
    return (common if mode == "followup" else []) + list(itertools.product(groups, METHODS, PRIMARY + EXTRA))


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def spec(root, mode):
    data = suite(mode)
    path = tuning(root, "check")
    conf = json.loads(path.read_bytes())
    entries = []
    for group, method, seed in choices(mode):
        if method in CLASSICS:
            tag = {"original_A": [2.5, 12.0], "original_B": [2.0, 25.0]}.get(method)
            if not tag:
                tag = conf[method]["pair"]
            checksum = sha({"method": method, "gains": tag, "settings": sha256_file(path)})
        else:
            _, checksum = load(root, group, method, seed)
            tag = None
        entries.append({"group": group, "method": method, "seed": seed, "sha256": checksum, "gains": tag})
    return {
        "mode": mode,
        "settings": asdict(CFG),
        "cases": len(data),
        "cases_sha256": sha([asdict(t) for t in data]),
        "controller_config": sha256_file(path),
        "profiles": list(map(list, PROFILES)) if mode == "followup" else [],
        "implementations": {
            f: hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in FILES
        },
        "policies": entries,
    }


def worker(job):
    root, out, mode, candidate, code = job
    torch.set_num_threads(1)
    cases = suite(mode)
    group, method, seed = (candidate[k] for k in ("group", "method", "seed"))
    tag = group.replace("/", "_") + f"_{method}_{seed}"
    file = out / tag
    if method in CLASSICS:
        path = tuning(root, mode)
        if (
            sha({"method": method, "gains": candidate["gains"], "settings": sha256_file(path)})
            != candidate["sha256"]
        ):
            raise ValueError("Different control parameters after registration")
        conf = json.loads(path.read_bytes())
        kind = "adaptive" if method == "adaptive" else "fixed"
        frame, arrays = baseline(cases, kind, candidate["gains"], conf["reference"], trace=True)
    else:
        net, digest = load(root, group, method, seed)
        if digest != candidate["sha256"]:
            raise ValueError("Different policy after registration")
        frame, arrays = run(cases, net.predict_batch, trace=True)
    frame = frame.assign(group=group, method=method, train_seed=seed, weight=candidate["sha256"])
    np.savez_compressed(file.with_suffix(".npz"), **arrays)
    frame.to_csv(file.with_suffix(".csv"), index=False)
    entry = {
        **candidate,
        "name": tag,
        "n": len(frame),
        "code": code,
        "csv": sha256_file(file.with_suffix(".csv")),
        "trace": sha256_file(file.with_suffix(".npz")),
    }
    save_json(file.with_suffix(".json"), entry)
    print(
        mode,
        tag,
        len(frame),
        int(frame.stops.sum()),
        int(frame.passed.sum()),
        round(frame.mae_N.mean(), 6),
        flush=True,
    )
    return entry


def execute(root, mode, jobs):
    torch.set_num_threads(1)
    code = revision()
    plan = spec(root, mode)
    out = root / "open" / ("transfer_" + mode)
    if mode == "followup":
        saved = json.loads(LOCK.read_bytes())
        url = LOCK.relative_to(ROOT).as_posix()
        committed = json.loads(
            subprocess.check_output(["git", "show", f"{code}:{url}"], cwd=ROOT, env=os.environ.copy())
        )
        if saved != committed or saved["spec"] != plan:
            raise ValueError("Registration absent or changed")
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "before.json", {"code": code, "spec": plan})
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        reports = list(pool.map(worker, [(root, out, mode, c, code) for c in plan["policies"]]))
    save_json(out / "verified.json", {"plan": sha256_file(out / "before.json"), "files": reports})


def reconcile(root, mode):
    out = root / "open" / ("transfer_" + mode)
    start = json.loads((out / "before.json").read_bytes())
    file = json.loads((out / "verified.json").read_bytes())
    plan = spec(root, mode)
    if (
        start["spec"] != plan
        or file["plan"] != sha256_file(out / "before.json")
        or (mode == "followup" and plan != json.loads(LOCK.read_bytes())["spec"])
    ):
        raise ValueError("Comparison definition changed")
    tables = []
    for target, r in zip(plan["policies"], file["files"], strict=True):
        f = out / r["name"]
        if (
            r != json.loads(f.with_suffix(".json").read_bytes())
            or any(r[k] != v for k, v in target.items())
            or r["code"] != start["code"]
            or r["n"] != plan["cases"]
            or sha256_file(f.with_suffix(".csv")) != r["csv"]
            or sha256_file(f.with_suffix(".npz")) != r["trace"]
        ):
            raise ValueError("Unverified decision stream")
        t = pd.read_csv(f.with_suffix(".csv"), float_precision="round_trip")
        if (
            not t.weight.eq(target["sha256"]).all()
            or t.case.tolist() != list(range(plan["cases"]))
            or not t.method.eq(r["method"]).all()
            or not t.group.eq(r["group"]).all()
            or not t.train_seed.eq(r["seed"]).all()
        ):
            raise ValueError("Registration mismatch")
        with np.load(f.with_suffix(".npz"), allow_pickle=False) as a:
            valid = a["valid"]
            measured = a["raw"]
            observed = valid[:, :-1] & valid[:, 1:]
            err = abs(measured.astype(float).mean(2)[:, :-1] - t.goal_N.to_numpy()[:, None])
            np.testing.assert_allclose(t.mae_N, np.where(observed, err, CFG.finger_limit_n).mean(1))
            np.testing.assert_allclose(t.band, ((err <= CFG.band_n) & observed).sum(1) / 1200.0)
            np.testing.assert_allclose(t.peak_N, np.where(a["recorded"], measured.max(2), 0).max(1))
            np.testing.assert_allclose(t.travel_deg, abs(a["delta"]).sum(0))
            np.testing.assert_array_equal(
                t.passed, ~t.stops & ~t.low_pair & t.built & t.band.ge(0.8) & t.coverage.ge(0.95)
            )
        tables.append(t)
    joined = pd.concat(tables, ignore_index=True)
    cols = [
        "goal_N",
        "gap",
        "pulse",
        "contact",
        "surface",
        "position_age_ms",
        "noise_seed",
        "first_feedback_N",
        "reset_delta",
        "first_decision_ms",
    ]
    if not joined.groupby("case")[cols].nunique().eq(1).all().all():
        raise ValueError("Before-action mismatch")
    return joined, pd.DataFrame(file["files"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "followup", "check", "stress"])
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.action == "freeze":
        if LOCK.exists() or (args.root / "open/transfer_followup").exists():
            raise FileExistsError("Never overwrite an opened study")
        torch.set_num_threads(1)
        save_json(LOCK, {"code": revision(), "spec": spec(args.root, "followup")})
        print("Frozen", LOCK.name)
    else:
        execute(args.root, args.action, args.jobs)
