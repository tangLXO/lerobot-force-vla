"""Matched six-fixture wall-clock test of the static Teacher profile, with fake devices only."""

from __future__ import annotations

import argparse
import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_approach import monitored_profile, profile
from fv04_bench import ROOT, revision, save_json
from fv04_bench_audit import read_stream, rescore
from fv04_evaluate import checkpoint
from fv04_fast_eval import CORRECTED, PRIMARY, source
from fv04_station_model import MODERATE
from fv04_supported import read, session

from lerobot.force_student.fv04 import CONTRACT
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file


def allocation(*, low_gain=False):
    pairs = [("pilot", 42), *itertools.product(CORRECTED, PRIMARY)]
    if low_gain:
        pairs = list(itertools.product((CORRECTED[0], f"aligned/{MODERATE}"), PRIMARY))
    gen = np.random.default_rng(151204)
    return [
        {"contact": contact, "slope": slope, "group": pairs[j][0], "seed": pairs[j][1]}
        for contact, slope in itertools.product((-234.35, -245.05), (0.5, 0.8, 1.2))
        for j in gen.permutation(len(pairs))
    ]


def host(root, desktop, directory, *, low_gain=False):
    torch.set_num_threads(1)
    directory.mkdir(parents=True, exist_ok=False)
    cfg, _, window, guard, contract = profile(desktop, root, directory, teacher_limits=True)
    guard, contract = monitored_profile(guard, contract)
    fake = replace(cfg, backend="fake", dry_run=True, allow_motion=False, b601=None, sensors={})
    if (
        fake.backend != "fake"
        or not fake.dry_run
        or fake.allow_motion
        or fake.b601 is not None
        or fake.sensors
    ):
        raise RuntimeError("Only the in-memory gripper and sensor may be used")
    plan = allocation(low_gain=low_gain)
    code = revision()
    save_json(directory / "plan.json", {"code": code, "software_only": True, "order": plan})
    preflight = []
    for j, item in enumerate(plan, 1):
        folder = directory / f"run_{j:03}"
        folder.mkdir()
        group = item["group"]
        weights = (
            root
            / ("aligned_clock" if group in (*CORRECTED, f"aligned/{MODERATE}") else "")
            / source(group, "MLP-Summary")
        )
        path, w = checkpoint(weights, f"MLP-Summary_s{item['seed']}", "best")
        learner = load_inference(path, history_contract=CONTRACT)
        copy = replace(
            fake,
            trace_root=folder / "trace",
            student=replace(fake.student, checkpoint=path, checkpoint_sha256=w),
        )
        params = {
            **contract,
            "policy": learner.identity,
            "fixture_contact": item["contact"],
            "fixture_slope": item["slope"],
        }
        v = session(copy, learner, window, guard, params, physical=False)
        if v["physical"]:
            raise ValueError("Invalid outcome")
        preflight.append({"ordinal": j, "receipt": sha256_file(folder / "execution.json"), "weight": w})
        print(j, group, item["seed"], v["outcome"], v["force_pass"], flush=True)
    save_json(
        directory / "index.json",
        {"code": code, "plan": sha256_file(directory / "plan.json"), "records": preflight},
    )


def verify(folder, *, low_gain=False):
    index = read(folder / "index.json")
    plan = read(folder / "plan.json")
    if (
        index["code"] != plan["code"]
        or index["plan"] != sha256_file(folder / "plan.json")
        or not plan["software_only"]
        or plan["order"] != allocation(low_gain=low_gain)
    ):
        raise ValueError("Invalid order or missing runs")
    summary = []
    for j, (item, proof) in enumerate(zip(plan["order"], index["records"], strict=True), 1):
        d = folder / f"run_{j:03}"
        if j != proof["ordinal"] or sha256_file(d / "execution.json") != proof["receipt"]:
            raise ValueError("Changed wall-clock receipt")
        rows, raw, guard, v = read_stream(d)
        if (
            v["controller"]["fixture_contact"] != item["contact"]
            or v["controller"]["fixture_slope"] != item["slope"]
            or v["code"] != index["code"]
        ):
            raise ValueError("Different plant or code")
        actual = v.get("score") or {}
        if actual and (proof["weight"] != v["identity"]["sha256"] or actual != rescore(rows, raw, guard, v)):
            raise ValueError("Different checkpoint or traces")
        q = actual.get("primary", {})
        accepted = [
            r
            for r in rows
            if r.get("gripper_action_source") == "student" and r.get("send_status") == "submitted"
        ]
        summary.append(
            {
                "code": index["code"],
                **proof,
                **item,
                "status": v["outcome"],
                "failure": v.get("failure") or v.get("trace_error") or "|".join(actual.get("failures", [])),
                "complete": v["window_pass"],
                "passed": v["force_pass"],
                "replayed": v.get("replay_equal"),
                "accepted": actual.get("accepted", 0),
                "coverage": q.get("coverage", 0),
                "band": q.get("in_band", 0),
                "mae_N": q.get("observed_mae_N"),
                "longest_gap_ns": q.get("longest_gap_ns"),
                "settle_ms": actual.get("build_ms"),
                "peak_N": max(max(pair[3:]) for pair in raw) if raw else None,
                "peak_delta_deg": max(
                    [abs(r["q_sent_deg"] - r["q_prev_sent_deg"]) for r in accepted], default=None
                ),
                "peak_lead_deg": max(
                    [abs(r["q_sent_deg"] - r["q_measured_deg"]) for r in accepted], default=None
                ),
                **v.get("stream_sha256", {}),
            }
        )
    return pd.DataFrame(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--desktop", type=Path, required=True)
    p.add_argument("--b", action="store_true", help="Compare 2/25 and 2/50 Summary in the same six fixtures")
    args = p.parse_args()
    destination = args.root / ("open/host_b" if args.b else "open/host")
    host(args.root, args.desktop, destination, low_gain=args.b)
    results = verify(destination, low_gain=args.b)
    results.to_csv(destination / "checked.csv", index=False)
    print(results.groupby("group")[["complete", "passed"]].sum())
