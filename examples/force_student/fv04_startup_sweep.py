"""Additional wall-clock bench with in-memory devices, fixed exposure budget and unchanged safeguards."""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_approach import profile
from fv04_bench import ROOT, revision, save_json
from fv04_evaluate import checkpoint
from fv04_supported import session

from lerobot.force_student.fv04 import CONTRACT
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file

METHOD = "MLP-Summary"


def allocation():
    arms = [("main", "pilot", 42)] + list(
        itertools.product(("shared", "relative"), ("archive", "sim", "workspace"), (42, 43, 44))
    )
    rng = np.random.default_rng(121504)
    matrix = []
    for stop, slope in itertools.product((-234.35, -245.05), (0.5, 0.8, 1.2)):
        for i in rng.permutation(len(arms)):
            group, source, seed = arms[i]
            matrix.append({"arm": group + "/" + source, "seed": seed, "slope": slope, "surface": stop})
    return matrix


def run(desktop, root, out, *, monitor_tail=False):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    recorded, _, window, guard, original = profile(desktop, root, out)
    # Strip all real-device configuration before constructing any run. There is no live mode or permission input.
    template = replace(
        recorded,
        backend="fake",
        dry_run=True,
        allow_motion=False,
        b601=None,
        sensors={},
        fake_response_time_s=0.042,
        fake_sample_rate_hz=400,
    )
    assert window.target_n == 5 and window.band_n == 0.25 and guard.speed_deg_s == 8
    assert original["minimum_coverage"] == 0.95 and original["required_band"] == 0.8
    if monitor_tail:
        guard = replace(guard, last_slot_min_ns=5_000_000)
        original = {
            **original,
            "supported": {**original["supported"], "last_slot_min_ns": guard.last_slot_min_ns},
        }
    planned = allocation()
    code = revision()
    save_json(
        out / "plan.json", {"code": code, "software_only": True, "backend": "fake", "schedule": planned}
    )
    records = []
    for i, item in enumerate(planned, 1):
        target = out / f"run_{i:03}"
        target.mkdir()
        path, digest = checkpoint(root / item["arm"], f"{METHOD}_s{item['seed']}", "best")
        net = load_inference(path, history_contract=CONTRACT)
        if (
            net.identity["method"] != METHOD
            or net.identity["sha256"] != digest
            or net.identity["training_source"] != item["arm"].split("/")[-1]
        ):
            raise ValueError("Unmatched frozen model")
        cfg = replace(
            template,
            trace_root=target / "trace",
            student=replace(template.student, checkpoint=path, checkpoint_sha256=digest),
        )
        if (
            cfg.backend != "fake"
            or cfg.b601 is not None
            or cfg.sensors
            or cfg.allow_motion
            or not cfg.dry_run
        ):
            raise ValueError("Only offline fake sessions are supported")
        contract = {
            **original,
            "profile": "fv04_fake_angle_sweep",
            "policy": net.identity,
            "fixture_slope": item["slope"],
            "fixture_contact": item["surface"],
        }
        v = session(cfg, net, window, guard, contract, physical=False)
        if v["physical"]:
            raise AssertionError("Not a fake receipt")
        s = v.get("score", {})
        p = s.get("primary", {})
        trace = target / "trace"
        receipt = trace / "manifest.json"
        manifest = json.loads(receipt.read_bytes()) if receipt.exists() else {}
        if manifest and manifest["metadata"]["backend"] != "fake":
            raise AssertionError("Wrong simulator")
        max_force = (cfg.safety.soft_q_max_deg - item["surface"]) * item["slope"]
        qmin = window.target_n - window.band_n
        row = {
            "ordinal": i,
            **item,
            "code": code,
            "weight": digest,
            "software_only": True,
            "fixture_max_N": max_force,
            "reachable_by_angle": max_force >= qmin,
            "ideal_ramp_s": (qmin - guard.minimum_contact_n) / (item["slope"] * guard.speed_deg_s),
            "status": v["outcome"],
            "window_pass": v["window_pass"],
            "force_pass": v["force_pass"],
            "submitted": s.get("accepted", 0),
            "replayed": v.get("replay_equal", 0),
            "contact_ns": s.get("contact_ns"),
            "reset_ns": s.get("reset_ns"),
            "first_submit_ns": s.get("first_submit_ns"),
            "first_angle_ns": s.get("first_angle_ns"),
            "first_force_ns": s.get("diagnostic", {}).get("first_force_ns"),
            "build_ms": s.get("build_ms"),
            "observed_mae_N": s.get("diagnostic", {}).get("observed_mae_N"),
            "coverage": p.get("coverage", 0.0),
            "band": p.get("in_band", 0.0),
            "max_gap_ns": p.get("longest_gap_ns"),
            "peak_left_N": p.get("peak_left_N"),
            "peak_right_N": p.get("peak_right_N"),
            "fault": v.get("failure") or v.get("trace_error") or str(s.get("failures", "")),
            "issues": str(s.get("evidence_errors", "")),
            "run_uid": manifest.get("run_uid"),
            "uid_path": target.name,
            "receipt_sha256": sha256_file(target / "execution.json"),
            **v.get("stream_sha256", {}),
        }
        records.append(row)
        pd.DataFrame([row]).to_csv(
            out / "attempts.csv", index=False, mode="a", header=i == 1, lineterminator="\n"
        )
        print(i, len(planned), item, row["status"], "pass", row["force_pass"], flush=True)
    table = pd.DataFrame(records)
    save_json(
        out / "index.json",
        {
            "code": code,
            "planned": len(planned),
            "observed": len(records),
            "passed": int(table.force_pass.sum()),
            "attempts_sha256": sha256_file(out / "attempts.csv"),
            "plan_sha256": sha256_file(out / "plan.json"),
        },
    )
    print(
        table.groupby(["surface", "slope"]).agg(
            n=("arm", "size"),
            windows=("window_pass", "sum"),
            passed=("force_pass", "sum"),
            band=("band", "mean"),
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    parser.add_argument("--desktop", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--monitor-tail", action="store_true")
    args = parser.parse_args()
    run(args.desktop, args.root, args.out, monitor_tail=args.monitor_tail)
