"""Post-selection stress test of the measured reset and response to a large simulated surface step.

These synthetic trajectories are independent of the real robot. The earlier 5 N pilot is a reference.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_fast import CFG, Start, baseline, run
from fv04_fast_eval import CLASSICS, CORRECTED, PRIMARY, load
from fv04_limits import replay_inputs
from fv04_observed import audit
from fv04_transfer import events

from lerobot.force_student.contact_simulation import ContactProfile, Trial
from lerobot.force_student.pilot_data import sha256_file


def stress_inputs():
    cases = []
    for k, tau, delay, gap, amp, seed in itertools.product(
        (0.4, 0.6, 0.9, 1.2, 1.5), (0.04, 0.09, 0.16, 0.22), (3, 7), (3.0, 16.0), (0, 8, -8), (850, 851)
    ):
        profile = ContactProfile(
            f"{k}/{tau}/{delay}", "stress", "additional", k, 0.0, 0.08, 0.4, tau, delay, 54.0, 0.004
        )
        cases.append(Start(Trial(profile, 5.0, amp, seed), -239.3, gap, 50_000, 800_000, 2_500_000))
    return tuple(cases)


def fixed_state(root, net):
    result = []
    for num in ("02", "04"):
        d = root / f"field/20261215-bottle-body-{num}"
        rows, raw, _ = events(d / "physical-01/trace")
        z = replay_inputs(rows, raw)
        f = z[:, 0:2].mean(1)
        predicted = net.predict(z)
        for label, mask in [
            ("all", f > 0),
            ("high", f > 5.0),
            ("above_band", f > 5.25),
            ("below_band", f < 4.75),
        ]:
            if not mask.any():
                continue
            result.append(
                {
                    "attempt": num,
                    "condition": label,
                    "n": int(mask.sum()),
                    "first_deg": float(predicted[mask][0]),
                    "min_delta_deg": float(predicted[mask].min()),
                    "max_delta_deg": float(predicted[mask].max()),
                    "max_lead_deg": float((z[:, 3] + predicted)[mask].max()),
                    "negative": int((predicted[mask] < 0).sum()),
                    "mean_delta_deg": float(predicted[mask].mean()),
                }
            )
    return result


def audit_stress(root, out):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False, parents=True)
    for episode in ("02", "04"):
        item = audit(root, root / f"field/20261215-bottle-body-{episode}")
        if item["scored_submitted"] != {"02": 148, "04": 149}[episode]:
            raise ValueError("Unpaired recorded inputs")
    path = root / "aligned_clock/open/tuning.json"
    tune = json.loads(path.read_bytes())
    ins = stress_inputs()
    plan = (
        [("classic", m, 0) for m in CLASSICS]
        + [("pilot", "MLP-Summary", 42)]
        + list(itertools.product(CORRECTED, ("MLP-Summary", "MLP-History"), PRIMARY))
    )
    save_json(
        out / "protocol.json",
        {
            "code": revision(),
            "physical": False,
            "cases": [asdict(t) for t in ins],
            "tuning": sha256_file(path),
            "methods": plan,
        },
    )
    proof = []
    same = []
    for group, method, seed in plan:
        if group == "classic":
            pair = {"original_A": [2.5, 12.0], "original_B": [2.0, 25.0]}.get(method)
            if not pair:
                pair = tune[method]["pair"]
            kind = "adaptive" if method == "adaptive" else "fixed"
            t, data = baseline(ins, kind, pair, tune["reference"], trace=True)
            weight = sha256_file(path)
        else:
            net, weight = load(root, group, method, seed)
            t, data = run(ins, net.predict_batch, trace=True)
            for entry in fixed_state(root, net):
                same.append({**entry, "group": group, "method": method, "train_seed": seed, "weight": weight})
        t = t.assign(
            group=group,
            method=method,
            train_seed=seed,
            weight=weight,
            displacement_deg=t.pulse * CFG.surface_displacement_deg,
            stiffness=[c.trial.profile.stiffness_n_deg for c in ins],
            servo_ms=[c.trial.profile.servo_s * 1000.0 for c in ins],
            delay_ms=[c.trial.profile.delay_samples * 2.5 for c in ins],
        )
        if not t.iloc[::2].noise_seed.eq(850).all() or not t.iloc[1::2].noise_seed.eq(851).all():
            raise ValueError("Incorrect pairing")
        name = group.replace("/", "_") + f"_{method}_{seed}"
        dest = out / name
        np.savez_compressed(dest.with_suffix(".npz"), **data)
        t.to_csv(dest.with_suffix(".csv"), index=False)
        proof.append(
            {
                "name": name,
                "group": group,
                "method": method,
                "train_seed": seed,
                "weight": weight,
                "table_sha256": sha256_file(dest.with_suffix(".csv")),
                "trace_sha256": sha256_file(dest.with_suffix(".npz")),
            }
        )
        print(name, len(t), int(t.passed.sum()), int(t.stops.sum()), float(t.peak_N.max()), flush=True)
    pd.DataFrame(same).to_csv(out / "same_observations.csv", index=False)
    save_json(
        out / "index.json",
        {
            "code": revision(),
            "files": proof,
            "same": sha256_file(out / "same_observations.csv"),
            "plan": sha256_file(out / "protocol.json"),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    args = cli.parse_args()
    audit_stress(args.root, args.root / "open/stress")
