"""Diagnose command lead, normalization and history dependence without using the locked split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_evaluate import checkpoint

from lerobot.force_student.fv04 import COLUMNS, features, load_policy
from lerobot.force_student.fv04_online import History


def clock_diagnostic(base, trial, out):
    """Vary one clock-dependent bin on the very same decision, keeping all other columns fixed."""
    directory = trial / "MLP-History" / "normal"
    events = [json.loads(line) for line in (directory / "control.jsonl").read_text().splitlines()]
    raw = list(
        pd.read_csv(directory / "raw.csv", float_precision="round_trip").itertuples(index=False, name=None)
    )
    path, sha = checkpoint(base, "MLP-History_s42", "best")
    policy, _, _ = load_policy(path)
    history = History()
    rows = []
    for r in events:
        if "fv04" not in r:
            continue
        history.observe(r)
        if r.get("student_prediction"):
            item = r["student_prediction"]
            if item["sha256"] != sha:
                raise ValueError("Run/checkpoint mismatch")
            x = features(history.batch(r, raw))
            z = policy.normalize(torch.from_numpy(x))[0]
            proposals = {}
            for label, columns in [
                ("actual", []),
                ("center_q", [75]),
                ("center_u", [77]),
                ("center_both", [75, 77]),
            ]:
                v = x.copy()
                for j in columns:
                    v[0, j] = float(policy.mean[j])
                proposals[label] = float(policy.predict(v)[0])
            if abs(proposals["actual"] - item["delta_close_deg"]) > 1e-5:
                raise ValueError("Reproduction failed")
            rows.append(
                {
                    "tick": r["tick_id"],
                    "measured_N": r["force_mean_N"],
                    "lead": r["q_prev_sent_deg"] - r["q_measured_deg"],
                    "q_age_ms": (r["decision_anchor_ns"] - r["feedback_received_ns"]) * 1e-6,
                    "last_q_bin_deg": float(x[0, 75]),
                    "z_q": float(z[75]),
                    "last_u_bin_deg": float(x[0, 77]),
                    "z_u": float(z[77]),
                    "accepted": r["delta_final_deg"],
                    "clipped": bool(r["clip_flags"]),
                    **proposals,
                }
            )
        if r["phase"] != "FAULT":
            history.commit(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "clock_intervention.csv", index=False)
    print(df.iloc[:5].round(4).to_string(index=False))
    save_json(
        out / "clock.json",
        {
            "version": revision(),
            "method": "MLP-History",
            "sha256": sha,
            "slots": [
                {"name": COLUMNS[i], "mean": float(policy.mean[i]), "std": float(policy.std[i])}
                for i in [75, 77]
            ],
            "count": len(rows),
            "peak_proposal_deg": float(df.actual.abs().max()),
            "peak_z_q": float(df.z_q.abs().max()),
        },
    )


def lead_diagnostic(root, base, seeds, out):
    """Compare support of the observable command lead at and before each first protection."""
    data = np.load(root / "data/sim/x.npy")
    meta = pd.read_csv(root / "data/sim/labels.csv")
    upper = float(data[meta.split.eq("train"), 3].max())
    rows = []
    for seed in seeds:
        for which in ("best", "budget", "last"):
            stem = base / "legacy" / which / f"MLP-Current_s{seed}"
            table = pd.read_csv(stem.with_suffix(".csv"))
            track = np.load(stem.with_suffix(".npz"))
            path, sha = checkpoint(base, stem.name, which)
            model, _, _ = load_policy(path)
            for i, r in table.iterrows():
                n = int(r.accepted_steps)
                f = np.column_stack([track["left_pre"][:n, i], track["right_pre"][:n, i]])
                q = track["angle_pre"][:n, i]
                u = track["previous"][:n, i]
                lead = u - q
                features0 = np.zeros((n, len(COLUMNS)), dtype="f4")
                features0[:, :2] = f
                features0[:, 2] = q
                features0[:, 3] = lead
                features0[:, 4:8] = [0.02, 0.0005, 0.013, 0.0197]
                features0[:, 8] = r.target_N
                features0[:, 9] = r.target_N - f.mean(1)
                actual = track["proposal"][:n, i]
                np.testing.assert_allclose(model.predict(features0), actual, rtol=1e-5, atol=1e-5)
                features0[:, 3] = np.minimum(upper, lead)
                clipped = model.predict(features0)
                first = np.flatnonzero(lead > upper + 1e-6)
                excess = (f.mean(1) > r.target_N) & (actual > 0)
                rows.append(
                    {
                        "seed": seed,
                        "checkpoint": which,
                        "case": i,
                        "profile": r.profile,
                        "target_N": r.target_N,
                        "noise": r.seed,
                        "pulse": r.pulse,
                        "stop": r.protection,
                        "stop_source_ns": r.stop_source_ns,
                        "first_excess_ms": int(first[0] * 20) if len(first) else None,
                        "max_lead": float(lead.max()),
                        "max_train_lead": upper,
                        "close_above_target": int(excess.sum()),
                        "peak_delta_change_at_train_boundary": float(np.abs(actual - clipped).max()),
                        "selected_sha256": sha,
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "lead.csv", index=False)
    print(
        frame.groupby(["checkpoint", "stop"]).agg(
            n=("case", "size"),
            excess=("first_excess_ms", "count"),
            max_lead=("max_lead", "max"),
            positive_when_over=("close_above_target", "median"),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    parser.add_argument("--owner", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    clock_diagnostic(args.root / "main/pilot", args.owner, args.output)
    lead_diagnostic(args.root, args.root / "main/sim", args.seeds, args.output)
