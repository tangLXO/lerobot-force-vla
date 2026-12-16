"""Read-only FV05 historical rescore. No models, device access, training or deployment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lerobot.force_rl.fv05_reward_v3 import KEYS, MS, SEC, confirm_time, score

TASK = Path("research/tasks/FV-05-SAC-RWR")
BANDS = (25, 10, 5, 3)


def verify_inputs(root):
    """Bind all inputs to the local review snapshot before scoring."""
    hashes = json.loads((root / "review/checksums.json").read_bytes())
    for batch in ("field", "frozen24"):
        for path in (
            f"{batch}/grasps.csv",
            f"{batch}/plateaus.csv",
            f"review/{batch}/actions.csv.gz",
            f"review/{batch}/force.csv.gz",
        ):
            payload = (root / path).read_bytes()
            if not path.endswith(".gz"):
                payload = payload.replace(b"\r\n", b"\n")
            if hashlib.sha256(payload).hexdigest() != hashes[path]:
                raise ValueError(f"Changed review input: {path}")


def rescore_batch(root, batch):
    grasps = pd.read_csv(root / batch / "grasps.csv").set_index("number")
    stages = pd.read_csv(root / batch / "plateaus.csv")
    actions = pd.read_csv(root / "review" / batch / "actions.csv.gz")
    readings = pd.read_csv(root / "review" / batch / "force.csv.gz")
    for n, group in stages.groupby("number"):
        grasp = grasps.loc[n]
        if not grasp.complete:
            continue
        sample = readings[readings.n == n]
        t = sample.t_ns.to_numpy()
        arrival = sample.arrival_ns.to_numpy()
        f = ((sample.left_N + sample.right_N) / 2).to_numpy()
        commands = actions[actions.n == n]
        for p in group.itertuples():
            if not p.stage_complete:
                raise ValueError(f"{batch} F{n:03}: incomplete plateau")
            k = commands[commands.stage == p.stage]
            edge = int(p.anchor_ns - group.anchor_ns.min())
            begin = int(k.write_ns.iloc[0]) if not p.stage else edge
            stop = edge + round(p.stage_ms * MS)
            initial = float(k.left_N.iloc[0] + k.right_N.iloc[0]) / 2
            anchors = k.t_ns.to_numpy()
            if (p.stage and anchors[0] != edge) or not (k.target_N == p.target_N).all():
                raise ValueError(f"{batch} F{n:03}: inconsistent retarget")
            result = score(t, arrival, f, p.target_N, begin, stop, anchors, initial)
            observed = (t > edge) & (arrival <= stop)
            physical, force = t[observed], f[observed]
            late = np.maximum(0, physical[1:] - np.maximum(physical[:-1], stop - 2 * SEC))
            error = np.abs(force[:-1] - p.target_N)
            mae = late @ error / late.sum()
            tight = late @ (error <= 0.03) / late.sum()
            if not np.allclose([mae, tight], [p.late_mae_N, p.late_band03], atol=1e-9, rtol=0):
                raise ValueError(f"{batch} F{n:03}: late-window mismatch")
            row = dict(
                batch=batch,
                n=n,
                block=grasp.block,
                version=grasp.version,
                stage=p.stage,
                kind=p.kind,
                target_N=p.target_N,
                edge_ns=edge,
                first_scored_ns=begin,
                coverage=result.coverage,
                U_v2=p.utility,
                B_v2=p.B,
                Q_v2=p.C,
                S_v2=p.S,
                U_v3=result.score,
                **result.parts,
                late_mae_N=mae,
                late_band03=tight,
                peak_over_first_s_N=p.peak_over_first_s_N,
                action_rms_deg=getattr(p, "late_action_rms_deg", np.nan),
                max_left_N=sample.left_N[observed].max(),
                max_right_N=sample.right_N[observed].max(),
                decisions=len(anchors),
                additivity_error=abs(result.increments.sum() - result.score),
            )
            for band in BANDS:
                confirmed = confirm_time(physical, force, p.target_N, band / 100)
                ms = np.nan if confirmed is None else (confirmed - edge) / MS
                tag = f"{band:02}"
                row[f"T{tag}_ms"] = ms
                row[f"cap3000_T{tag}_ms"] = 3000 if confirmed is None else min(ms, 3000)
                row[f"confirmed_{tag}"] = int(confirmed is not None)
            if not np.isclose(row["T25_ms"], p.confirmed_ms, equal_nan=True):
                raise ValueError(f"{batch} F{n:03}: T25 mismatch")
            yield row


def run(root: Path, out: Path):
    verify_inputs(root)
    stages = pd.DataFrame(row for batch in ("field", "frozen24") for row in rescore_batch(root, batch))
    frozen = stages[stages.batch == "frozen24"]
    if (
        len(stages) != 165
        or len(frozen) != 72
        or not stages.groupby(["batch", "n"]).size().eq(3).all()
        or ((stages.batch == "field") & (stages.n == 1)).any()
    ):
        raise ValueError("Unexpected historical denominators")
    # Never overwrite an existing experiment directory.
    out.mkdir(parents=True, exist_ok=False)
    stages.to_csv(out / "complete_stages.csv", index=False, encoding="utf-8-sig")
    metrics = [
        "U_v2",
        "B_v2",
        "Q_v2",
        "S_v2",
        "U_v3",
        *KEYS,
        "peak_over_first_s_N",
        "late_mae_N",
        "late_band03",
        "action_rms_deg",
        *(k for k in stages if k.startswith(("T", "cap3000_", "confirmed_"))),
    ]
    for title, keys in (
        ("method", ["version"]),
        ("phase", ["version", "kind"]),
        ("block", ["version", "block"]),
    ):
        groups = frozen.groupby(keys)
        summary = groups[metrics].mean()
        summary["stages"] = groups.size()
        summary["grasps"] = groups.n.nunique()
        for band in BANDS:
            tag = f"{band:02}"
            summary.loc[summary[f"confirmed_{tag}"] < 1, f"T{tag}_ms"] = np.nan
        summary.to_csv(out / f"F24_{title}.csv", encoding="utf-8-sig")
    print(f"{out}: 165 complete stages in 55/56 grasps (field F001 timed out, excluded in full).")
    print(f"Max additivity error: {stages.additivity_error.max():.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=TASK)
    parser.add_argument("--out", type=Path, default=Path("outputs/fv05_v3/rescore"))
    args = parser.parse_args()
    run(args.root, args.out)
