"""Audit action differences on identical arrived V or D observations. Never synthesize a counterfactual outcome."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import ROOT, revision, save_json
from fv04_evaluate import checkpoint
from fv04_observed import read
from fv04_regrasp_report import emit
from fv04_station_compare import ip_at_observations
from fv04_transfer import events

from lerobot.force_student.fv04 import CURRENT, METHODS, N_CURRENT, N_STATE, features, load_policy
from lerobot.force_student.fv04_online import History, digest, successful_write
from lerobot.force_student.pilot_data import sha256_file


def inputs(path, station, method, slot, goal):
    """Refuse unknown receipts and never commit the present decision before constructing its input."""
    owner, raw, manifest = events(path / "trace")
    history = History()
    seen = []
    xs = []
    info = read(path / "execution.json")
    score = info["score"]
    start = score["primary"]["start_ns"]
    until = score["primary"]["end_ns"]
    source = info["identity"]["method"]
    align = None
    for row in owner:
        if "fv04" not in row:
            continue
        history.observe(row)
        at = row["decision_anchor_ns"]
        if row.get("feedback_stage") == "reset" and successful_write(row) is not None:
            if align is not None:
                raise ValueError("Repeated reset")
            align = row["force_mean_N"]
        if row.get("feedback_stage") == "force_feedback" and successful_write(row) is not None:
            if (
                align is None
                or not start < at <= row["send_end_ns"] < until
                or row.get("safety_override")
                or row["force_target_effective_N"] != goal
                or row["close_sign"] != 1
            ):
                raise ValueError("Missing reset, different action, safety or threshold")
            prefix = [s for s in raw if at - 200_000_000 < s[1] <= s[2] <= at]
            xi = features(history.batch(row, prefix))
            pr = row.get("student_prediction")
            if pr and digest(xi) != pr["feature_sha256"]:
                raise ValueError("Different online input")
            seen.append(
                {
                    "station": station,
                    "role": method,
                    "slot": slot,
                    "target_N": goal,
                    "tick": row["tick_id"],
                    "time_ms": (at - start) * 1e-6,
                    "force_N": row["force_mean_N"],
                    "delta_deg": row["q_sent_deg"] - row["q_prev_sent_deg"],
                    "dt": row["dt_control_s"],
                    "prev": row["q_prev_sent_deg"],
                    "sent": row["q_sent_deg"],
                    "raw": row["delta_raw_deg"],
                    "multiplier": row.get("adaptive_ip", {}).get("multiplier", 1.0),
                }
            )
            xs.append(xi[0])
        if row["phase"] != "FAULT":
            history.commit(row)
    if len(xs) != score["accepted"] or not seen:
        raise ValueError("Unexpected achieved opportunities")
    f = pd.DataFrame(seen)
    np.testing.assert_array_equal(f.prev.to_numpy()[1:], f.sent.to_numpy()[:-1])
    if (np.abs(f.raw - f.delta_deg) > 0.0001).any():
        raise ValueError("Unexplained post-limit action")
    for name, kp, ki in [("demo", 2.0, 25.0), ("fixed", 0.5, 18.0), ("base", 0.5, 12.0)]:
        f[name] = ip_at_observations(f.force_N.to_numpy(), f.dt.to_numpy(), align, goal, kp, ki)
    if source in ("fixed_ip", "adaptive_ip"):
        nominal = (
            f.demo if station.startswith("D") else f.fixed if source == "fixed_ip" else f.base * f.multiplier
        )
        np.testing.assert_allclose(f.raw, nominal, atol=1e-9, rtol=0.0)
    if source == "adaptive_ip":

        def encode(q):
            return np.rad2deg(np.deg2rad(q.to_numpy()).astype("<f4").astype(np.float64))

        np.testing.assert_allclose(encode(f.prev + f.raw), f.sent, atol=1e-10, rtol=0)
        f["changed_wire"] = encode(f.prev + f.base) != encode(f.prev + f.raw)
    f["phase"] = np.where(f.time_ms < 600, "initial", np.where(f.time_ms >= 2000, "last", "middle"))
    return (
        np.stack(xs),
        f,
        {
            "station": station,
            "hash": sha256_file(path / "execution.json"),
            "rows": len(f),
            "run": manifest["run_uid"],
            "source": source,
        },
    )


def samples(root, tables):
    """Always use every achieved submission, including the prefix of V14."""
    x = []
    obs = []
    regs = []
    d = pd.read_csv(tables / "fixed_position_attempts.csv")
    for r in d.itertuples():
        folder = (
            "onsite-return-01"
            if r.ordinal == 1
            else "fixed-B"
            if r.ordinal == 2
            else "fixed-B-02"
            if r.ordinal <= 6
            else "fixed-B-04"
            if r.ordinal <= 24
            else "fixed-A-02"
        )
        path = root / "bottles" / folder / r.station / "physical-01"
        xi, o, h = inputs(path, r.station, r.method, r.slot, r.target_N)
        if h["hash"] != r.receipt or h["rows"] != r.accepted:
            raise ValueError("Different trial")
        x.append(xi)
        obs.append(o)
        regs.append(h)
    if len(regs) != 48 or sum(len(t) for t in x) != 7141:
        raise ValueError("Unexpected V coverage")
    return np.concatenate(x), pd.concat(obs, ignore_index=True), regs


def perturbations(x):
    """Check access to ordered bins, previous force change, measured angle and commanded goal separately."""
    ordered = x.copy()
    ordered[:, N_STATE:] = x[:, N_STATE:].reshape(len(x), 8, 7)[:, ::-1].reshape(len(x), -1)
    mask = x.copy()
    mask[:, N_STATE:] = 0.0
    previous = x.copy()
    previous[:, N_CURRENT + 3 : N_CURRENT + 6] = 0.0
    aligned = x.copy()
    aligned[:, CURRENT.index("measured_close_deg")] += 1.0
    higher = x.copy()
    higher[:, CURRENT.index("target_N")] += 0.25
    higher[:, CURRENT.index("error_N")] += 0.25
    np.testing.assert_array_equal(ordered[:, :N_STATE], x[:, :N_STATE])
    np.testing.assert_array_equal(previous[:, N_STATE:], x[:, N_STATE:])
    return {
        "ordered_reversed": ordered,
        "ordered_hidden": mask,
        "previous_force_hidden": previous,
        "coordinate_plus_one": aligned,
        "goal_plus_025": higher,
    }


def query(root, tables, out):
    """These are action queries. None of the implied alternatives received any feedback."""
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    x, o, regs = samples(root, tables)
    tests = perturbations(x)
    manifest = []
    val = []
    own = []
    weights = root / "aligned_clock/aligned/open_b"
    for seed in range(42, 47):
        for name in METHODS:
            file, sha = checkpoint(weights, f"{name}_s{seed}", "best")
            net, _, src = load_policy(file)
            if src["seed"] != seed or net.method != name:
                raise ValueError("Wrong model")
            pred = net.predict(x)
            diffs = {k: net.predict(v) - pred for k, v in tests.items()}
            if name in ("MLP-Current", "MLP-Summary"):
                for col in ("ordered_reversed", "ordered_hidden"):
                    np.testing.assert_array_equal(diffs[col], 0)
            np.testing.assert_array_equal(diffs["coordinate_plus_one"], 0)
            if seed == 42 and name in ("MLP-History", "MLP-Summary"):
                match = o.role.eq(name).to_numpy()
                delta = float(np.max(abs(pred[match] - o.raw.to_numpy()[match])))
                # Single-item versus vectorized CPU GEMM can differ at fp32 precision.
                if delta > 1e-5:
                    raise ValueError(f"Different offline and deployed prediction {delta}")
                own.append({"method": name, "rows": int(match.sum()), "max_batch_vs_single": delta})
            manifest.append({"method": name, "seed": seed, "sha256": sha, "epoch": src["epoch"]})
            for (station, part), indices in o.groupby(["station", "phase"]).indices.items():
                ys = pred[indices]
                q = o.iloc[indices]
                true = q.demo.to_numpy()
                val.append(
                    {
                        "seed": seed,
                        "model": name,
                        "station": station,
                        "phase": part,
                        "n": len(indices),
                        "slot": q.slot.iloc[0],
                        "target_N": q.target_N.iloc[0],
                        "actual_role": q.role.iloc[0],
                        "vs_ip25_deg": np.abs(ys - true).mean(),
                        "proposed_magnitude_deg": np.abs(ys).mean(),
                        "ip25_magnitude_deg": np.abs(true).mean(),
                        "vs_fixed_deg": np.abs(ys - q.fixed.to_numpy()).mean(),
                        "vs_base_deg": np.abs(ys - q.base.to_numpy()).mean(),
                        "above_001": int((abs(true) > 0.01).sum()),
                        "same_sign_001": int(((abs(true) > 0.01) & (np.sign(ys) == np.sign(true))).sum()),
                        "slope_at_025": diffs["goal_plus_025"][indices].mean() / 0.25,
                        **{c: np.abs(diffs[c][indices]).mean() for c in tests},
                    }
                )
    detail = pd.DataFrame(val)
    emit(detail, out / "action_queries.csv.gz")
    measures = [
        "vs_ip25_deg",
        "proposed_magnitude_deg",
        "ip25_magnitude_deg",
        "vs_fixed_deg",
        "vs_base_deg",
        "slope_at_025",
        *tests,
    ]
    averages = detail.groupby(["model", "seed", "phase"])[measures].mean().reset_index()
    emit(averages, out / "query_means.csv")
    emit(averages.groupby(["model", "phase"])[measures].mean().reset_index(), out / "all_seeds.csv")
    a = o.loc[o.role == "adaptive"].copy()
    a["same_wire"] = (~a.changed_wire.astype(bool)).astype(int)
    a["different"] = a.changed_wire.astype(int)
    a["scaled"] = (np.abs(a.multiplier - 1) > 1e-10).astype(int)
    a["effective"] = ((np.abs(a.delta_deg - a.base) > 1e-4) & a.scaled.eq(1)).astype(int)
    m = (
        a.groupby(["station", "slot", "target_N"])[["scaled", "different", "same_wire", "effective"]]
        .sum()
        .reset_index()
    )
    emit(m, out / "wire_actions.csv")
    save_json(
        out / "actions.json",
        {
            "version": revision(),
            "trials": regs,
            "weights": manifest,
            "own": own,
            "units": "degree per decision",
            "meaning": "frozen replay at admitted real inputs, no alternative outcomes or new training labels",
            "sha256": {k.name: sha256_file(k) for k in sorted(out.iterdir())},
        },
    )
    print(own, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT / "outputs/fv04")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    query(a.root, a.tables, a.out)
