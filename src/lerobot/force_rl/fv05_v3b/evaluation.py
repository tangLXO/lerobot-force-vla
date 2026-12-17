"""Held-out diagnostics for one locked policy, without outcome substitution."""

from __future__ import annotations

import csv

import numpy as np
import torch

from .advantage import PHASES, contrasts, mean_finite
from .common import HORIZONS, LEVELS, ROLES, save, table
from .learning import _force_metrics


def paired_summary(out):
    """Take differences only between identical simulated contacts and aggregate by random seed."""
    with (out / "sim_sealed.csv").open(encoding="utf-8-sig", newline="") as src:
        data = list(csv.DictReader(src))
    paired = []
    metrics = ("cap_ms", "overshoot_N", "late_mae_N", "late_band03")
    for index in range(24):
        left, right = [
            [r for r in data if r["scenario"] == str(index) and r["policy"] == policy]
            for policy in ("S0", "v3b")
        ]
        if len(left) != 1 or len(right) != 1:
            raise ValueError("Expected a complete, unique paired scenario")
        ref, tst = left[0], right[0]
        if any(tst[k] != ref[k] for k in ("seed", "contact", "target_N")):
            raise ValueError("Different simulated contact parameters")
        paired.append(
            {
                "seed": int(ref["seed"]),
                "contact": ref["contact"].split("-")[0],
                "target_N": float(ref["target_N"]),
                "T10_both": bool(ref["T10_ms"] and tst["T10_ms"]),
                **{k: float(tst[k]) - float(ref[k]) if tst[k] and ref[k] else None for k in metrics},
            }
        )
    table(out / "differences.csv", paired)
    report = []
    for contact in ("all", "X", "Y"):
        group = [r for r in paired if contact == "all" or r["contact"] == contact]
        for k in metrics:
            rows = [r for r in group if r[k] is not None]
            delta = np.array([r[k] for r in rows])
            seeds = sorted({r["seed"] for r in rows})
            aggregate = np.array([np.mean([r[k] for r in rows if r["seed"] == seed]) for seed in seeds])
            report.append(
                {
                    "contact": contact,
                    "metric": k,
                    "complete": len(rows),
                    "lower": int((delta < 0).sum()),
                    "equal": int((delta == 0).sum()),
                    "higher": int((delta > 0).sum()),
                    "mean": mean_finite(delta),
                    "seeds": len(seeds),
                    "seed_min": float(aggregate.min()) if len(seeds) else None,
                    "seed_max": float(aggregate.max()) if len(seeds) else None,
                }
            )
    table(out / "paired_summary.csv", report)
    return report


@torch.inference_mode()
def head_diagnostics(c, net, out, level):
    """Test ranking from the joint network independently of the label generator and the actor."""
    d, s = c.d, c.s
    indx = s["ix"]
    groups = d["group"][indx]
    sign = s["act"]
    held = d["split"][indx] == 2
    values = np.full(len(indx), np.nan)
    predictions = np.full((len(indx), 3), np.nan)
    for option in (-1, 0, 1):
        cardinality = (
            torch.where(torch.from_numpy(groups[held] == 0), 5 / 9, 1.0)
            if option
            else torch.zeros(int(held.sum()))
        )
        inputs = torch.column_stack((torch.full_like(cardinality, option), cardinality))
        ix = indx[held]
        v, q = net.predict_values(c.x[ix], c.context[ix], inputs)
        values[held] = (v * c.scale["g_scale"] + c.scale["g_center"]).numpy()
        predictions[held, option + 1] = (q * c.scale["g_scale"] + c.scale["g_center"]).numpy()
    pairs = s["pairs"]
    i, j = pairs[:, :2].T.astype(int)
    delta = pairs[:, 2] - pairs[:, 3]
    joint_gap = contrasts(pairs, predictions, sign)
    qchosen = predictions[np.arange(len(indx)), sign + 1]
    metrics = []
    for k, phase in enumerate(PHASES):
        m = (s["phase"] == k) & held
        valid = m[i] & m[j] & np.isfinite(delta) & (abs(delta) > 1e-9)
        metrics.append(
            {
                "phase": phase,
                "anchors": int(m.sum()),
                "pair_count": int(valid.sum()),
                "matched_groups": len(np.unique(groups[i[valid]])),
                "q_mae": mean_finite(abs(qchosen[m] - d["g"][indx[m]])),
                "v_mae": mean_finite(abs(values[m] - d["g"][indx[m]])),
                "direction_joint": mean_finite((joint_gap[valid] * delta[valid] > 0).astype(float)),
                "direction_labeler": mean_finite((s["gaps"][valid] * delta[valid] > 0).astype(float)),
            }
        )
    table(out / "value_test.csv", metrics)
    separate = []
    for g, row in enumerate(c.top):
        if row["split"] != "test":
            continue
        ids = np.flatnonzero((d["grasp"] == g) & d["clean"])
        _, force = _force_metrics(net, c, ids, True)
        for ms in HORIZONS:
            records = [r for r in force if r["horizon_ms"] == ms]
            separate.append(
                {
                    "uid": row["uid"],
                    "group": row["group"],
                    "ms": ms,
                    "n": records[0]["count"],
                    **{
                        k: float(np.mean([r[k] for r in records]))
                        for k in ("full", "constant", "shuffled", "zero", "trend")
                    },
                }
            )
    table(out / "force_by_grasp.csv", separate)
    movement = []
    for split in (1, 2):
        ids = np.flatnonzero((d["split"] == split) & d["clean"])
        x = c.x[ids]
        a = {q: net(x, q).numpy() for q in LEVELS}
        for subset, mask in (
            ("all", np.ones(len(ids), bool)),
            ("steady", d["steady"][ids]),
            ("initial", (d["stage"][ids] == 0) & (d["reward_age"][ids] < 1)),
        ):
            for q in LEVELS:
                shift = (a[q] - a[0])[mask]
                movement.append(
                    {
                        "split": ROLES[split],
                        "phase": subset,
                        "q": q,
                        "chosen": q == level,
                        "n": len(shift),
                        "vs_q0_deg": float(abs(shift).mean()),
                        "vs_q0_max_deg": float(abs(shift).max()),
                        "vs_s0_deg": float(abs(a[q] - c.ref[ids])[mask].mean()),
                        "close_changed": int((shift > 1e-5).sum()),
                        "open_changed": int((shift < -1e-5).sum()),
                    }
                )
    table(out / "q_response.csv", movement)
    details = {
        "n_grasps": len(separate) // 3,
        "scores_by_phase": metrics,
        "lower_force_mae_than_within_grasp_shuffle": {
            str(ms): sum(r["full"] < r["shuffled"] for r in separate if r["ms"] == ms) for ms in HORIZONS
        },
        "permutation": "same grasp, stage type, target, and coarse error bin",
        "simulation": paired_summary(out),
    }
    save(out / "review.json", details)
