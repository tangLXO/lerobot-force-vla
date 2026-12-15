"""Test whether the measured increment is already determined by the causal two-term I-P inputs.

All estimates are offline diagnostics. Do not deploy them, feed V rows to training, or fill missing D impulses.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_action_queries import inputs, samples
from fv04_bench import revision, save_json
from fv04_observed import read
from fv04_regrasp_report import emit
from fv04_static_data import audit_placement, authorized_series, interrupted_a

from lerobot.force_student.fv04 import COLUMNS


def terms(x):
    """I-P sufficient inputs, with sign and deadband matching the actual operator implementation."""

    def col(name):
        return x[:, COLUMNS.index(name)].astype(np.float64)

    support = col("prev_valid")
    if not np.all(support == 1):
        raise ValueError("Missing previous observed force")
    error = col("error_N")
    p = -(col("prev_diff_L") + col("prev_diff_R")) / 2
    i = col("dt_s") * np.where(np.abs(error) > 0.03, error, 0.0)
    return np.stack((p, i), axis=1)


def ledger(root, include_dev):
    """Only records whose operator and electrical closure have both been checked are eligible."""
    if include_dev:
        for site, r, _ in authorized_series(root, training_and_partial_dev=include_dev == "through-D20"):
            if r["station"] != "D14":
                yield site, r, False if r["station"] == "D20" else None
        return
    marker, a, verified = interrupted_a(root)
    for item, event in zip(a["order"][:6], verified, strict=True):
        yield marker.parent, item, event["passed"]
    for name, folder in [
        ("train-A", "teacher25r"),
        ("train-B", "teacher25b"),
    ]:
        rows, _ = audit_placement(root, name, folder)
        d = root / folder / name
        for r in rows:
            yield d, r, None


def trace_inputs(root, tables, include_dev):
    v, obs, raw = samples(root, tables)
    frames = [obs.assign(source="V", split="comparison", eligible=False)]
    xs = [v]
    for folder, item, verified in ledger(root, include_dev):
        path = folder / item["station"] / "physical-01"
        r = read(path / "execution.json")
        if verified is not None and r["force_pass"] != verified:
            raise ValueError("Unexpected force outcome")
        if (
            r["identity"]["method"] != "fixed_ip"
            or bool(r["window_pass"]) != (item["station"] != "D20")
            or r["controller"]["teacher"]["kp_deg_per_N"] != 2.0
            or r["controller"]["teacher"]["ki_deg_per_N_s"] != 25.0
        ):
            raise ValueError("Incorrect demonstration")
        x, f, m = inputs(path, item["station"], "fixed", item["slot"], item["target_N"])
        np.testing.assert_allclose(f.raw, f.demo, rtol=0, atol=1e-8)
        xs.append(x)
        frames.append(f.assign(source="D", split=item["split"], eligible=bool(r["force_pass"])))
        raw.append(m)
    return np.concatenate(xs), pd.concat(frames, ignore_index=True), raw


def fit_coefficients(u, y, active):
    """Regression of realized D increments only on the already specified P and I basis."""
    x = u[active]
    beta, _, rank, s = np.linalg.lstsq(x, y[active], rcond=None)
    if rank != 2 or not np.isfinite(beta).all():
        raise ValueError("Unidentified gains")
    return beta, float(s[0] / s[-1])


def analysis(root, tables, out, include_dev):
    x, o, registry = trace_inputs(root, tables, include_dev)
    u = terms(x)
    nominal = u @ np.array([2.0, 25.0])
    eligible = ((o.source == "D") & (o.split == "train") & o.eligible).to_numpy()
    realized = o.delta_deg.to_numpy()
    baseline = o.demo.to_numpy()
    beta, cond = fit_coefficients(u, realized, eligible)
    detail = []
    for role in ("A", "B", "2N", "3N", "both"):
        m = (
            o.slot.eq(role)
            if role in ("A", "B")
            else o.target_N.eq(int(role[0]))
            if role != "both"
            else o.source.eq("D")
        )
        mask = eligible & m.to_numpy()
        weight, condition = fit_coefficients(u, realized, mask)
        detail.append(
            {
                "training_sources": role,
                "motions": o.loc[mask, "station"].nunique(),
                "rows": int(mask.sum()),
                "inferred_kp": weight[0],
                "inferred_ki": weight[1],
                "condition": condition,
                "training_mae_deg": np.abs((u @ weight - realized)[mask]).mean(),
            }
        )
    predicted = u @ beta
    result = []
    for (source, part, slot, target, name), idx in o.groupby(
        ["source", "split", "slot", "target_N", "station"]
    ).indices.items():
        mode = o.loc[idx[0], "role"]
        # V has no D labels. Compare only against the prescribed analytic query on V.
        label = realized[idx] if source == "D" else baseline[idx]
        for phase in ("all", "initial", "middle", "last"):
            select = (
                np.ones(len(idx), dtype=bool) if phase == "all" else o.loc[idx, "phase"].eq(phase).to_numpy()
            )
            j = idx[select]
            if not len(j):
                continue
            z = label[select]
            p, i = u[j, 0] * 2.0, u[j, 1] * 25.0
            result.append(
                {
                    "source": source,
                    "split": part,
                    "station": name,
                    "object": slot,
                    "target_N": target,
                    "role": mode,
                    "label": "realized" if source == "D" else "formula_at_V",
                    "eligible": bool(o.loc[idx[0], "eligible"]),
                    "phase": phase,
                    "samples": len(j),
                    "previous_force_term_abs_deg": np.abs(p).mean(),
                    "current_error_term_abs_deg": np.abs(i).mean(),
                    "full_mae_deg": np.abs(z - nominal[j]).mean(),
                    "full_max_deg": np.abs(z - nominal[j]).max(),
                    "without_previous_mae_deg": np.abs(z - i).mean(),
                    "without_error_mae_deg": np.abs(z - p).mean(),
                    "fit_mae_deg": np.abs(z - predicted[j]).mean(),
                    "feature_reference_difference_deg": np.abs(nominal[j] - baseline[j]).max(),
                    "deadband_mismatches": int(
                        sum((np.abs(o.loc[j, "force_N"].to_numpy() - target) > 0.03) != (i != 0))
                    ),
                }
            )
    out.mkdir(parents=True, exist_ok=False)
    emit(pd.DataFrame(detail), out / "inferred.csv")
    d = pd.DataFrame(result)
    emit(d, out / "verified.csv")
    compact = d.groupby(["source", "split", "eligible", "phase"], as_index=False).agg(
        motions=("station", "size"),
        samples=("samples", "sum"),
        mean_abs_error_deg=("full_mae_deg", "mean"),
        max_abs_error_deg=("full_max_deg", "max"),
        omit_previous_deg=("without_previous_mae_deg", "mean"),
        omit_error_deg=("without_error_mae_deg", "mean"),
        train_fit_error_deg=("fit_mae_deg", "mean"),
        from_features_deg=("feature_reference_difference_deg", "max"),
        deadband_mismatches=("deadband_mismatches", "sum"),
    )
    emit(compact, out / "summary.csv")
    save_json(
        out / "check.json",
        {
            "code": revision(),
            "measured_D_only": True,
            "verification_sources": registry,
            "include_dev": include_dev,
            "condition": cond,
            "coefficients": beta.tolist(),
            "training": sorted(o.loc[eligible, "station"].unique().tolist()),
        },
    )
    print(compact[compact.phase == "all"].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "tables", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--include-dev", action="store_true")
    flags.add_argument("--through-d20", dest="include_dev", action="store_const", const="through-D20")
    analysis(**vars(p.parse_args()))
