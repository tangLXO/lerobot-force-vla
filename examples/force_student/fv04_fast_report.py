"""Reconcile open-start receipts, compare whole profiles and keep legacy and corrected clocks separate."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from fv04_data import load_cache
from fv04_fast import SOURCES
from fv04_fast_eval import CORRECTED, EXTRA, NEW, PRIMARY, source, tuning, validated
from fv04_open_host import verify

from lerobot.force_student.fv04 import METHODS
from lerobot.force_student.pilot_data import sha256_file

S = "MLP-Summary"
H = "MLP-History"
CURRENT = "MLP-Current"
AGG = {
    "n": ("case", "size"),
    "conditions": ("case", "nunique"),
    "stops": ("stops", "sum"),
    "low_pairs": ("low_pair", "sum"),
    "complete": ("complete", "sum"),
    "built": ("built", "sum"),
    "stable": ("end_stable", "sum"),
    "passed": ("passed", "sum"),
    "field_band_pass": ("field_band_pass", "sum"),
    "coverage": ("coverage", "mean"),
    "band": ("band", "mean"),
    "planned_N": ("mae_N", "mean"),
    "observed_N": ("observed_N", "mean"),
    "early_N": ("initial_N", "mean"),
    "hold_N": ("hold_N", "mean"),
    "last_1s_bias_N": ("final_bias_N", "mean"),
    "peak_N": ("peak_N", "max"),
    "mean_peak_N": ("peak_N", "mean"),
    "above_six": ("above_six", "sum"),
    "max_delta_deg": ("peak_delta_deg", "max"),
    "settled_s": ("built_s", "median"),
    "time_to_band_s": ("first_entry_s", "median"),
    "overshoot_N": ("peak_over_N", "mean"),
    "travel": ("travel_deg", "mean"),
    "estimates": ("estimates", "sum"),
    "changed": ("changed", "sum"),
    "usable": ("usable", "sum"),
    "multipliers": ("multipliers", "sum"),
    "decisions": ("decisions", "sum"),
}


def read(path):
    return json.loads(path.read_bytes())


def grouped(df, extra=()):
    return df.groupby(["group", "method", *extra], as_index=False, dropna=False).agg(**AGG)


def training_sets():
    return [("relative", s, METHODS, PRIMARY) for s in SOURCES] + [
        ("aligned", s, METHODS, PRIMARY + EXTRA) for s in (*SOURCES, "open_b")
    ]


def pair_summary(data, groups, train_seeds):
    """Pair individual seeds without treating their trajectories as independent material conditions."""
    records = []
    for group in groups:
        for lhs, rhs in [
            (H, S),
            ("GRU-Late", "GRU-Early"),
            (S, CURRENT),
            (S, "adaptive"),
            (S, "fixed"),
            (H, "adaptive"),
            ("GRU-Late", H),
        ]:
            diffs = []
            for seed in train_seeds:
                a = (
                    data[(data.group == group) & (data.method == lhs) & (data.train_seed == seed)]
                    .set_index("case")
                    .sort_index()
                )
                if rhs in METHODS:
                    b = (
                        data[(data.group == group) & (data.method == rhs) & (data.train_seed == seed)]
                        .set_index("case")
                        .sort_index()
                    )
                else:
                    b = data[(data.group == "classic") & (data.method == rhs)].set_index("case").sort_index()
                if len(a) != 720 or not a.index.equals(b.index):
                    raise ValueError("Unpaired clock comparison")
                d = pd.DataFrame({"contact": a.contact, "goal": a.goal_N, "pulse": a.pulse, "seed": seed})
                for k in (
                    "mae_N",
                    "initial_N",
                    "hold_N",
                    "band",
                    "passed",
                    "stops",
                    "low_pair",
                    "peak_N",
                    "travel_deg",
                ):
                    d[k] = a[k].astype(float) - b[k].astype(float)
                diffs.append(d)
            paired = pd.concat(diffs)
            for label, part in [
                ("all", paired),
                ("station_5N", (paired[(paired.goal == 5) & (paired.pulse == 0)])),
                ("interpolation", paired[paired.goal.isin([2, 4.25])]),
                ("extrapolation", paired[paired.goal > 5]),
            ]:
                contacts = part.groupby("contact").mae_N.mean().to_numpy()
                by_seed = part.groupby("seed").mae_N.mean()
                if not len(contacts) == 6:
                    raise ValueError("Missing contacts")
                index = np.random.default_rng(20261215).integers(len(contacts), size=(20000, len(contacts)))
                bootstrap = contacts[index].mean(1)
                records.append(
                    {
                        "group": group,
                        "lhs": lhs,
                        "rhs": rhs,
                        "seeds": "-".join(map(str, train_seeds)),
                        "scope": label,
                        "n": len(part),
                        "contacts": len(contacts),
                        "contacts_win": int((contacts < 0).sum()),
                        "delta_N": float(part.mae_N.mean()),
                        "lower_N": float(np.quantile(bootstrap, 0.025)),
                        "upper_N": float(np.quantile(bootstrap, 0.975)),
                        "min_seed_N": float(by_seed.min()),
                        "max_seed_N": float(by_seed.max()),
                        "initial_N": float(part.initial_N.mean()),
                        "hold_N": float(part.hold_N.mean()),
                        "pass_fraction": float(part.passed.mean()),
                        "band_fraction": float(part.band.mean()),
                        "additional_stops": int(part.stops.sum()),
                        "additional_low": int(part.low_pair.sum()),
                        "peak_N": float(part.peak_N.mean()),
                        "travel": float(part.travel_deg.mean()),
                    }
                )
    return pd.DataFrame(records)


def compare_clock(frame, mode):
    cells = frame.copy()
    cells["base"] = cells.case // 4
    if not cells.groupby(["group", "method", "train_seed", "base"]).position_age_ms.nunique().eq(4).all():
        raise ValueError("Incomplete age crossing")
    want = ["contact", "goal_N", "gap", "surface", "noise_seed", "pulse", "reset_force_N"]
    if mode == "feedback_ages":
        want += ["reset_delta", "reset_lead_deg", "first_feedback_N", "initial_age_ms"]
    if cells.groupby(["group", "method", "train_seed", "base"])[want].nunique().ne(1).any().any():
        raise ValueError("Unexpected change in pre-feedback factors")
    stats = grouped(cells, ("position_age_ms",))
    stats["mode"] = mode
    a = cells[cells.position_age_ms == cells.position_age_ms.min()].copy()
    b = cells[cells.position_age_ms == cells.position_age_ms.max()].copy()
    keys = ["group", "method", "train_seed", "base"]
    values = ["mae_N", "band", "peak_N", "passed", "reset_delta", "first_feedback_N", "final_bias_N"]
    a, b = [v.set_index(keys)[values].sort_index().astype(float) for v in (a, b)]
    if not a.index.equals(b.index):
        raise ValueError("Unpaired clock changes")
    deltas = (b - a).reset_index()
    deltas["mode"] = mode
    return stats, deltas


def verified_grid(root, runs):
    records = []
    basis = []
    for mode, name in (("legacy", "relative"), ("check", "aligned")):
        path = tuning(root, mode)
        h = read(path)
        for k in ("adaptive", "fixed"):
            if len(h[k]["grid"]) != 64 or min(h[k]["grid"], key=lambda v: v["key"])["key"] != h[k]["key"]:
                raise ValueError("Incomplete equal-budget tuning")
            for a in h[k]["grid"]:
                records.append(
                    {
                        "clock": mode,
                        "method": k,
                        "selected": [a["kp"], a["ki"]] == h[k]["pair"],
                        "sha256": sha256_file(path),
                        "code": h["code"],
                        "reference": h["reference"],
                        "slopes": h["slopes"],
                        **a,
                    }
                )
        seen = None
        for source_name in SOURCES:
            directory = path.parent.parent / "data" / source_name
            x, y, t, m = load_cache(directory)
            if m["tuning_sha256"] != sha256_file(path) or set(
                runs.loc[runs.group.eq(name + "/" + source_name), "data_sha256"]
            ) != {m["fingerprint"]}:
                raise ValueError("Unverified labels")
            keys = t[["run_uid", "tick_id", "target_N", "gap", "age_ns", "seed", "pulse"]]
            if seen is not None:
                pd.testing.assert_frame_equal(keys, seen)
            seen = keys
            # Invert the recorded teacher formula directly, using only the current error and adjacent change.
            change = x[:, 13:15].astype(float).mean(1)
            err = x[:, 9].astype(float)
            kp, ki = h["fixed"]["pair"]
            nominal = ki * 0.02 * np.where(abs(err) > 0.03, err, 0.0) - kp * change
            diff = abs(nominal - y)
            for part in ("train", "dev"):
                orig = path.parent / f"{source_name}_{part}.csv"
                corpus = pd.read_csv(orig)
                sel = t.split == part
                if not (corpus.stops.sum() == 0 and corpus.decisions.sum() == int(sel.sum())):
                    raise ValueError("Unaccounted protected teacher")
                criterion = corpus.goal_N == 5.0
                basis.append(
                    {
                        "clock": mode,
                        "teacher": source_name,
                        "split": part,
                        "conditions": len(corpus),
                        "decisions": int(sel.sum()),
                        "stops": int(corpus.stops.sum()),
                        "low": int(corpus.low_pair.sum()),
                        "above6_at5": int(corpus.loc[criterion, "above_six"].sum()),
                        "n5": int(criterion.sum()),
                        "mean_diff_fixed_deg": float(diff[sel].mean()),
                        "peak_diff_fixed_deg": float(diff[sel].max()),
                        "over_1e_5_deg": int((diff[sel] > 1e-5).sum()),
                        "changes": int(corpus.changed.sum()),
                        "usable": int(corpus.usable.sum()),
                        "new_estimates": int(corpus.estimates.sum()),
                        "sha256": sha256_file(orig),
                    }
                )
    return pd.DataFrame(records), pd.DataFrame(basis)


def other_studies(root, out, local, runs, writer, full):
    base = root / "open"
    info = {}
    for name in ("stress", "boundary"):
        folder = base / name
        index = read(folder / "index.json")
        records = index["files"]
        if name == "stress":
            if (
                sha256_file(folder / "same_observations.csv") != index["same"]
                or sha256_file(folder / "protocol.json") != index["plan"]
            ):
                raise ValueError("Stress plan hash failure")
            writer(
                pd.read_csv(folder / "same_observations.csv", dtype={"attempt": str}),
                out / "open_projected.csv",
            )
        else:
            if sha256_file(folder / "bounds.csv") != index["bounds_sha256"]:
                raise ValueError("Changed feature ranges")
            writer(pd.read_csv(folder / "bounds.csv"), out / "open_feature_ranges.csv")
        trials = []
        for row in records:
            p = folder / row["name"]
            group = row.get("group", "shared/workspace")
            method = row["method"]
            seed = row["train_seed"]
            if group == "classic":
                expected = sha256_file(tuning(root, "check"))
            else:
                expected = runs.loc[
                    (runs.group == source(group, method))
                    & (runs.method == method)
                    & (runs.train_seed == seed),
                    "best_sha256",
                ].item()
            if (
                sha256_file(p.with_suffix(".csv")) != row["table_sha256"]
                or sha256_file(p.with_suffix(".npz")) != row["trace_sha256"]
                or row["weight"] != expected
            ):
                raise ValueError("Invalid intervention evidence")
            table = pd.read_csv(p.with_suffix(".csv"), float_precision="round_trip")
            with np.load(p.with_suffix(".npz")) as arrays:
                measured = arrays["raw"]
                valid = arrays["valid"]
                known = valid[:, :-1] & valid[:, 1:]
                ae = abs(measured.astype(float).mean(2)[:, :-1] - table.goal_N.to_numpy()[:, None])
                np.testing.assert_allclose((known & (ae <= 0.25)).sum(1) / 1200.0, table.band)
                np.testing.assert_allclose(np.where(known, ae, 14.709975).mean(1), table.mae_N)
                np.testing.assert_allclose(
                    np.where(arrays["recorded"], measured.max(2), 0).max(1), table.peak_N
                )
            if name == "boundary":
                table = table.assign(group=group, method=method, train_seed=seed, treatment=row["treatment"])
                if row["treatment"] == "no_change":
                    actual = full[(full.group == group) & (full.method == method) & (full.train_seed == seed)]
                    for metric in ["case", "band", "mae_N", "peak_N", "stops", "low_pair"]:
                        np.testing.assert_allclose(actual[metric], table[metric], rtol=1e-8)
            trials.append(table)
        d = pd.concat(trials, ignore_index=True)
        d.to_parquet(local / f"open_{name}.parquet", index=False, compression="zstd")
        info[name] = len(d)
        writer(pd.DataFrame(records).assign(code=index["code"]), out / f"open_{name}_files.csv")
        if name == "stress":
            writer(grouped(d, ("displacement_deg",)), out / "open_stress.csv")
            writer(grouped(d, ("displacement_deg", "train_seed")), out / "open_stress_seeds.csv")
            q = d[
                ((d.group == "aligned/open_fixed") & d.train_seed.eq(42) & d.method.eq(S))
                | (d.group == "pilot")
                | (d.group == "classic")
            ]
            writer(
                grouped(q, ("stiffness", "servo_ms", "displacement_deg")), out / "open_stress_response.csv"
            )
        else:
            writer(grouped(d, ("treatment",)), out / "open_boundary.csv")
            writer(grouped(d, ("treatment", "train_seed", "gap")), out / "open_boundary_seeds.csv")
    return info


def export(root, out, local, runs, writer, *, with_host=True):
    data = {}
    ledger = []
    directory = root / "open"
    for mode in ("legacy", "check", "extra", "ages", "feedback_ages"):
        d, e = validated(root, directory / mode, mode, runs)
        data[mode] = d
        ledger.append(e.assign(mode=mode))
        d.to_parquet(local / f"open_{mode}.parquet", index=False, compression="zstd")
        print("verified", mode, len(d), flush=True)
    writer(pd.concat(ledger), out / "open_traces.csv")
    trials = pd.concat([data["check"], data["extra"]], ignore_index=True)
    if trials.duplicated(["group", "method", "case", "train_seed"]).any():
        raise ValueError("Duplicated trial")
    stats = []
    for label, frame in [
        ("legacy", data["legacy"]),
        ("primary", data["check"]),
        ("extra", data["extra"]),
        ("corrected_all", trials),
    ]:
        for selection, t in [
            ("all", frame),
            ("station_5N", frame[(frame.goal_N == 5.0) & (frame.pulse == 0)]),
        ]:
            stats.append(grouped(t).assign(version=label, scope=selection))
    writer(pd.concat(stats), out / "open_methods.csv")
    writer(grouped(trials, ("train_seed",)), out / "open_seeds.csv")
    writer(grouped(trials, ("contact",)), out / "open_contacts.csv")
    writer(grouped(trials, ("goal_N", "pulse")), out / "open_conditions.csv")
    writer(
        pd.concat(
            [
                pair_summary(data["legacy"], NEW, PRIMARY).assign(version="legacy"),
                pair_summary(data["check"], CORRECTED, PRIMARY).assign(version="primary"),
                pair_summary(trials, CORRECTED, EXTRA).assign(version="extra"),
                pair_summary(trials, CORRECTED, PRIMARY + EXTRA).assign(version="corrected_all"),
            ]
        ),
        out / "open_paired.csv",
    )
    ag = [compare_clock(data[s], s) for s in ("ages", "feedback_ages")]
    writer(pd.concat([a for a, _ in ag]), out / "open_ages.csv")
    writer(pd.concat([b for _, b in ag]), out / "open_age_pairs.csv")
    a, b = verified_grid(root, runs)
    writer(a, out / "open_tuning.csv")
    writer(b, out / "open_demonstrations.csv")
    take = trials[trials.group.isin(["classic", "pilot", *CORRECTED])]
    keys = [
        "case",
        "contact",
        "goal_N",
        "pulse",
        "gap",
        "noise_seed",
        "position_age_ms",
        "group",
        "method",
        "train_seed",
        "passed",
        "stops",
        "low_pair",
        "coverage",
        "band",
        "mae_N",
        "observed_N",
        "initial_N",
        "hold_N",
        "first_entry_s",
        "peak_N",
        "peak_delta_deg",
    ]
    take[keys].to_csv(
        out / "open_trials.csv.gz",
        index=False,
        lineterminator="\n",
        float_format="%.12g",
        compression={"method": "gzip", "mtime": 0},
    )
    rollup = {m: len(d) for m, d in data.items()}
    rollup.update(other_studies(root, out, local, runs, writer, data["check"]))
    if with_host:
        bench = verify(directory / "host")
        if not set(bench.weight).issubset(runs.best_sha256):
            raise ValueError("Unknown bench weight")
        writer(bench, out / "open_host.csv")
        rollup.update(real_time_fake=len(bench))
    return rollup
