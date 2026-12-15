"""Derive paired transfer contrasts from the committed hypotheses and time-resolved evidence."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from fv04_data import load_cache
from fv04_fast_eval import CORRECTED, EXTRA, PRIMARY, tuning
from fv04_fast_report import AGG, H, S
from fv04_open_host import verify
from fv04_transfer_check import LOCK, B, reconcile, suite

from lerobot.force_student.pilot_data import sha256_file

F, A = CORRECTED
ALL = PRIMARY + EXTRA
SUMMARIZE = {
    **AGG,
    "mean_entry_s": ("first_entry_s", "mean"),
    "ever_entered": ("first_entry_s", "count"),
    "any_settled": ("any_settled", "sum"),
}
CONTRASTS = [
    ("mae_N", "delta_N"),
    ("initial_N", "initial_N"),
    ("hold_N", "hold_N"),
    ("stops", "stops"),
    ("low_pair", "low_pairs"),
    ("band", "band"),
    ("passed", "passed"),
    ("peak_N", "peak_finger_N"),
    ("peak_over_N", "overshoot_N"),
    ("travel_deg", "travel_deg"),
    ("first_entry_s", "first_entry_s"),
]


def compare_data(root, runs):
    home = root / "aligned_clock"
    settings = tuning(root, "check")
    same = ["run_uid", "split", "profile", "tick_id", "target_N", "gap", "age_ns", "pulse", "seed"]
    collection = []
    init, ids, sample = None, None, None
    for group, ki in [(F, 50.0), (B, 25.0)]:
        source = group.split("/")[1]
        x, y, table, meta = load_cache(home / "data" / source)
        if (
            meta["tuning_sha256"] != sha256_file(settings)
            or meta["teacher"] != ("fixed" if group == F else "reference_B")
            or (json.loads(settings.read_bytes())["fixed"]["pair"] if group == F else meta["gains"])
            != [2.0, ki]
            or set(runs[runs.group.eq(group)].data_sha256) != {meta["fingerprint"]}
        ):
            raise ValueError("Unknown synthetic corpus")
        new = table.tick_id.eq(0).to_numpy()
        if init is not None:
            np.testing.assert_array_equal(init, x[new])
            pd.testing.assert_frame_equal(ids, table[same])
        else:
            init = x[new].copy()
            ids = table[same].copy()
        run_signatures = {}
        for d in sorted((home / group).glob("*/run.json")):
            data = json.loads(d.read_bytes())
            run_signatures[d.parent.name] = (
                data["training_uids"],
                data["dev_uids"],
                data["config"],
                data["initial_sha256"],
            )
        if len(run_signatures) != 25 or (sample is not None and run_signatures != sample):
            raise ValueError("Different training starts or sampling")
        sample = run_signatures
        delta = x[:, 13:15].astype(float).mean(1)
        err = x[:, 9].astype(float)
        expected = ki * 0.02 * np.where(abs(err) > 0.03, err, 0) - 2 * delta
        diff = abs(expected - y)
        for part, n in [("train", 216), ("dev", 48)]:
            pick = table.split.eq(part)
            scores = home / "open" / f"{source}_{part}.csv"
            c = pd.read_csv(scores)
            if len(c) != n or c.stops.any() or c.decisions.sum() != pick.sum() or not pick[new].sum() == n:
                raise ValueError("Different training budget or early stop")
            collection.append(
                {
                    "group": group,
                    "part": part,
                    "settings": sha256_file(settings),
                    "sha256": sha256_file(scores),
                    "gains_Kp": 2.0,
                    "gains_Ki": ki,
                    "conditions": n,
                    "decisions": int(pick.sum()),
                    "clips": int(c.clips.sum()),
                    "low": int(c.low_pair.sum()),
                    "max_diff_deg": diff[pick].max(),
                    "avg_diff_deg": diff[pick].mean(),
                    "different_over_1e_5": int((diff[pick] > 1e-5).sum()),
                    "equal_first_features": int(pick[new].sum()),
                }
            )
    return pd.DataFrame(collection)


def scopes(d, mode):
    yield "all", d
    yield "station_5N", d[d.goal_N.eq(5.0) & d.pulse.eq(0)]
    if mode != "stress":
        yield "interpolation", d[~d.goal_N.isin([1.5, 3.0, 5.0]) & d.goal_N.lt(5)]
        if mode == "check":
            yield "extrapolation", d[d.goal_N.gt(5)]
    yield "closer", d[d.pulse.lt(0)]
    yield "farther", d[d.pulse.gt(0)]


def considered(mode):
    for group in [F, B] if mode == "stress" else [F, A, B]:
        for left, right in [(H, S), ("GRU-Late", "GRU-Early"), ("GRU-Late", H), (S, "MLP-Current")]:
            yield group, left, group, right
        if mode != "stress":
            for right in ("fixed", "adaptive", "original_B"):
                yield group, S, "classic", right
    for method in (S, H):
        yield B, method, F, method
    if mode != "stress":
        yield A, S, F, S


def boot(part):
    # Resample entire contact profiles only after averaging matched starts and seeds.
    average = part.groupby("contact")[["delta_N", "passed", "band", "peak_finger_N"]].mean()
    n = len(average)
    counts = np.random.default_rng(20261215).multinomial(n, [1 / n] * n, size=20_000)
    draws = (counts / n) @ average.to_numpy()
    bounds = np.quantile(draws, [0.025, 0.975], axis=0)
    return {
        f"{key}_{tail}": bounds[i, j]
        for j, key in enumerate(average.columns)
        for i, tail in enumerate(("low", "high"))
    }


def paired(d, mode):
    results = []
    n_cases = len(suite(mode))
    arms = {key: t.set_index("case").sort_index() for key, t in d.groupby(["group", "method", "train_seed"])}
    for ga, ma, gb, mb in considered(mode):
        pieces = []
        for seed in ALL:
            a = arms[ga, ma, seed]
            b = arms[gb, mb, 0 if gb == "classic" else seed]
            ids = [
                "contact",
                "surface",
                "goal_N",
                "gap",
                "pulse",
                "noise_seed",
                "position_age_ms",
                "first_feedback_N",
                "reset_delta",
                "first_decision_ms",
            ]
            pd.testing.assert_frame_equal(a[ids], b[ids], check_exact=True)
            if not a.index.is_unique or len(a) != n_cases:
                raise ValueError("Incomplete pairing")
            v = a[["contact", "goal_N", "pulse"]].assign(seed=seed)
            for k, label in CONTRASTS:
                v[label] = a[k].astype(float) - b[k].astype(float)
            pieces.append(v)
        data = pd.concat(pieces, ignore_index=True)
        for which, seeds in [("primary", PRIMARY), ("replication", EXTRA), ("all", ALL)]:
            for name, part in scopes(data[data.seed.isin(seeds)], mode):
                c = part.groupby("contact").delta_N.mean()
                per_seed = part.groupby("seed").delta_N.mean()
                results.append(
                    {
                        "panel": mode,
                        "group_left": ga,
                        "lhs": ma,
                        "group_right": gb,
                        "rhs": mb,
                        "seeds": which,
                        "scope": name,
                        "n": len(part),
                        "contacts": len(c),
                        "contacts_lower_error": int((c < 0).sum()),
                        "seed_min_N": per_seed.min(),
                        "seed_max_N": per_seed.max(),
                        "pass_left_only": int(part.passed.gt(0).sum()),
                        "pass_right_only": int(part.passed.lt(0).sum()),
                        "entered_both": int(part.first_entry_s.notna().sum()),
                        **{label: part[label].mean() for _, label in CONTRASTS},
                        **(boot(part) if which == "all" else {}),
                    }
                )
    return pd.DataFrame(results)


def summary(frame, mode):
    subsets = []
    for title, keys in [("primary", PRIMARY), ("replication", EXTRA), ("all", ALL)]:
        sample = frame[frame.train_seed.isin((*keys, 0))].copy()
        if title == "replication":
            sample = sample[~sample.group.isin(["classic", "pilot"])]
        for scope, d in scopes(sample, mode):
            subsets.append(
                d.groupby(["group", "method"], as_index=False)
                .agg(**SUMMARIZE)
                .assign(panel=mode, seeds=title, scope=scope)
            )
    return pd.concat(subsets, ignore_index=True)


def merge_check(local, addition):
    prev = pd.concat(
        [pd.read_parquet(local / f"open_{name}.parquet") for name in ("check", "extra")], ignore_index=True
    )
    prev = prev[prev.group.isin((F, A, "classic")) | (prev.group.eq("pilot") & prev.method.eq(S))]
    if prev.duplicated(["case", "train_seed", "group", "method"]).any() or len(prev) != 55 * 720:
        raise ValueError("Missing corrected reference")
    return pd.concat([prev, addition], ignore_index=True)


def sensitivity(root, mode, frame):
    """Diagnose winner changes by contact and isolate the post-dip part of simulated stresses."""
    d = frame[(frame.method == S) & frame.group.isin([B, F])].copy()
    d["valid_peak_N"] = d.peak_N
    d["valid_over_N"] = d.peak_over_N
    d["peak_after_low"] = False
    for (group, seed), part in d.groupby(["group", "train_seed"]):
        if len(part) != len(suite(mode)) or part.case.nunique() != len(part):
            raise ValueError("Missing paired response data")
        if mode == "check" and group == F:
            base = root / "open" / ("check" if seed in PRIMARY else "extra")
        else:
            base = root / "open" / ("transfer_" + mode)
        file = base / (group.replace("/", "_") + f"_{S}_{seed}.npz")
        with np.load(file, allow_pickle=False) as tape:
            raw = tape["raw"][part.case]
            valid = tape["valid"][part.case]
            peak = np.where(valid, raw.max(2), 0).max(1)
            over = np.maximum(
                0.0, np.where(valid, raw.astype(float).mean(2), 0).max(1) - part.goal_N.to_numpy()
            )
            d.loc[part.index, "valid_peak_N"] = peak
            d.loc[part.index, "valid_over_N"] = over
            d.loc[part.index, "peak_after_low"] = peak + 1e-5 < part.peak_N.to_numpy()
    if (d.peak_after_low & ~d.low_pair).any():
        raise ValueError("Cannot attribute high peak to contact loss")
    record = []
    influence = []
    for name, t in scopes(d, mode):
        for seed in (*ALL, 0):
            take = t if seed == 0 else t[t.train_seed.eq(seed)]
            a, b = (
                take[take.group == group].set_index(["train_seed", "case"]).sort_index() for group in (B, F)
            )
            if not a.index.equals(b.index) or a.empty:
                raise ValueError("Invalid subgroup")
            p = a.passed.astype(int) - b.passed.astype(int)
            together = (a.peak_over_N < b.peak_over_N) & (a.travel_deg < b.travel_deg) & (a.band > b.band)
            per_contact = p.groupby(a.contact).sum()
            record.append(
                {
                    "panel": mode,
                    "scope": name,
                    "seed": seed,
                    "n": len(a),
                    "faster_entry_b": int(a.first_entry_s.lt(b.first_entry_s).sum()),
                    "both_entered": int((a.first_entry_s.notna() & b.first_entry_s.notna()).sum()),
                    "simultaneous_b": int(together.sum()),
                    "b_pass": int(a.passed.sum()),
                    "fixed_pass": int(b.passed.sum()),
                    "b_peak_N": a.peak_N.max(),
                    "fixed_peak_N": b.peak_N.max(),
                    "b_peak_pre_low_N": a.valid_peak_N.max(),
                    "fixed_peak_pre_low_N": b.valid_peak_N.max(),
                    "b_peak_after_dip": int(a.peak_after_low.sum()),
                    "fixed_peak_after_dip": int(b.peak_after_low.sum()),
                    "b_mean_build_s": a.built_s.mean(),
                    "fixed_mean_build_s": b.built_s.mean(),
                    "b_build_n": int(a.built.sum()),
                    "fixed_build_n": int(b.built.sum()),
                    "contacts_net_b": int(per_contact.gt(0).sum()),
                    "contacts_net_fixed": int(per_contact.lt(0).sum()),
                    "omit_one_net_min": int(p.sum() - per_contact.max()),
                    "omit_one_net_max": int(p.sum() - per_contact.min()),
                }
            )
            for context, net in per_contact.items():
                mask = a.contact == context
                influence.append(
                    {
                        "panel": mode,
                        "scope": name,
                        "seed": seed,
                        "contact": context,
                        "n": int(mask.sum()),
                        "net_pass": int(net),
                        "omit_net_pass": int(p.sum() - net),
                        "simultaneous_b": int(together[mask].sum()),
                        **{
                            key: float((a[key] - b[key])[mask].mean())
                            for key in (
                                "mae_N",
                                "band",
                                "peak_over_N",
                                "travel_deg",
                                "first_entry_s",
                                "valid_over_N",
                            )
                        },
                    }
                )
    return pd.DataFrame(record), pd.DataFrame(influence)


def export(root, out, local, runs, writer):
    identity = runs.set_index(["group", "method", "train_seed"]).best_sha256.to_dict()
    writer(compare_data(root, runs), out / "transfer_data.csv")
    rollup = {"registration": sha256_file(LOCK)}
    ledger, details, means, pairs, seeds, contacts = [], [], [], [], [], []
    influence, sensitivity_rows = [], []
    for mode in ("check", "stress", "followup"):
        new, proof = reconcile(root, mode)
        if len(new) != len(proof) * len(suite(mode)):
            raise ValueError("Missing candidates")
        for r in proof.itertuples():
            group = "main/pilot" if r.group == "pilot" else r.group
            if r.group != "classic" and r.sha256 != identity[(group, r.method, r.seed)]:
                raise ValueError("Unverified weights")
        ledger.append(proof.assign(panel=mode))
        rollup[mode] = len(new)
        new = new.assign(panel=mode)
        details.append(new)
        new.to_parquet(local / f"transfer_{mode}.parquet", index=False, compression="zstd")
        d = merge_check(local, new) if mode == "check" else new
        diag, inf = sensitivity(root, mode, d)
        sensitivity_rows.append(diag)
        influence.append(inf)
        means.append(summary(d, mode))
        pairs.append(paired(d, mode))
        for scope, part in scopes(d, mode):
            keys = ["group", "method", "train_seed"]
            seeds.append(part.groupby(keys, as_index=False).agg(**SUMMARIZE).assign(panel=mode, scope=scope))
            if scope in ("all", "station_5N"):
                contacts.append(
                    part.groupby(["group", "method", "contact"], as_index=False)
                    .agg(**SUMMARIZE)
                    .assign(panel=mode, scope=scope)
                )
        print("verified", mode, len(new), flush=True)
    for name, pieces in [
        ("files", ledger),
        ("summary", means),
        ("pairs", pairs),
        ("seeds", seeds),
        ("contacts", contacts),
        ("sensitivity", sensitivity_rows),
        ("influence", influence),
    ]:
        writer(pd.concat(pieces, ignore_index=True), out / f"transfer_{name}.csv")
    keys = [
        "panel",
        "case",
        "contact",
        "goal_N",
        "gap",
        "pulse",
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
        "built_s",
        "peak_N",
        "peak_over_N",
        "peak_delta_deg",
        "travel_deg",
    ]
    pd.concat(details, ignore_index=True)[keys].to_csv(
        out / "transfer_trials.csv.gz",
        index=False,
        lineterminator="\n",
        float_format="%.12g",
        compression={"method": "gzip", "mtime": 0},
    )
    bench = verify(root / "open/host_b", low_gain=True)
    if any(identity[(r.group, S, r.seed)] != r.weight for r in bench.itertuples()):
        raise ValueError("Unmatched wall-clock model")
    writer(bench, out / "transfer_host.csv")
    rollup["realtime_fake"] = len(bench)
    rollup["path_diagnostics"] = runtime_segments(root, out, writer)
    return rollup


def runtime_segments(root, out, writer):
    """Time the measured parts of the decision path. Do not subtract unrelated clock domains."""
    from fv04_bench_audit import read_stream

    records = []
    for name in ("host", "host_b", "latency_normal", "latency_between"):
        directory = root / "open" / name
        index = json.loads((directory / "index.json").read_bytes())
        for desc in index["records"]:
            position = desc["ordinal"]
            d = directory / f"run_{position:03}"
            rows, raw, _, v = read_stream(d)
            if (
                desc["receipt"] != sha256_file(d / "execution.json")
                or desc["weight"] != v["identity"]["sha256"]
            ):
                raise ValueError("Changed runtime record")
            stamps = {}
            if name.startswith("latency"):
                detail = json.loads((d / "instrument.json").read_bytes())
                stamps = {r[0]: r[1:3] for r in detail["times"]}
            records.append(segment_summary(rows, raw, v, stamps, name, position))
    for session in sorted((root / "field").glob("*/physical-01")):
        from fv04_transfer import events

        rows, raw, _ = events(session / "trace")
        v = json.loads((session / "execution.json").read_bytes())
        records.append(segment_summary(rows, raw, v, {}, "physical", int(session.parent.name[-2:])))
    a = pd.DataFrame(records)
    writer(a, out / "decision_timing.csv")
    return len(a)


def segment_summary(rows, raw, v, stamps, name, position):
    stages = []
    for r in rows:
        pred = r.get("student_prediction")
        if not pred:
            continue
        t = r["decision_anchor_ns"]
        accepted = r["send_status"] == "submitted"
        begin, end = stamps.get(r["tick_id"], (None, None))
        rec = {
            "tick": r["tick_id"],
            "inference": pred["inference_ms"],
            "age": r["force_age_ns"] * 1e-6,
            "expired": r.get("failure_reason") == "decision_expired",
            "submitted": accepted,
        }
        if begin is not None:
            rec.update(before=(begin - t) * 1e-6)
        if accepted:
            call, write_start, write_end, ret, commit = [
                r[k]
                for k in (
                    "adapter_call_ns",
                    "send_start_ns",
                    "send_end_ns",
                    "adapter_return_ns",
                    "commit_check_ns",
                )
            ]
            if not t <= call <= write_start <= write_end <= ret <= commit:
                raise ValueError("Unexpected time order")
            rec.update(
                until_adapter=(call - t) * 1e-6,
                write=(write_end - write_start) * 1e-6,
                adapter=(ret - call) * 1e-6,
                submit_to_check=(commit - write_end) * 1e-6,
                total=(commit - t) * 1e-6,
                remaining=(r["effective_send_deadline_ns"] - commit) * 1e-6,
            )
            if end is not None:
                rec.update(after=(call - end) * 1e-6)
        stages.append(rec)
    gap = v["score"]["primary"]["longest_gap_ns"]
    item = {
        "series": name,
        "ordinal": position,
        "revision": v["code"],
        "weight": v["identity"]["sha256"],
        "source": v["identity"]["training_source"],
        "seed": v["identity"]["seed"],
        "complete": v["window_pass"],
        "passed": v["force_pass"],
        "n": len(stages),
        "raw": len(raw),
        "gap_ms": gap * 1e-6 if gap is not None else None,
        "gap_over_10ms": (gap > 10_000_000) if gap is not None else None,
    }
    if stages:
        stats = pd.DataFrame(stages)
        item.update(
            submitted=int(stats.submitted.sum()),
            expired=int(stats.expired.sum()),
            expired_and_sent=int((stats.expired & stats.submitted).sum()),
        )
        for k in (
            "inference",
            "age",
            "before",
            "after",
            "until_adapter",
            "write",
            "adapter",
            "submit_to_check",
            "total",
            "remaining",
        ):
            if k in stats:
                item[f"{k}_med_ms"] = stats[k].median()
                item[f"{k}_p99_ms"] = stats[k].quantile(0.99)
                item[f"{k}_max_ms"] = stats[k].max()
                if k == "remaining":
                    item["remaining_min_ms"] = stats[k].min()
        if stats.expired.any():
            bad = stats[stats.expired].iloc[0]
            item.update(
                expired_tick=bad.tick, expired_inference_ms=bad.inference, expired_wait_ms=bad.get("before")
            )
    return item
