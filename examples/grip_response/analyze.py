"""Offline response estimates. No device imports or learned controller dependencies."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .evidence import HS, KS, MS, audit, band, causal, onset, ridge, write

GRID = np.arange(-600, 600.1, 2.5)
PAIR = ("SC", "PC", "SP")
SIG = ("force_N", "angle_deg", "command_deg")


def load(path):
    with path.open(encoding="utf8") as f:
        return json.load(f)


def lines(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def stats(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    lo, mid, hi = np.percentile(x, [25, 50, 75])
    return {"n": len(x), "median": mid, "p25": lo, "p75": hi, "low": min(x), "high": max(x)}


def series(t, values, at, age, arrival=None, seq=None):
    t = np.asarray(t)
    values = np.asarray(values)
    if arrival is None:
        arrival = t
    if seq is None:
        seq = np.arange(len(t))
    idx = causal(t, arrival, seq, np.isfinite(values), at, age)
    return np.where(idx >= 0, values[idx], np.nan), np.where(idx >= 0, np.asarray(seq)[idx], np.nan)


def history(rows, raw, zero, h):
    """Two equal time bins at every positive H, retaining fixed dimensions."""
    d = zero["decision_anchor_ns"]
    s = zero["close_sign"]
    f = zero["force_mean_N"]
    q = s * zero["q_measured_deg"]
    u = s * zero["q_prev_sent_deg"]
    base = [f, q, u - q]
    if h == 0:
        return np.array(base + [0.0] * 8)
    end = d - np.array([h, h / 2, 0]) * MS
    prior = [r for r in rows if write(r) is not None and r["send_end_ns"] <= d]
    stamps = [r["feedback_received_ns"] for r in prior] + [zero["feedback_received_ns"]]
    angles = [s * r["q_measured_deg"] for r in prior] + [q]
    qs, _ = series(stamps, angles, end, 30 * MS)
    us, _ = series(
        [write(r) for r in prior],
        [s * r["q_sent_deg"] for r in prior],
        end,
        30 * MS,
        [r["send_end_ns"] for r in prior],
    )
    source, arrival, seq, force = raw
    for j in range(2):
        a, b = end[j : j + 2]
        idx = (source > a) & (source <= b) & (arrival <= b) & np.isfinite(force)
        ok = np.max(np.diff(np.r_[a, np.sort(source[idx]), b])) <= 7.5 * MS
        base.extend(
            [
                force[idx].mean() - f if idx.any() and ok else np.nan,
                us[j + 1] - us[j],
                qs[j + 1] - qs[j],
                us[j] - qs[j],
            ]
        )
    return np.asarray(base)


def feature(x, arm, delta, k, action):
    # The known position-increment prefix is exactly described by these two entries.
    u = (
        np.array([delta if arm != "C" else 0.0, -delta if (arm == "P" and k >= 2) else 0.0])
        if action
        else np.zeros(2)
    )
    return np.r_[x, u, np.outer(u, x).ravel()]


def extract(trial, rows, raw, batch, codes):
    a = audit(rows, trial["arm"], batch["delta_deg"], codes)
    info = {
        **trial,
        **a,
        "object": batch["obj"],
        "delta": batch["delta_deg"],
        "run": batch["run"],
        "commit": batch["commit"],
        "unloaded": any(r.get("unloaded") for r in rows),
    }
    fault = next((r for r in rows if r.get("failure_reason")), None)
    if fault:
        info["fault"] = fault["failure_reason"]
    if not rows:
        return info, None
    source, arrival, seq, f = raw
    lo = rows[0]["decision_anchor_ns"]
    hi = rows[-1]["decision_anchor_ns"]
    mask = (arrival >= lo) & (arrival <= hi)
    source, arrival, seq, f = raw = [x[mask] for x in raw]
    info["raw_count"] = len(f)
    for side in ("left", "right"):
        info[f"{side}_peak_N"] = max(
            (r[f"force_{side}_N"] for r in rows if r.get("force_valid")), default=None
        )
    if "t0" not in a or not len(f):
        return info, None
    t0 = a["t0"]
    wave = [r for r in rows if "wave_tick" in r]
    zero = wave[0]
    d = zero["decision_anchor_ns"]
    sign = zero["close_sign"]
    f0 = zero["force_mean_N"]
    q0 = zero["q_measured_deg"]
    u0 = a["q0"]
    past = [r for r in rows if r.get("feedback_valid") and r["decision_anchor_ns"] <= d]
    prior = past[-3]
    valid = [r for r in rows if r.get("feedback_valid")]
    stamps = [r["feedback_received_ns"] for r in valid]
    angles = [r["q_measured_deg"] for r in valid]
    for r in rows:
        if cf := r.get("command_feedback"):
            stamps.append(cf["receive_timestamp_ns"])
            angles.append(cf["position_deg"])
    sent = [r for r in rows if write(r) is not None]
    times = np.array([write(r) for r in sent])
    at = t0 + GRID * MS
    fy, fs = series(source, f, at, 7.5 * MS, arrival, seq)
    qy, qs = series(stamps, angles, at, 30 * MS, seq=stamps)
    uy, us = series(times, [r["q_sent_deg"] for r in sent], at, 30 * MS)
    y = np.array([fy - f0, sign * (qy - q0), sign * (uy - u0)])
    ids = np.array([fs, qs, us])
    alt_ms = (zero["per_joint_results"][0]["send_end_ns"] - t0) / MS
    fy_alt, fs_alt = series(source, f, at + alt_ms * MS, 7.5 * MS, arrival, seq)
    bad = a["cut_ms"] <= GRID
    y[:, bad] = np.nan
    ids[:, bad] = np.nan
    seconds = (d - prior["decision_anchor_ns"]) / 1e9
    history_span = (d - source.min()) / MS
    info.update(
        trigger_N=f0,
        trigger_deg=q0,
        first_sent_deg=zero["q_sent_deg"],
        next_sent_deg=wave[1]["q_sent_deg"] if len(wave) > 1 else None,
        next_increment_deg=wave[1].get("delta_final_deg") if len(wave) > 1 else None,
        left_at_trigger_N=zero["force_left_N"],
        right_at_trigger_N=zero["force_right_N"],
        measured_delta_600_deg=y[1, -1],
        mean_delta_600_N=y[0, -1],
        command_delta_600_deg=y[2, -1],
        contact_ms=zero["contact_age_ms"],
        lead_deg=sign * (u0 - q0),
        slope_N_s=(f0 - prior["force_mean_N"]) / seconds,
        speed_deg_s=sign * (q0 - prior["q_measured_deg"]) / seconds,
        decision_to_write_ms=(t0 - d) / MS,
        receipt_lag_ms=(zero["per_joint_results"][0]["send_end_ns"] - t0) / MS,
        pre_ms=history_span,
        post_ms=(source.max() - t0) / MS,
        max_raw_gap_ms=np.max(np.diff(source)) / MS,
        invalid_raw=int(np.sum(~np.isfinite(f))),
        sequence_gaps=int(np.sum(np.diff(seq) != 1)),
        age_p95_ms=np.percentile([r["force_age_ns"] for r in valid if r["force_age_ns"] is not None], 95)
        / MS,
        raw_hz=(len(source) - 1) * 1e9 / (source[-1] - source[0]),
        command_hz=(len(times) - 1) * 1e9 / (times[-1] - times[0]),
        raw_p95_ms=np.percentile(np.diff(source), 95) / MS,
        arrival_p95_ms=np.percentile(arrival - source, 95) / MS,
        force_age_max_ms=max(r["force_age_ns"] for r in valid if r["force_age_ns"] is not None) / MS,
        write_max_ms=np.max(np.diff(times)) / MS,
        joint_p95_ms=np.percentile(np.diff([r["feedback_received_ns"] for r in valid]), 95) / MS,
        missing_grid=int(np.sum(~np.isfinite(fy[GRID >= 0]))),
        write_p95_ms=np.percentile(np.diff(times), 95) / MS,
        raw_equal=int(np.sum(np.diff(f) == 0)),
        selected_repeat=int(np.sum(np.diff([r["force_sequence"] for r in valid]) == 0)),
        same_tick_levels=any(
            r.get("eligible", {}).get("late", False)
            for r in past
            if r["tick_id"] == next((p["tick_id"] for p in past if p.get("eligible", {}).get("early")), None)
        ),
        recovery_angle=rows[-1]["q_measured_deg"],
        recovery_N=rows[-1]["force_mean_N"],
    )
    decisions = {}
    refs = {k: i for i, k in enumerate(seq)}
    for r in wave:
        k = r["wave_tick"]
        t = r["decision_anchor_ns"]
        if k and (t - t0) / MS >= a["cut_ms"]:
            continue
        i = refs.get(r["force_sequence"])
        if i is None or source[i] > t or arrival[i] > t or not np.isclose(f[i], r["force_mean_N"], atol=1e-9):
            info.update(issue="raw_alignment", cut_ms=min(a["cut_ms"], max((t - t0) / MS, 0)))
            y[:, info["cut_ms"] <= GRID] = np.nan
            break
        if t - source[i] <= 7.5 * MS and r["feedback_received_ns"] <= t and t - t0 <= 600 * MS:
            decisions[k] = np.array(
                [f[i] - f0, sign * (r["q_measured_deg"] - q0), (t - d) / MS, (t - t0) / MS]
            )
    if history_span < 600 or source.max() - t0 < 600 * MS:
        info["coverage_warning"] = True
    if 1 in decisions:
        info.update(mean_delta_k1_N=decisions[1][0], measured_delta_k1_deg=decisions[1][1])
    x = {h: history(rows, raw, zero, h) for h in HS} if history_span >= 600 else {}
    fy_alt[GRID + alt_ms >= info["cut_ms"]] = np.nan
    return info, {
        "y": y,
        "ids": ids,
        "decision": decisions,
        "x": x,
        "meta": info,
        "receipt": (fy_alt - f0, fs_alt),
    }


def batches(paths, simulation):
    for folder in paths:
        b = load(folder / "batch.json")
        if b["backend"] != ("fake" if simulation else "b601"):
            raise ValueError("Real and synthetic data must be separated")
        b["run"] = folder.name
        p = folder / "stream"
        if not (p / "control.jsonl").exists():
            yield b, None, [], [], None
            continue
        ctrl = lines(p / "control.jsonl")
        raw = lines(p / "raw_force.jsonl")
        manifest = load(p / "manifest.json")
        for name, m in manifest.get("files", {}).items():
            with (p / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != m["sha256"]:
                    raise ValueError(f"{folder.name}/{name}: digest mismatch")
        settings = next(
            (r["startup_evidence"]["command_settings"] for r in ctrl if r.get("startup_evidence")), None
        )
        if not simulation and settings:
            enc = settings["encoded"]
            codes = (enc["velocity_wire_code"], enc["drive_wire_code"])
            qbin = math.degrees(2 * settings["device_mapping"][0] / 65535)
            fbin = 9.80665 * 10 ** (-manifest["sensor_provenance"]["device_settings"]["decimal"])
        elif simulation:
            codes = None
            fbin = qbin = 0.001
        else:
            if any("wave_tick" in r for r in ctrl):
                raise ValueError("Missing device mapping for waveform")
            codes = None
            fbin = qbin = np.nan
        b.update(fbin=fbin, qbin=qbin)
        f = np.array(
            [
                (r["values"]["left.normal_force"] + r["values"]["right.normal_force"]) / 2
                if r["is_valid"]
                else np.nan
                for r in raw
            ]
        )
        arr = [
            np.array([r[key] for r in raw]) for key in ("timestamp_ns", "arrival_timestamp_ns", "sequence")
        ] + [f]
        yield b, codes, ctrl, raw, arr


def estimates(blocks, floors):
    """Produce full time and decision tables, plus sensitivity for the physical onset."""
    decisions, curves, summary, pairs = [], [], [], []
    for pair in PAIR:
        use = {b: (g[pair[0]], g[pair[1]]) for b, g in blocks.items() if set(pair) <= g.keys()}
        if not use:
            continue
        for j, signal in enumerate(SIG[:2]):
            ctrls = [g["C"]["y"][j] for g in blocks.values() if "C" in g]
            if not ctrls:
                continue
            delta = np.stack([left["y"][j] - r["y"][j] for left, r in use.values()])
            fresh = np.stack([v["ids"][j] for group in use.values() for v in group])
            fresh[~np.repeat(np.isfinite(delta), 2, axis=0)] = np.nan
            count = np.isfinite(delta).sum(0)
            med = np.full(len(GRID), np.nan)
            med[count > 0] = np.nanmedian(delta[:, count > 0], axis=0)
            spread = np.full((2, len(GRID)), np.nan)
            spread[:, count > 0] = np.nanpercentile(delta[:, count > 0], [25, 75], axis=0)
            base = {"pair": pair, "signal": signal}
            for quantile in (0.75, 0.9, 0.95):
                noise = band(ctrls, floors[j], quantile)
                noise[np.isfinite(ctrls).sum(0) < 2] = np.nan
                first, confirmed = onset(GRID, med, noise, fresh, (7.5, 30)[j])
                valid = np.flatnonzero((GRID >= 0) & np.isfinite(med))
                rec = dict(**base, quantile=quantile, first_ms=first, confirmed_ms=confirmed)
                if first is not None:
                    rec["onset_value"] = med[np.searchsorted(GRID, first)]
                if (
                    j == 0
                    and quantile == 0.9
                    and all("receipt" in v for g in blocks.values() for v in g.values())
                ):
                    blank = [g["C"]["receipt"][0] for g in blocks.values() if "C" in g]
                    alt = np.stack([a["receipt"][0] - b["receipt"][0] for a, b in use.values()])
                    new = np.stack([v["receipt"][1] for group in use.values() for v in group])
                    new[~np.repeat(np.isfinite(alt), 2, axis=0)] = np.nan
                    rec["receipt_first_ms"], rec["receipt_confirmed_ms"] = onset(
                        GRID, np.nanmedian(alt, axis=0), band(blank, floors[0]), new, 7.5
                    )
                if len(valid):
                    magnitudes = np.abs(med[valid])
                    peak = valid[np.flatnonzero(magnitudes >= magnitudes.max() - 1e-12)[0]]
                    final = valid[-1]
                    rec.update(
                        peak=med[peak],
                        peak_ms=GRID[peak],
                        peak_n=count[peak],
                        last_ms=GRID[final],
                        tail=med[final],
                        tail_n=count[final],
                        right_censored=bool(
                            final != len(GRID) - 1
                            or not np.isfinite(noise[final])
                            or abs(med[final]) > noise[final]
                        ),
                    )
                    if first is not None:
                        idx = np.flatnonzero(
                            (first <= GRID)
                            & (GRID[peak] >= GRID)
                            & (np.sign(med[peak]) * med >= 0.8 * abs(med[peak]))
                        )
                        rec["to_80pct_peak_ms"] = GRID[idx[0]] if len(idx) else None
                    if pair == "PC" and first is not None and not rec["right_censored"]:
                        active = np.flatnonzero(
                            (first <= GRID)
                            & ((np.abs(med) > noise) | ~np.isfinite(med) | ~np.isfinite(noise))
                        )
                        if len(active) and GRID[-1] - GRID[active[-1]] >= 52.5:
                            rec["back_in_band_ms"] = GRID[active[-1] + 1]
                summary.append(rec)
                if quantile == 0.9:
                    for i, t in enumerate(GRID):
                        curves.append(
                            dict(
                                **base,
                                ms=t,
                                n=count[i],
                                censored=6 - count[i],
                                median=med[i],
                                p25=spread[0, i],
                                p75=spread[1, i],
                                noise=noise[i],
                            )
                        )
            for k in range(1, 31):
                vals = []
                matched_first = []
                by_block = {}
                for b, (left, r) in use.items():
                    if k not in left["decision"] or k not in r["decision"]:
                        continue
                    a, c = left["decision"][k], r["decision"][k]
                    value = a[j] - c[j]
                    by_block[b] = value
                    if 1 in left["decision"] and 1 in r["decision"]:
                        matched_first.append((value, left["decision"][1][j] - r["decision"][1][j]))
                    pairs.append(
                        dict(
                            **base,
                            block=b,
                            k=k,
                            effect=value,
                            left_ms=a[2],
                            right_ms=c[2],
                            left_write_lag_ms=a[3],
                            right_write_lag_ms=c[3],
                        )
                    )
                    vals.append((value, a[2], c[2]))
                if not vals:
                    continue
                controls = [
                    g["C"]["decision"][k][j] for g in blocks.values() if "C" in g and k in g["C"]["decision"]
                ]
                v = np.asarray(vals)
                tol = band(np.asarray(controls), floors[j]).item() if len(controls) > 1 else np.nan
                loo = []
                for drop in by_block:
                    effects = [v0 for key, v0 in by_block.items() if key != drop]
                    blanks = [
                        group["C"]["decision"][k][j]
                        for key, group in blocks.items()
                        if key != drop and "C" in group and k in group["C"]["decision"]
                    ]
                    if effects and len(blanks) > 1:
                        threshold = band(np.asarray(blanks), floors[j]).item()
                        loo.append(np.sign(np.median(v[:, 0])) * np.median(effects) > threshold)
                reference = np.array(matched_first)
                decisions.append(
                    dict(
                        **base,
                        k=k,
                        common_n=len(reference),
                        loo_above=sum(loo),
                        loo_total=len(loo),
                        added_vs_first=np.median(reference[:, 0] - reference[:, 1])
                        if len(reference)
                        else np.nan,
                        **stats(v[:, 0]),
                        censored=6 - len(vals),
                        noise=tol,
                        decision_ms=np.median(v[:, 1:]),
                        min_ms=np.min(v[:, 1:]),
                        max_ms=np.max(v[:, 1:]),
                        above=int((v[:, 0] > tol).sum()),
                        below=int((v[:, 0] < -tol).sum()),
                    )
                )
    return {"decisions": decisions, "curves": curves, "onset": summary, "pairs": pairs}


def holdout(blocks):
    """Same subjects across histories, paired losses and block variation, without post-treatment inputs."""
    loss = []
    for k in KS:
        full = [
            (b, g)
            for b, g in blocks.items()
            if set(g) == set("CSP")
            and all(
                k in t["decision"] and all(h in t["x"] and np.isfinite(t["x"][h]).all() for h in HS)
                for t in g.values()
            )
        ]
        if len(full) < 2:
            continue
        data = [(b, a, g[a]) for b, g in full for a in "CSP"]
        target = np.array([t["decision"][k][:2] for _, _, t in data])
        folds = np.array([b for b, _, _ in data])
        for h in HS:
            for action in (True, False):
                xx = np.stack([feature(t["x"][h], a, t["meta"]["delta"], k, action) for _, a, t in data])
                pred = ridge(xx, target, folds)
                for b, _ in full:
                    y = target[folds == b]
                    yp = pred[folds == b]
                    for j, signal in enumerate(SIG[:2]):
                        row = {
                            "k": k,
                            "h": h,
                            "action": action,
                            "block": b,
                            "signal": signal,
                            "mae": np.abs(yp[:, j] - y[:, j]).mean(),
                        }
                        for pair in PAIR:
                            left, r = ("CSP".index(a) for a in pair)
                            obs = y[left, j] - y[r, j]
                            est = yp[left, j] - yp[r, j]
                            row[pair + "_mae"] = abs(obs - est)
                            row[pair + "_direction"] = int(np.sign(obs) == np.sign(est))
                        loss.append(row)
    return loss


def compare_history(df):
    """Collapse K within each held-out block before comparing errors and their paired uncertainty."""
    keys = ["object", "stage", "signal"]
    per_block = (
        df[df.k.isin([1, 2, 3, 4, 5, 8, 10])]
        .groupby([*keys, "block", "action", "h"])[["mae", "SC_mae", "PC_mae", "SP_mae", "SC_direction"]]
        .mean()
        .reset_index()
    )
    records = []
    for name, group in per_block.groupby(keys):
        for metric in ("mae", "SC_mae", "PC_mae", "SP_mae", "SC_direction"):
            scored = group[group.action].pivot(index="block", columns="h", values=metric)
            blind = group[~group.action].pivot(index="block", columns="h", values=metric)
            best = scored.mean().idxmax() if metric.endswith("direction") else scored.mean().idxmin()
            for h in HS:
                diff = scored[h] - scored[best]
                records.append(
                    dict(zip(keys, name, strict=True))
                    | {
                        "metric": metric,
                        "h": h,
                        "blocks": len(diff),
                        "estimate": scored[h].mean(),
                        "no_action": blind[h].mean(),
                        "best_h": best,
                        "delta_best": diff.mean(),
                        "paired_se": diff.sem(),
                        "delta_current": (scored[h] - scored[0]).mean(),
                        "vs_current_se": (scored[h] - scored[0]).sem(),
                    }
                )
    return pd.DataFrame(records)


def analyze(paths, out, simulation=False):
    out.mkdir(exist_ok=False, parents=True)
    tables = defaultdict(list)
    grouped = defaultdict(lambda: defaultdict(dict))
    floors = {}
    for b, codes, ctrl, raw, arr in batches(paths, simulation):
        seen = defaultdict(list)
        for row in ctrl:
            if row.get("trial"):
                seen[row["trial"]].append(row)
            if row.get("failure_reason"):
                tables["faults"].append(
                    {"batch": b["run"], "tick": row["tick_id"], "reason": row["failure_reason"]}
                )
        for trial in b["trials"]:
            rows = seen[trial["id"]]
            if not rows:
                continue
            info, detail = extract(trial, rows, arr, b, codes)
            info.update(force_bin=b["fbin"], angle_bin=b["qbin"])
            raw_trial = [
                s
                for s in raw
                if rows[0]["decision_anchor_ns"]
                <= s["arrival_timestamp_ns"]
                <= rows[-1]["decision_anchor_ns"]
                and s["is_valid"]
            ]
            for side in ("left", "right"):
                info[side + "_peak_N"] = max(
                    (s["values"][side + ".normal_force"] for s in raw_trial), default=None
                )
            tables["trials"].append(info)
            if detail is None:
                continue
            origin = detail["meta"]["t0"]
            for before, after in zip(raw_trial, raw_trial[1:], strict=False):
                gap = (after["timestamp_ns"] - before["timestamp_ns"]) / MS
                if gap > 5 or after["sequence"] != before["sequence"] + 1:
                    tables["gaps"].append(
                        {
                            "id": trial["id"],
                            "start_ms": (before["timestamp_ns"] - origin) / MS,
                            "gap_ms": gap,
                            "skipped": after["sequence"] - before["sequence"] - 1,
                        }
                    )
            for i, t in enumerate(GRID):
                tables["individual"].append(
                    dict(id=trial["id"], ms=t, **dict(zip(SIG, detail["y"][:, i], strict=True)))
                )
            if not trial["pilot"] and info["cut_ms"] > 0:
                key = (b["obj"], trial["stage"])
                g = grouped[key][trial["block"]]
                if trial["arm"] in g:
                    raise ValueError("Duplicate matched slot needs documented adjudication")
                g[trial["arm"]] = detail
                floors[key] = (b["fbin"], b["qbin"])
    for (obj, stage), blocks in grouped.items():
        for block, group in blocks.items():
            for pair in PAIR:
                if not set(pair) <= group.keys():
                    continue
                a, b = (group[c] for c in pair)
                keys = ("trigger_N", "slope_N_s", "speed_deg_s", "lead_deg", "trigger_deg", "contact_ms")
                values = {key: a["meta"][key] - b["meta"][key] for key in keys}
                if pair == "SP" and b["meta"]["width_ms"]:
                    pre = (GRID >= 0) & (b["meta"]["width_ms"] > GRID)
                    for j, signal in enumerate(SIG):
                        values["pre_return_" + signal] = np.nanmean((a["y"][j] - b["y"][j])[pre])
                tables["balance"].append(dict(object=obj, stage=stage, block=block, pair=pair, **values))
        results = estimates(blocks, floors[obj, stage])
        results["holdout"] = holdout(blocks)
        for name, values in results.items():
            tables[name].extend(dict(object=obj, stage=stage, **row) for row in values)
    for name, values in tables.items():
        if not values:
            continue
        df = pd.DataFrame(values)
        if name == "holdout":
            compare_history(df).to_csv(out / "history.csv", index=False)
            keys = ["object", "stage", "signal", "k", "h", "action"]
            cols = [k for k in df if k.endswith(("mae", "direction"))]
            summary = df.groupby(keys)[cols].agg(["mean", "sem", "count"])
            summary.columns = ["_".join(c) for c in summary.columns]
            summary.to_csv(out / "hk.csv")
        df.to_csv(out / f"{name}.csv", index=False)
    print("synthetic" if simulation else "physical", {k: len(v) for k, v in tables.items()})
    if tables["trials"]:
        print(
            pd.DataFrame(tables["trials"])
            .reindex(
                columns=[
                    "id",
                    "issue",
                    "unloaded",
                    "trigger_N",
                    "actual_delta",
                    "width_ms",
                    "return_error_deg",
                    "same_tick_levels",
                    "raw_hz",
                    "left_peak_N",
                    "right_peak_N",
                ]
            )
            .to_string(index=False)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batches", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--simulation", action="store_true")
    args = parser.parse_args()
    analyze(args.batches, args.out, args.simulation)
