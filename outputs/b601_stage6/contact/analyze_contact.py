"""Read-only contact-system identification audit using recorded submission, feedback and native force."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from lerobot.datasets.sensor_window import SensorStreamReader

OUT = Path(__file__).resolve().parent
HOME_RUNS = Path.home() / "work/force-vla"
PHASES = (
    "approach",
    "reset",
    "contact_to_air",
    "confirmed_air",
    "air_to_release",
    "release_1s",
    "after_release",
)
BANDS = ("<0.5", "0.5-2", "2-4", "4-6", ">=6")
NATIVE_MAX_AGE = 10_000_000


def write_table(name, rows):
    if not rows:
        return
    opener = gzip.open if name.endswith(".gz") else open
    with opener(OUT / name, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def jsonl(path):
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def num(x):
    return None if x is None or not np.isfinite(x) else float(x)


def med(x):
    return num(np.median(x)) if len(x) else None


def chunks(labels):
    breaks = np.r_[0, np.where(labels[1:] != labels[:-1])[0] + 1, len(labels)]
    return zip(breaks[:-1], breaks[1:], strict=True)


def recent(meas, arr, query, max_age):
    """Latest actually arrived, valid raw sample by each past host-time query."""
    j = np.minimum(np.searchsorted(meas, query, "right"), np.searchsorted(arr, query, "right")) - 1
    good = (j >= 0) & (query - meas[j.clip(0)] <= max_age)
    return j.clip(0), good


def read_record(entry, note, corpus):
    root = corpus / entry["root"]
    manifest = json.loads((root / entry["manifest"]).read_text(encoding="utf-8"))
    paths = {k: root / manifest["files"][k]["path"] for k in ("frames", "control")}
    assert all(sha(paths[k]) == entry[k + "_sha256"] for k in paths)
    frames = jsonl(paths["frames"])
    control = {r["tick_id"]: r for r in jsonl(paths["control"])}
    rows = [control[f["control_tick_id"]] for f in frames]
    assert all(
        f["frame_index"] == i
        and row["run_uid"] == entry["run_uid"]
        and row["decision_anchor_ns"] == f["decision_anchor_ns"]
        for i, (f, row) in enumerate(zip(frames, rows, strict=True))
    )
    assert len(rows) == entry["frames"] and all(r["send_status"] == "submitted" for r in rows)
    fb = [next(j for j in f["joint_feedback"] if j["name"] == "gripper") for f in frames]
    ack = [next(j for j in r["per_joint_results"] if j["name"] == "gripper") for r in rows]
    assert all(j["is_valid"] for j in fb) and all(j["status"] == "success" for j in ack)
    sign = np.array([r["close_sign"] for r in rows])
    assert len(set(sign)) == 1 and abs(sign[0]) == 1
    q = sign * np.array([x["position_deg"] for x in fb])
    u = sign * np.array([x["submitted_deg"] for x in ack])
    main = pq.read_table(next((root / "data").rglob("*.parquet")), columns=["action", "observation.state"])
    np.testing.assert_allclose(np.stack(main["action"].to_pylist())[:, -1], u * sign, rtol=0, atol=3e-5)
    np.testing.assert_allclose(
        np.stack(main["observation.state"].to_pylist())[:, -1], q * sign, rtol=0, atol=3e-5
    )
    t = np.array([x["decision_anchor_ns"] for x in frames], dtype=np.int64)
    tq = np.array([x["receive_timestamp_ns"] for x in fb], dtype=np.int64)
    tu = np.array([x["send_end_ns"] for x in ack], dtype=np.int64)
    assert (
        np.all(tq <= t)
        and np.all(tu >= t)
        and np.all(np.diff(t) > 0)
        and np.all(np.diff(tq) >= 0)
        and np.all(np.diff(tu) > 0)
    )
    assert np.all(tu[:-1] <= t[1:]), "Prior command had not yet been sent at the next decision"
    obj = "plush" if "plush" in entry["object_id"] else "bottle"
    z, a, b, h = [
        int(note[k]) for k in ("teacher_hold_on", "air_start", "air_stop_exclusive", "teacher_effective_open")
    ]
    assert 0 < z < a < b <= h < len(t) and rows[z]["gripper_action_source"] == "transition"
    assert all(r["gripper_action_source"] == "teacher" for r in rows[z + 1 : h])
    phase = np.select(
        [
            np.arange(len(t)) < z,
            np.arange(len(t)) == z,
            np.arange(len(t)) < a,
            np.arange(len(t)) < b,
            np.arange(len(t)) < h,
            t < t[h] + 1_000_000_000,
        ],
        PHASES[:-1],
        default=PHASES[-1],
    )
    reader = SensorStreamReader(root, episode_uid=entry["episode_uid"])
    all_raw = reader.read_raw(instance=manifest["force_instance"])
    valid = [s for s in all_raw if s["is_valid"]]
    tm = np.array([s["timestamp_ns"] for s in valid], dtype=np.int64)
    ta = np.array([s["arrival_timestamp_ns"] for s in valid], dtype=np.int64)
    seq = np.array([s["sequence"] for s in valid])
    force = np.array([[s["values"]["left.normal_force"], s["values"]["right.normal_force"]] for s in valid])
    assert (
        np.all(np.diff(tm) > 0)
        and np.all(np.diff(ta) >= 0)
        and np.all(tm <= ta)
        and np.all(np.diff(seq) > 0)
        and np.isfinite(force).all()
    )
    k = np.searchsorted(seq, [f["force_sequence"] for f in frames])
    assert np.array_equal(seq[k], [f["force_sequence"] for f in frames])
    np.testing.assert_allclose(force[k], np.array([x["tactile_N"] for x in frames]), rtol=0, atol=1e-6)
    assert np.all(ta[k] <= t)
    ix, ok = recent(tm, ta, tq, NATIVE_MAX_AGE)
    f_at_q = force[ix].mean(axis=1)
    f_at_q[~ok] = np.nan
    gains = manifest["provenance"]["run_config"]["teacher"]
    return dict(
        uid=entry["run_uid"],
        run=entry["run_uid"][:8],
        obj=obj,
        target=float(entry["target_N"]),
        z=z,
        a=a,
        b=b,
        h=h,
        t=t,
        tq=tq,
        tu=tu,
        q=q,
        u=u,
        arm=np.array([f["state_deg"][:6] for f in frames]),
        phase=phase,
        tm=tm,
        ta=ta,
        seq=seq,
        force=force,
        force_at_q=f_at_q,
        force_at_decision=force[k],
        force_now_stamp=tm[k],
        n_invalid=len(all_raw) - len(valid),
        n_raw=len(all_raw),
        target_series=np.array([r["force_target_effective_N"] for r in rows], dtype=float),
        sign=int(sign[0]),
        q_fresh=np.r_[True, np.diff(tq) > 0],
        source_epoch=np.array([f["epoch"] for f in frames]),
        hashes={k: entry[k + "_sha256"] for k in paths},
        condition=manifest["config"].get("contact_condition_id"),
        ki=gains["ki_deg_per_N_s"],
        kp=gains["kp_deg_per_N"],
        raw_seq_idx_at_feedback=ix,
        raw_good_at_feedback=ok,
        raw_seq_idx_at_decision=k,
        qseq=np.array([x["receive_sequence"] for x in fb]),
        hardware_stamp_present=sum(s.get("hardware_timestamp_ns") is not None for s in valid),
    )


def fit(q, f):
    centered = q - q.mean()
    slope = float(np.dot(centered, f - f.mean()) / np.dot(centered, centered))
    resid = f - (f.mean() + slope * centered)
    r2 = 1 - np.sum(resid**2) / np.sum((f - f.mean()) ** 2) if np.std(f) > 1e-7 else np.nan
    return slope, num(r2)


def slope_rows(d):
    """Non-overlapping 10-observation bouts inside a single phase, optionally wholly in one force band."""
    q, f, phase = d["q"], d["force_at_q"], d["phase"]
    bands = np.array(BANDS)[np.searchsorted([0.5, 2, 4, 6], np.nan_to_num(f), side="right")]
    output = []
    coverage = []
    for method in ("phase", "phase_band"):
        labels = phase if method == "phase" else np.char.add(np.char.add(phase, ":"), bands)
        counts = defaultdict(Counter)
        for lo, hi in chunks(labels):
            key = (phase[lo], bands[lo] if method == "phase_band" else "all")
            counts[key]["frames"] += hi - lo
            counts[key]["residual_frames"] += (hi - lo) % 10
            for i in range(lo, hi - 9, 10):
                sub = slice(i, i + 10)
                x, y = q[sub], f[sub]
                span = float(np.quantile(x, 0.9) - np.quantile(x, 0.1))
                valid = (
                    d["q_fresh"][sub].all()
                    and np.isfinite(y).all()
                    and np.max(np.diff(d["tq"][sub])) <= 45e6
                    and np.ptp(d["source_epoch"][sub]) == 0
                )
                estimate = valid and span >= 0.25 and np.unique(x).size >= 4
                slope, r2 = fit(x, y) if estimate else (None, None)
                base = estimate and span >= 0.5
                counts[key]["candidates"] += 1
                counts[key]["eligible"] += int(base)
                counts[key]["valid_timing"] += int(valid)
                output.append(
                    dict(
                        run=d["run"],
                        object=d["obj"],
                        target_N=d["target"],
                        scheme=method,
                        phase=key[0],
                        force_band_N=key[1],
                        start=i,
                        stop=i + 10,
                        qspan_p90_p10_deg=span,
                        unique_q=int(np.unique(x).size),
                        valid_timing=int(valid),
                        eligible_primary=int(base),
                        eligible_lenient=int(estimate),
                        eligible_strict=int(estimate and span >= 1.0),
                        slope_N_per_deg=slope,
                        r2=r2,
                        mean_N=num(np.mean(y)),
                        delta_q_deg=x[-1] - x[0],
                        motion_direction="closing"
                        if x[-1] > x[0]
                        else ("opening" if x[-1] < x[0] else "flat"),
                        mean_cmd_minus_q_deg=float(np.mean(d["u"][sub] - x)),
                    )
                )
        for ph in PHASES:
            for band in BANDS if method == "phase_band" else ("all",):
                c = counts[ph, band]
                coverage.append(
                    dict(
                        run=d["run"],
                        object=d["obj"],
                        target_N=d["target"],
                        scheme=method,
                        phase=ph,
                        force_band_N=band,
                        frames=c["frames"],
                        candidate_windows=c["candidates"],
                        valid_timing=c["valid_timing"],
                        eligible_windows=c["eligible"],
                        insufficient_excitation=c["valid_timing"] - c["eligible"],
                        tail_frames_without_full_window=c["residual_frames"],
                    )
                )
    return output, coverage


def relaxation(d):
    """Greedy non-overlapping windows chosen only from position/command/phase/time, never force change."""
    out = []
    for duration in (0.25, 0.5, 1.0):
        for criterion in ("measured", "measured_and_command", "measured_command_arm"):
            for tol in (
                (0.125, 0.25, 0.5) if duration == 0.5 and criterion == "measured_command_arm" else (0.25,)
            ):
                for lo, hi in chunks(d["phase"]):
                    if d["phase"][lo] not in ("contact_to_air", "confirmed_air", "air_to_release"):
                        continue
                    i = lo
                    while i < hi:
                        j = int(np.searchsorted(d["tq"], d["tq"][i] + duration * 1e9, side="left"))
                        if j >= hi:
                            break
                        sub = slice(i, j + 1)
                        qr = np.ptp(d["q"][sub])
                        ur = np.ptp(d["u"][sub])
                        arm = float(np.max(np.ptp(d["arm"][sub], axis=0)))
                        ok = (
                            qr <= tol
                            and (criterion == "measured" or ur <= tol)
                            and (criterion != "measured_command_arm" or arm <= 1.0)
                            and np.max(np.diff(d["tq"][sub])) <= 45e6
                            and (d["q_fresh"][sub]).mean() >= 0.9
                            and np.ptp(d["target_series"][sub]) < 0.05
                            and np.ptp(d["source_epoch"][sub]) == 0
                        )
                        if not ok:
                            i += 1
                            continue
                        t0, t1 = d["tq"][[i, j]]
                        a, b = np.searchsorted(d["tm"], [t0, t1], side="left")
                        if b - a < 2 or np.max(np.diff(d["tm"][a:b])) > 10e6:
                            i += 1
                            continue
                        raw = d["force"][a:b]
                        times = d["tm"][a:b]
                        first = raw[times < t0 + 100e6].mean(axis=1)
                        last = raw[times >= t1 - 100e6].mean(axis=1)
                        if not len(first) or not len(last):
                            i += 1
                            continue
                        delta = float(np.median(last) - np.median(first))
                        out.append(
                            dict(
                                run=d["run"],
                                object=d["obj"],
                                target_N=d["target"],
                                phase=d["phase"][i],
                                criterion=criterion,
                                duration_min_s=duration,
                                tol_deg=tol,
                                start=i,
                                stop=j + 1,
                                duration_s=(t1 - t0) / 1e9,
                                native_pairs=b - a,
                                measured_span_deg=qr,
                                submitted_span_deg=ur,
                                arm_max_span_deg=arm,
                                start_force_N=float(np.median(first)),
                                end_force_N=float(np.median(last)),
                                force_change_N=delta,
                                endpoint_drift_N_per_s=delta / ((t1 - t0) / 1e9),
                                mean_force_std_N=float(raw.mean(axis=1).std()),
                                unchanged_to_log_precision=bool(qr == 0 and ur == 0),
                            )
                        )
                        i = j + 1
    return out


def lags(d):
    """Explore positive and negative lags using actual as-of timestamps on a uniform 20 ms host grid."""
    t = d["t"]
    grid = np.arange(t[d["z"] + 1], t[d["h"]], 20_000_000, dtype=np.int64)
    fi, fg = recent(d["tm"], d["ta"], grid, NATIVE_MAX_AGE)
    qi, qg = recent(d["tq"], d["tq"], grid, 45_000_000)
    ui, ug = recent(d["tu"], d["tu"], grid, 45_000_000)
    signals = {"q": d["q"][qi], "u": d["u"][ui], "f": d["force"][fi].mean(axis=1)}
    valid = fg & qg & ug
    gphase = d["phase"][np.searchsorted(t, grid, "right") - 1]
    out = []
    for k in (1, 3):
        for cause, effect in (("u", "q"), ("q", "f"), ("u", "f")):
            x = signals[cause][k:] - signals[cause][:-k]
            y = signals[effect][k:] - signals[effect][:-k]
            good = valid[k:] & valid[:-k]
            for scope in ("whole_hold", "confirmed_air"):
                mask = (
                    good
                    if scope == "whole_hold"
                    else good & (gphase[k:] == "confirmed_air") & (gphase[:-k] == "confirmed_air")
                )
                support = np.arange(8, len(x) - 8)
                for test in range(-8, 9):
                    support = support[mask[support + test]]
                for lag in range(-8, 9):
                    a = support
                    x1, y1 = x[a], y[a + lag]
                    r = (
                        float(np.corrcoef(x1, y1)[0, 1])
                        if len(a) >= 20 and np.std(x1) > 1e-5 and np.std(y1) > 1e-5
                        else None
                    )
                    out.append(
                        dict(
                            run=d["run"],
                            object=d["obj"],
                            scope=scope,
                            target_N=d["target"],
                            pair=cause + "_to_" + effect,
                            diff_ms=20 * k,
                            lag_ms=lag * 20,
                            n_pairs=len(a),
                            predictor_std=num(np.std(x1)) if len(a) else None,
                            response_std=num(np.std(y1)) if len(a) else None,
                            correlation=r,
                        )
                    )
    return out


def force_landmarks(d):
    """First post-reset 60 ms continuously above a force level during this particular closed-loop grasp."""
    t0 = d["t"][d["z"]]
    t1 = d["t"][d["h"]]
    lo, hi = np.searchsorted(d["tm"], [t0, t1], side="left")
    t = d["tm"][lo:hi]
    y = d["force"][lo:hi].mean(axis=1)
    rows = []
    for force_n in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0):
        out = {
            "run": d["run"],
            "object": d["obj"],
            "target_N": d["target"],
            "kp": d["kp"],
            "ki": d["ki"],
            "threshold_N": force_n,
            "sustained_ms": 60,
            "reached": False,
            "onset_time_ns": None,
            "confirmed_at_ns": None,
            "observed_onset_s": None,
            "observed_force_at_onset_N": None,
            "closure_at_onset_deg": None,
            "feedback_age_at_onset_ms": None,
            "phase": None,
        }
        above = y >= force_n
        for a, b in chunks(above):
            if not above[a] or t[b - 1] - t[a] < 60e6:
                continue
            for start in range(a, b):
                end = int(np.searchsorted(t, t[start] + 60e6, "left"))
                if end >= b:
                    break
                if np.max(np.diff(t[start : end + 1])) > 10e6:
                    continue
                when = t[start]
                j = np.searchsorted(d["tq"], when, "right") - 1
                if j < 0 or when - d["tq"][j] > 45e6:
                    continue
                frame = np.searchsorted(d["t"], when, "right") - 1
                out.update(
                    reached=True,
                    onset_time_ns=int(when),
                    confirmed_at_ns=int(d["ta"][lo + end]),
                    observed_force_at_onset_N=y[start],
                    observed_onset_s=(when - t0) / 1e9,
                    closure_at_onset_deg=d["q"][j] - d["q"][d["z"]],
                    feedback_age_at_onset_ms=(when - d["tq"][j]) / 1e6,
                    phase=d["phase"][frame],
                )
                break
            if out["reached"]:
                break
        rows.append(out)
    return rows


def stability(d):
    times = d["tm"]
    force = d["force"]
    avg = force.mean(axis=1)
    target = d["target"]
    z, a, b, h = d["z"], d["a"], d["b"], d["h"]
    t = d["t"]
    out = {}
    for name, bounds in (("hold", (z + 1, h)), ("air", (a, b))):
        lo, hi = np.searchsorted(times, t[list(bounds)])
        values = avg[lo:hi]
        left, right = force[lo:hi].T
        durations = np.minimum(np.diff(np.r_[times[lo:hi], t[bounds[1]]]), 10e6)
        in_band = np.abs(values - target) <= 0.5
        out.update(
            {
                f"{name}_native_pairs": len(values),
                f"{name}_time_in_band_pct": 100 * float(np.average(in_band, weights=durations)),
                f"{name}_force_mae_N": float(np.average(np.abs(values - target), weights=durations)),
                f"{name}_mean_force_N": np.average(values, weights=durations),
                f"{name}_peak_mean_N": float(max(values)),
                f"{name}_peak_left_N": max(left),
                f"{name}_peak_right_N": max(right),
            }
        )
        if name == "hold":
            for i, j in chunks(in_band):
                if (
                    in_band[i]
                    and times[lo + j - 1] - times[lo + i] >= 200e6
                    and np.max(np.diff(times[lo + i : lo + j])) <= 10e6
                ):
                    out["reset_to_200ms_band_onset_s"] = (times[lo + i] - t[z]) / 1e9
                    break
            else:
                out["reset_to_200ms_band_onset_s"] = None
    return out


def features(d):
    """Causal unlabelled features at Teacher anchors; object/run metadata stay outside feature vector."""
    t, tm, ta, raw = d["t"], d["tm"], d["ta"], d["force"]
    out = []
    for end in range(d["z"], d["h"]):
        now = t[end]
        lo = max(d["z"], int(np.searchsorted(t, now - 250e6, "right")))
        f0, f1 = np.searchsorted(tm, [now - 250e6, now], side="right")
        f1 = min(f1, np.searchsorted(ta, now, "right"))
        f0 = max(f0, int(np.searchsorted(tm, t[d["z"]], "left")))
        x = d["q"][lo : end + 1]
        y = d["force_at_q"][lo : end + 1]
        support = (
            len(x) >= 8
            and np.isfinite(y).all()
            and d["q_fresh"][lo : end + 1].all()
            and np.quantile(x, 0.9) - np.quantile(x, 0.1) >= 0.5
            and np.unique(x).size >= 4
        )
        slope = fit(x, y)[0] if support else None
        f = d["force_at_decision"][end]
        out.append(
            dict(
                run_uid=d["uid"],
                frame=end,
                decision_anchor_ns=now,
                force_mean_N=float(f.mean()),
                force_L_minus_R_N=float(f[0] - f[1]),
                observed_target_N=d["target_series"][end],
                force_error_N=d["target_series"][end] - f.mean(),
                closure_from_contact_deg=d["q"][end] - d["q"][d["z"]],
                prior_command_lead_deg=d["u"][end - 1] - d["q"][end],
                window_delta_angle_deg=x[-1] - x[0],
                window_force_span_N=float(np.ptp(raw[f0:f1].mean(axis=1))) if f1 > f0 else None,
                native_samples=f1 - f0,
                valid_slope=int(support),
                slope_N_per_deg=slope,
                force_age_ms=(now - d["force_now_stamp"][end]) / 1e6,
                position_age_ms=(now - d["tq"][end]) / 1e6,
            )
        )
    return out


def main(args):
    idx = json.loads(args.index.read_text(encoding="utf-8-sig"))["episodes"]
    notes = {r["run_uid"]: r for r in csv.DictReader(args.annotations.open(encoding="utf-8-sig"))}
    tables = defaultdict(list)
    sources = []
    for row in idx:
        d = read_record(row, notes[row["run_uid"]], args.corpus)
        slopes, coverage = slope_rows(d)
        relax = relaxation(d)
        feat = features(d)
        tables["slopes.csv"].extend(slopes)
        tables["slope_coverage.csv"].extend(coverage)
        tables["relaxation.csv"].extend(relax)
        tables["lag_sweep.csv"].extend(lags(d))
        tables["causal_features.csv.gz"].extend(feat)
        tables["force_landmarks.csv"].extend(force_landmarks(d))
        for i in range(len(d["tm"])):
            tables["native_force.csv.gz"].append(
                dict(
                    run=d["run"],
                    sequence=d["seq"][i],
                    measurement_host_ns=d["tm"][i],
                    arrival_host_ns=d["ta"][i],
                    left_N=d["force"][i, 0],
                    right_N=d["force"][i, 1],
                )
            )
        for i in range(len(d["t"])):
            qi = d["raw_seq_idx_at_feedback"][i]
            tables["synchronized_gripper.csv.gz"].append(
                dict(
                    run=d["run"],
                    frame=i,
                    phase=d["phase"][i],
                    decision_anchor_ns=d["t"][i],
                    feedback_receive_ns=d["tq"][i],
                    feedback_sequence=d["qseq"][i],
                    q_measured_deg=d["q"][i] * d["sign"],
                    send_end_ns=d["tu"][i],
                    q_submitted_deg=d["u"][i] * d["sign"],
                    linked_tactile_sequence=d["seq"][d["raw_seq_idx_at_decision"][i]],
                    force_sequence_used_at_feedback=int(d["seq"][qi])
                    if d["raw_good_at_feedback"][i]
                    else None,
                    force_N_at_feedback=num(d["force_at_q"][i]),
                    effective_target_N=num(d["target_series"][i]),
                )
            )
        info = dict(
            run=d["run"],
            run_uid=d["uid"],
            object=d["obj"],
            target_N=d["target"],
            condition=d["condition"],
            kp=d["kp"],
            ki=d["ki"],
            frames=len(d["t"]),
            native_pairs=d["n_raw"],
            invalid_raw=d["n_invalid"],
            native_whole_record_hz=(len(d["tm"]) - 1) * 1e9 / (d["tm"][-1] - d["tm"][0]),
            reciprocal_median_native_interval_hz=1e9 / np.median(np.diff(d["tm"])),
            raw_gap_over_10ms=int(np.sum(np.diff(d["tm"]) > 10e6)),
            q_reused=int(sum(~d["q_fresh"])),
            close_sign=d["sign"],
            force_age_p50_ms=np.median(d["t"] - d["force_now_stamp"]) / 1e6,
            force_age_p95_ms=np.quantile(d["t"] - d["force_now_stamp"], 0.95) / 1e6,
            raw_arrival_delay_p50_ms=np.median(d["ta"] - d["tm"]) / 1e6,
            raw_arrival_delay_p95_ms=np.quantile(d["ta"] - d["tm"], 0.95) / 1e6,
            q_age_p50_ms=np.median(d["t"] - d["tq"]) / 1e6,
            q_age_p95_ms=np.quantile(d["t"] - d["tq"], 0.95) / 1e6,
            force_with_physical_hardware_stamp=d["hardware_stamp_present"],
            slope_feature_valid=sum(f["valid_slope"] for f in feat),
            feature_frames=len(feat),
            **stability(d),
        )
        tables["runs.csv"].append(info)
        for i in range(d["z"], min(len(d["t"]), d["h"] + 50)):
            tables["trajectories.csv"].append(
                dict(
                    run=d["run"],
                    object=d["obj"],
                    target_N=d["target"],
                    phase=d["phase"][i],
                    frame=i,
                    since_reset_s=(d["t"][i] - d["t"][d["z"]]) / 1e9,
                    measured_relative_closure_deg=d["q"][i] - d["q"][d["z"]],
                    submitted_relative_closure_deg=d["u"][i] - d["q"][d["z"]],
                    force_at_joint_receive_N=num(d["force_at_q"][i]),
                    left_N=d["force_at_decision"][i, 0],
                    right_N=d["force_at_decision"][i, 1],
                )
            )
        sources.append(
            dict(run_uid=d["uid"], episode_uid=row["episode_uid"], root=row["root"], **d["hashes"])
        )
    for name, rows in tables.items():
        write_table(name, rows)
    provenance = dict(
        index_sha256=sha(args.index),
        annotations_sha256=sha(args.annotations),
        source_runs=sources,
        n_runs=len(idx),
        source_index=str(args.index),
        annotation_path=str(args.annotations),
        native_reader="SensorStreamReader.read_raw",
    )
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(
        "runs",
        len(tables["runs.csv"]),
        "frames",
        sum(r["frames"] for r in tables["runs.csv"]),
        "raw samples",
        sum(r["native_pairs"] for r in tables["runs.csv"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=HOME_RUNS / "data/b601_demos")
    parser.add_argument(
        "--index",
        type=Path,
        default=Path.home()
        / ".codex/worktrees/force-vla-training-sync/lerobot-force-vla/examples/force_teacher/teacher_pilot_index.json",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=HOME_RUNS / "runs/pi0-b601-history-learning-20261201/annotations.csv",
    )
    main(parser.parse_args())
