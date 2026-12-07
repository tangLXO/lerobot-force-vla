"""Host-time event and plateau analyses. Run after the shared extraction."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import theilslopes


OUT = Path(__file__).resolve().parents[1]
FIG = OUT / "figures"
NS = 1_000_000_000
ARMS = [f"arm_{i}_deg" for i in range(6)]
CHANNELS = ["mean", "left", "right"]
FORCES = [f"force_{key}_N" for key in CHANNELS]

# These protocol constants were chosen before examining the held-out recordings.
SPEC = dict(
    pre_feedback_intervals=3,
    response_search_s=0.200,
    min_hold_s=0.500,
    trend_bins=5,
    max_gap_intervals=2.5,
    stable_position_quanta=2.05,
    movement_quanta=4,
    stable_arm_quanta=3.05,
    force_noise_multiple=4,
    force_persistence_samples=3,
)


def quantization(series):
    delta = np.abs(np.diff(series))
    positive = delta[delta > 1e-6]
    return float(positive.min()) if len(positive) else np.nan


def fit_thresholds(ticks, native):
    rows = ticks[ticks.split == "train"]
    raw_dt, rx_dt, quanta, force_res, force_noise = [], [], [], [], []
    for uid, trial in rows.groupby("run_uid"):
        tr = trial.sort_values("frame_index").drop_duplicates("grip_rx_ns")
        grip_time = tr.grip_rx_ns.to_numpy()
        rx_dt.extend(np.diff(grip_time) / NS)
        quanta.append([quantization(tr[c]) for c in [*ARMS, "q_measured_deg"]])
        raw = native[(native.run_uid == uid) & native.is_valid].sort_values("timestamp_ns")
        raw_dt.extend(np.diff(raw.timestamp_ns) / NS)
        force_res.append([quantization(raw[c]) for c in FORCES])
        # Actual no-contact prefixes: native noise relative to local median in 100 ms blocks.
        prefix_end = min(
            tr.decision_anchor_ns.iloc[0] + int(0.5 * NS), tr.loc[tr.contact, "decision_anchor_ns"].min()
        )
        pre = raw[(raw.timestamp_ns <= prefix_end) & (raw.timestamp_ns >= tr.decision_anchor_ns.iloc[0])]
        for _, block in pre.groupby((pre.timestamp_ns - tr.decision_anchor_ns.iloc[0]) // int(0.1 * NS)):
            v = block[FORCES].to_numpy()
            if len(v) >= 20:
                force_noise.append(np.abs(v - np.median(v, axis=0)))
    q = np.nanmedian(quanta, axis=0)
    resolution = np.nanmedian(force_res, axis=0)
    noise = np.quantile(np.concatenate(force_noise), 0.99, axis=0)
    return {
        **SPEC,
        "fit_run_uids": sorted(rows.run_uid.unique()),
        "rx_dt": float(np.median(rx_dt)),
        "raw_dt": float(np.median(raw_dt)),
        "q_quantum": q[-1],
        "q_quiet": q[-1] * SPEC["stable_position_quanta"],
        "arm_quiet": (q[:6] * SPEC["stable_arm_quanta"]).tolist(),
        "move": q[-1] * SPEC["movement_quanta"] * 0.999,
        "force_resolution_N": resolution.tolist(),
        "force_noise_q99": noise.tolist(),
        "force_move": (SPEC["force_noise_multiple"] * np.maximum(noise, resolution)).tolist(),
    }


def first_cross(mask, n=1):
    if len(mask) < n:
        return None
    hit = np.where(np.convolve(np.asarray(mask, int), np.ones(n, int), "valid") == n)[0]
    return int(hit[0]) if len(hit) else None


def common(tr, i, kind):
    a = tr.iloc[i]
    return dict(
        run_uid=a.run_uid,
        episode_uid=a.episode_uid,
        split=a.split,
        object_id=a.object_id,
        event=kind,
        stage=a.stage,
        start_tick=int(a.tick_id),
        start_frame=int(a.frame_index),
        target_N=a.force_target_effective_N,
    )


def command_response(tr, cfg):
    # Command rows persist even when feedback is reused; feedback is deduplicated separately.
    wr = tr.grip_write_end_ns.to_numpy(dtype=np.int64)
    c = (tr.q_sent_deg * tr.close_sign).to_numpy()
    fresh = tr.drop_duplicates("grip_rx_ns")
    rt = fresh.grip_rx_ns.to_numpy(dtype=np.int64)
    q = (fresh.q_measured_deg * fresh.close_sign).to_numpy()
    gap = cfg["rx_dt"] * cfg["max_gap_intervals"] * NS
    records = []
    for i in range(4, len(tr)):
        prev = c[i - 3 : i]
        change = c[i] - c[i - 1]
        if abs(change) < cfg["move"] or np.ptp(prev) > cfg["q_quiet"]:
            continue
        t0 = wr[i]
        k = np.searchsorted(rt, t0, side="right") - 1
        if k < 2 or t0 - rt[k] > gap or np.max(np.diff(rt[k - 2 : k + 1])) > gap:
            continue
        if np.max(np.diff(wr[i - 3 : i + 1])) > gap or np.ptp(q[k - 2 : k + 1]) > cfg["q_quiet"]:
            continue
        end = t0 + int(cfg["response_search_s"] * NS)
        future = int(np.searchsorted(wr, end, side="right"))
        sign = np.sign(change)
        reversal = first_cross(sign * np.diff(c[i:future]) <= -cfg["move"])
        if reversal is not None:
            end = wr[i + 1 + reversal] - 1
        stop = int(np.searchsorted(rt, end, side="right"))
        status = "opposing_command" if reversal is not None else "no_response_in_window"
        if end > rt[-1]:
            status = "recording_end"
        record = common(tr, i, "command_to_motion")
        record.update(input_time_ns=t0, input_delta=change, channel="gripper", status=status)
        baseline = q[k]
        hit = first_cross(sign * (q[k + 1 : stop] - baseline) >= cfg["move"])
        if hit is not None:
            j = k + 1 + hit
            if np.max(np.diff(rt[k : j + 1])) > gap:
                record["status"] = "feedback_gap"
            else:
                extra = np.abs(np.diff(c[i : np.searchsorted(wr, rt[j], side="right")])) > cfg["q_quiet"]
                record.update(
                    status="matched",
                    response_time_ns=rt[j],
                    latency_lo_ms=(rt[j - 1] - t0) / 1e6,
                    latency_hi_ms=(rt[j] - t0) / 1e6,
                    additional_commands_before_crossing=int(extra.sum()),
                    response_delta=q[j] - baseline,
                )
        records.append(record)
    return records


def motion_response(tr, raw, cfg):
    tr = tr.drop_duplicates("grip_rx_ns").reset_index(drop=True)
    rt = tr.grip_rx_ns.to_numpy(dtype=np.int64)
    q = (tr.q_measured_deg * tr.close_sign).to_numpy()
    arm = tr[ARMS].to_numpy()
    arm_times = tr[[f"arm_{i}_rx_ns" for i in range(6)]].to_numpy(dtype=np.int64)
    ft = raw.timestamp_ns.to_numpy(dtype=np.int64)
    vals = raw[FORCES].to_numpy()
    gap = cfg["rx_dt"] * cfg["max_gap_intervals"] * NS
    dt = int(cfg["rx_dt"] * NS)
    records = []
    for i in range(4, len(tr)):
        change = q[i] - q[i - 1]
        # Pre-existing contact ensures that travelling through free space is excluded.
        if not tr.contact.iloc[i - 1] or abs(change) < cfg["move"]:
            continue
        if np.ptp(q[i - 3 : i]) > cfg["q_quiet"] or np.max(np.diff(rt[i - 3 : i + 1])) > gap:
            continue
        sign = np.sign(change)
        lo, hi = rt[i - 1], rt[i]
        finish = hi + int(cfg["response_search_s"] * NS)
        stop = np.searchsorted(rt, finish, side="right")
        reversal = first_cross(sign * np.diff(q[i:stop]) <= -cfg["move"])
        if reversal is not None:
            finish = rt[i + reversal]  # Last sample before competing opposite motion.
        b0, b1, w0, w1 = np.searchsorted(ft, [lo - 4 * dt, lo - 2 * dt, lo - 2 * dt, finish])
        if b1 - b0 < 4 or w1 - w0 < cfg["force_persistence_samples"]:
            continue
        base = np.median(vals[b0:b1], axis=0)
        for ch, name in enumerate(CHANNELS):
            pulse = sign * (vals[w0:w1, ch] - base[ch]) >= cfg["force_move"][ch]
            hit = first_cross(pulse, cfg["force_persistence_samples"])
            record = common(tr, i, "motion_to_force")
            record.update(
                input_time_ns=hi,
                input_lo_ns=lo,
                input_delta=change,
                channel=name,
                status="opposing_motion" if reversal is not None else "no_response_in_window",
            )
            if hit is not None:
                j = w0 + hit
                confirm = j + cfg["force_persistence_samples"] - 1
                # Include both the motion and force threshold crossing brackets.
                record.update(
                    response_time_ns=ft[j],
                    response_delta=vals[j, ch] - base[ch],
                    latency_lo_ms=(ft[j - 1] - hi) / 1e6,
                    latency_hi_ms=(ft[j] - lo) / 1e6,
                )
                arm_change = np.empty(6)
                for axis in range(6):
                    a0 = max(0, np.searchsorted(arm_times[:, axis], lo - 2 * dt, side="right") - 1)
                    a1 = max(a0 + 1, np.searchsorted(arm_times[:, axis], max(hi, ft[confirm]), side="right"))
                    arm_change[axis] = np.ptp(arm[a0:a1, axis])
                record["arm_max_span_deg"] = np.max(arm_change)
                if np.any(np.diff(ft[b0 : confirm + 1]) > cfg["raw_dt"] * cfg["max_gap_intervals"] * NS):
                    record["status"] = "native_force_gap"
                elif ft[j] < lo:
                    record["status"] = "force_already_changing"
                elif np.any(arm_change > cfg["arm_quiet"]):
                    record["status"] = "concurrent_arm_motion"
                elif np.ptp(vals[b0:b1, ch]) > 2 * cfg["force_move"][ch]:
                    record["status"] = "unstable_force_baseline"
                else:
                    record["status"] = "matched"
            records.append(record)
    return records


def holds(tr, raw, cfg):
    # Search every possible start. After an accepted strict hold skip its overlapping windows.
    # Position-only candidates are kept separately, including intervals with active I/P correction.
    ct = tr.grip_write_end_ns.to_numpy(dtype=np.int64)
    c = (tr.q_sent_deg * tr.close_sign).to_numpy()
    tr = tr.drop_duplicates("grip_rx_ns").reset_index(drop=True)
    rt = tr.grip_rx_ns.to_numpy(dtype=np.int64)
    ft = raw.timestamp_ns.to_numpy(dtype=np.int64)
    vals = raw[FORCES].to_numpy()
    q = (tr.q_measured_deg * tr.close_sign).to_numpy()
    arms = tr[ARMS].to_numpy()
    arm_times = tr[[f"arm_{i}_rx_ns" for i in range(6)]].to_numpy(dtype=np.int64)
    contiguous = tr.contact.to_numpy()
    gap = cfg["rx_dt"] * cfg["max_gap_intervals"] * NS
    rows = []
    # Sliding starts give coverage and attrition, not independent experiments.
    counts = dict(
        contact=0,
        measured_still=0,
        measured_arm_still=0,
        measured_arm_command_still=0,
        min_arm_span_measured_quiet_deg=np.inf,
        min_arm_span_measured_cmd_quiet_deg=np.inf,
    )
    for purpose in ("coverage", "strict", "measured_only"):
        strict = purpose == "strict"
        i = 1
        while i < len(q):
            if not contiguous[i]:
                i += 1
                continue
            j = int(np.searchsorted(rt, rt[i] + cfg["min_hold_s"] * NS))

            def spans(last):
                c0 = np.searchsorted(ct, rt[i], side="right") - 1
                c1 = np.searchsorted(ct, rt[last], side="right")
                if c0 < 0 or c1 <= c0:
                    return np.inf, np.full(6, np.inf)
                ranges = []
                for axis in range(6):
                    a0 = np.searchsorted(arm_times[:, axis], rt[i], side="right") - 1
                    a1 = np.searchsorted(arm_times[:, axis], rt[last], side="left") + 1
                    if a0 < 0 or a1 > len(tr) or np.max(np.diff(arm_times[a0:a1, axis]), initial=0) > gap:
                        return np.inf, np.full(6, np.inf)
                    ranges.append(np.ptp(arms[a0:a1, axis]))
                return np.ptp(c[c0:c1]), np.array(ranges)

            def passes(last):
                if last >= len(q):
                    return False
                sl = slice(i, last + 1)
                if not (
                    contiguous[sl].all()
                    and np.max(np.diff(rt[sl])) <= gap
                    and np.ptp(q[sl]) <= cfg["q_quiet"]
                ):
                    return False
                command_span, arm_spans = spans(last)
                return np.all(arm_spans <= cfg["arm_quiet"]) and (
                    not strict or command_span <= cfg["q_quiet"]
                )

            if purpose == "coverage" and j < len(q):
                sl = slice(i, j + 1)
                if contiguous[sl].all() and np.max(np.diff(rt[sl])) <= gap:
                    counts["contact"] += 1
                    if np.ptp(q[sl]) <= cfg["q_quiet"]:
                        counts["measured_still"] += 1
                        command_span, arm_spans = spans(j)
                        counts["min_arm_span_measured_quiet_deg"] = min(
                            counts["min_arm_span_measured_quiet_deg"], arm_spans.max()
                        )
                        if command_span <= cfg["q_quiet"]:
                            counts["min_arm_span_measured_cmd_quiet_deg"] = min(
                                counts["min_arm_span_measured_cmd_quiet_deg"], arm_spans.max()
                            )
                        if np.all(arm_spans <= cfg["arm_quiet"]):
                            counts["measured_arm_still"] += 1
                            if command_span <= cfg["q_quiet"]:
                                counts["measured_arm_command_still"] += 1
            if purpose == "coverage":
                i += 1
                continue
            if not passes(j):
                i += 1
                continue
            while passes(j + 1):
                j += 1
            command_span, arm_spans = spans(j)
            if not strict and command_span <= cfg["q_quiet"]:
                i = j + 1
                continue
            sl = slice(np.searchsorted(ft, rt[i]), np.searchsorted(ft, rt[j], side="right"))
            times, v = ft[sl], vals[sl]
            if len(v) < 20:
                i = j + 1
                continue
            # Robust trend over equal-duration bins. End-to-end rate uses bin-centre separation.
            starts = np.searchsorted(times, np.linspace(rt[i], rt[j], cfg["trend_bins"] + 1))
            binned = [slice(a, b) for a, b in zip(starts[:-1], starts[1:])]
            if min(s.stop - s.start for s in binned) == 0:
                i = j + 1
                continue
            med = np.array([np.median(v[s], axis=0) for s in binned])
            t = np.array([np.median((times[s] - rt[i]) / NS) for s in binned])
            for ch, name in enumerate(CHANNELS):
                rate = theilslopes(med[:, ch], t).slope
                delta = med[-1, ch] - med[0, ch]
                thr = cfg["force_move"][ch]
                # A net drop plus a sustained downward trajectory across the hold.
                drop = (
                    delta < -2 * thr
                    and (np.diff(med[:, ch]) < 0).sum() >= 3
                    and np.max(np.diff(med[:, ch])) <= thr
                )
                if np.max(np.diff(times)) > 2 * cfg["rx_dt"] * NS:
                    status = "native_force_gap"
                elif not strict:
                    status = "command_varied"
                else:
                    status = "sustained_drop" if drop else "no_sustained_drop"
                item = common(tr, i, "position_hold" if strict else "measured_hold_only")
                item.update(
                    channel=name,
                    status=status,
                    input_time_ns=rt[i],
                    response_time_ns=rt[j],
                    end_tick=tr.tick_id.iloc[j],
                    duration_s=(rt[j] - rt[i]) / NS,
                    q_span_deg=np.ptp(q[i : j + 1]),
                    command_span_deg=command_span,
                    arm_max_span_deg=arm_spans.max(),
                    n_feedback=j - i + 1,
                    n_force=len(v),
                    force_change_N=delta,
                    theil_rate_N_s=rate,
                    ip_max_abs_deg=np.max(
                        np.abs(tr.delta_i_deg.iloc[i : j + 1]) + np.abs(tr.delta_p_deg.iloc[i : j + 1])
                    ),
                    tau_s=np.nan,
                )
                rows.append(item)
            i = j + 1
    return rows, {k: (np.nan if np.isinf(v) else v) for k, v in counts.items()}


def make_plots(ticks, native, events, coverage):
    FIG.mkdir(exist_ok=True)
    figopt = dict(figsize=(9.4, 6.2), sharex=True, layout="constrained")
    # First training reset in frame order marks actual contact handover.
    trial = next(iter(ticks[ticks.split == "train"].groupby("run_uid")))[1]
    raw = native[(native.run_uid == trial.run_uid.iloc[0]) & native.is_valid]
    t0 = trial.loc[trial.feedback_stage == "reset", "decision_anchor_ns"].iloc[0]
    fig, (ax, bx) = plt.subplots(2, 1, **figopt)
    lim = (-0.5, 1.5)
    ax.step(
        (trial.grip_write_end_ns - t0) / NS,
        trial.q_sent_deg,
        where="post",
        label="Submitted target (write completion)",
        c="#ce642f",
        lw=1.2,
    )
    ax.plot(
        (trial.grip_rx_ns - t0) / NS,
        trial.q_measured_deg,
        "o-",
        ms=2.3,
        lw=1,
        c="#235a8a",
        label="Measured angle (feedback receipt)",
    )
    ax.legend(frameon=False, loc="best")
    ax.set_ylabel("Gripper angle (deg)")
    for c, color in zip(CHANNELS, ["#263843", "#328b79", "#ab4772"]):
        bx.plot((raw.timestamp_ns - t0) / NS, raw[f"force_{c}_N"], c=color, lw=1.1, label=c)
    bx.set_ylabel("Normal force (N)")
    bx.set_xlabel("Time from recorded contact reset (s)")
    bx.legend(frameon=False, ncol=3)
    for a in (ax, bx):
        a.axvline(0, c="#777777", ls=":", lw=1)
        a.set_xlim(lim)
        a.grid(axis="y", alpha=0.2)
    local = trial[trial.grip_rx_ns.between(t0 + lim[0] * NS, t0 + lim[1] * NS)]
    values = local[["q_sent_deg", "q_measured_deg"]].to_numpy()
    ax.set_ylim(values.min() - 2, values.max() + 2)
    fig.suptitle(
        f"Command, feedback and native force   |   {trial.run_uid.iloc[0][:8]}   {trial.object_id.iloc[0]}"
    )
    fig.savefig(FIG / "dynamic_alignment.png", dpi=170)
    plt.close(fig)
    # Display observed holds or show attrition explicitly if no strict drop passes.
    holds_ = events[
        (events.event == "position_hold")
        & (events.channel == "mean")
        & (events.status != "no_qualifying_interval")
    ]
    valid = holds_[holds_.status == "sustained_drop"]
    fig, (ax, bx) = plt.subplots(2, 1, **figopt)
    if len(valid):
        row = valid.sort_values(["split", "run_uid", "start_frame"], ascending=[False, True, True]).iloc[0]
        tr = ticks[ticks.run_uid == row.run_uid]
        rr = native[(native.run_uid == row.run_uid) & native.is_valid]
        t0, t1 = int(row.input_time_ns), int(row.response_time_ns)
        sub = rr[rr.timestamp_ns.between(t0, t1)]
        for c, color in zip(CHANNELS, ["#263843", "#328b79", "#ab4772"]):
            ax.plot((sub.timestamp_ns - t0) / NS, sub[f"force_{c}_N"], lw=1, c=color, label=c)
        ax.set_ylabel("Normal force (N)")
        tr = tr[tr.grip_rx_ns.between(t0, t1)]
        bx.plot(
            (tr.grip_rx_ns - t0) / NS,
            tr.q_measured_deg - tr.q_measured_deg.iloc[0],
            "o-",
            ms=2,
            label="Actual relative angle",
        )
        bx.step(
            (tr.grip_write_end_ns - t0) / NS,
            tr.q_sent_deg - tr.q_sent_deg.iloc[0],
            where="post",
            label="Relative command",
        )
        bx.set_ylabel("Change (deg)")
        bx.set_xlabel("Time from start of hold (s)")
        fig.suptitle(
            f"Observed force decrease at near-constant position   |   {row.run_uid[:8]}   {row.object_id}"
        )
        bx.legend(frameon=False)
        ax.legend(frameon=False, ncol=3)
    else:
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
        labels = [
            "Continuous contact",
            "Measured gripper still",
            "+ Six arm axes still",
            "+ Submitted command still",
        ]
        cols = ["contact", "measured_still", "measured_arm_still", "measured_arm_command_still"]
        counts = coverage[cols].sum().to_list()
        ax.barh(labels, counts, color=["#8397a0", "#356881", "#346a59", "#be733f"])
        for i, n in enumerate(counts):
            ax.text(n + max(1, max(counts)) * 0.015, i, str(n), va="center")
        ax.invert_yaxis()
        ax.set_xlabel("Candidate starts spanning at least 0.5 s (overlap allowed)")
        ax.set_title("Why the recordings cannot isolate relaxation")
        ax.set_xlim(0, max(1, max(counts)) * 1.15)
    fig.savefig(FIG / "relaxation_evidence.png", dpi=170)
    plt.close(fig)


def main():
    cols = [
        "run_uid",
        "episode_uid",
        "split",
        "frame_index",
        "tick_id",
        "decision_anchor_ns",
        "grip_rx_ns",
        "q_measured_deg",
        "q_sent_deg",
        "grip_write_end_ns",
        "close_sign",
        "object_id",
        "stage",
        "contact",
        "feedback_stage",
        "force_target_effective_N",
        "delta_i_deg",
        "delta_p_deg",
        *ARMS,
        *[f"arm_{i}_rx_ns" for i in range(6)],
    ]
    ticks = (
        pl.read_parquet(OUT / "aligned_ticks.parquet", columns=cols)
        .to_pandas()
        .sort_values(["run_uid", "frame_index"])
    )
    native = (
        pl.read_parquet(
            OUT / "native_force.parquet", columns=["run_uid", "timestamp_ns", "is_valid", *FORCES]
        )
        .to_pandas()
        .sort_values(["run_uid", "timestamp_ns"])
    )
    cfg = fit_thresholds(ticks, native)
    (OUT / "dynamic_thresholds.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    result = []
    coverage = []
    sensitivity = []
    sensitivity_events = []
    for uid, tr in ticks.groupby("run_uid"):
        tr = tr.reset_index(drop=True)
        assert np.all(tr.grip_write_end_ns.notna()) and tr.grip_write_end_ns.is_monotonic_increasing
        raw = native[(native.run_uid == uid) & native.is_valid]
        assert np.all(np.diff(raw.timestamp_ns) > 0)
        result.extend(command_response(tr, cfg))
        result.extend(motion_response(tr, raw, cfg))
        hold_rows, counts = holds(tr, raw, cfg)
        result.extend(hold_rows)
        if not any(row["event"] == "position_hold" for row in hold_rows):
            result.append(
                dict(
                    run_uid=uid,
                    episode_uid=tr.episode_uid.iloc[0],
                    object_id=tr.object_id.iloc[0],
                    split=tr.split.iloc[0],
                    event="position_hold",
                    stage="all_contact",
                    channel="mean",
                    target_N=tr.force_target_effective_N.iloc[0],
                    status="no_qualifying_interval",
                    force_change_N=np.nan,
                    theil_rate_N_s=np.nan,
                    tau_s=np.nan,
                )
            )
        coverage.append(dict(run_uid=uid, object_id=tr.object_id.iloc[0], split=tr.split.iloc[0], **counts))
        if tr.split.iloc[0] == "train":
            # Deliberately relax both encoder-based tolerances to challenge the null result.
            for factor, arm_quanta in ((2, 24), (5, 48)):
                alt = dict(
                    cfg,
                    q_quiet=cfg["q_quiet"] * factor,
                    arm_quiet=(np.asarray(cfg["arm_quiet"]) * arm_quanta / cfg["stable_arm_quanta"]).tolist(),
                )
                candidates, attrition = holds(tr, raw, alt)
                identity = dict(
                    run_uid=uid,
                    object_id=tr.object_id.iloc[0],
                    split="train",
                    q_cmd_tolerance_deg=alt["q_quiet"],
                    max_arm_tolerance_deg=max(alt["arm_quiet"]),
                )
                sensitivity.append(
                    dict(
                        **identity,
                        **attrition,
                        strict_intervals=sum(
                            r["event"] == "position_hold" and r["channel"] == "mean" for r in candidates
                        ),
                        measured_only_intervals=sum(
                            r["event"] == "measured_hold_only" and r["channel"] == "mean" for r in candidates
                        ),
                    )
                )
                sensitivity_events.extend(
                    dict(**r, q_cmd_tolerance_deg=alt["q_quiet"], max_arm_tolerance_deg=max(alt["arm_quiet"]))
                    for r in candidates
                )
    events = pd.DataFrame(result)
    for col in ("input_time_ns", "input_lo_ns", "response_time_ns", "start_tick", "start_frame"):
        events[col] = events[col].astype("Int64")
    events.to_csv(OUT / "dynamic_response.csv", index=False)
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(OUT / "relaxation_coverage.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(OUT / "relaxation_train_sensitivity.csv", index=False)
    if sensitivity_events:
        pd.DataFrame(sensitivity_events).to_csv(OUT / "relaxation_train_near_holds.csv", index=False)
    make_plots(ticks, native, events, coverage)
    # Include absent stage/event combinations for each recording.
    summary = []
    for uid, tr in ticks.groupby("run_uid"):
        for phase in tr.stage.unique():
            for kind, channel in (
                ("command_to_motion", "gripper"),
                ("motion_to_force", "mean"),
                ("position_hold", "mean"),
            ):
                sample = events[
                    (events.run_uid == uid)
                    & (events.stage == phase)
                    & (events.event == kind)
                    & (events.channel == channel)
                ]
                matched = sample[sample.status == "matched"]
                summary.append(
                    dict(
                        run_uid=uid,
                        split=tr.split.iloc[0],
                        object_id=tr.object_id.iloc[0],
                        stage=phase,
                        event=kind,
                        n_candidates=len(sample),
                        n_matched=len(matched),
                        n_leading=int((sample.status == "force_already_changing").sum()),
                        n_confounded_arm=int((sample.status == "concurrent_arm_motion").sum()),
                        n_competing_action=int(
                            sample.status.isin(["opposing_motion", "opposing_command"]).sum()
                        ),
                        n_no_response=int((sample.status == "no_response_in_window").sum()),
                        n_unstable_baseline=int((sample.status == "unstable_force_baseline").sum()),
                        n_matched_without_followup_command=int(
                            (matched.additional_commands_before_crossing == 0).sum()
                        ),
                        n_brackets_containing_zero=int(
                            ((matched.latency_lo_ms <= 0) & (matched.latency_hi_ms >= 0)).sum()
                        ),
                        n_sustained_drop=int((sample.status == "sustained_drop").sum()),
                        median_apparent_lo_ms=matched.latency_lo_ms.median(),
                        median_apparent_hi_ms=matched.latency_hi_ms.median(),
                    )
                )
    pd.DataFrame(summary).to_csv(OUT / "dynamic_response_by_stage.csv", index=False)
    print(events.groupby(["event", "channel", "status"]).size().to_string())


if __name__ == "__main__":
    main()
