"""Offline, feedback-clock local force/position slopes. Run after shared extraction."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl


OUT = Path(__file__).resolve().parents[1]
ARMS = [f"arm_{i}_deg" for i in range(6)]
SIDES = ["left", "right", "mean"]
FORCES = [f"force_{side}_N" for side in SIDES]
WINDOW = 8
STRIDE = 4
ARM_LIMIT = 1.0
BINS = [-np.inf, 1, 2, 3, 4, np.inf]
LABELS = ["<1", "1–2", "2–3", "3–4", "≥4"]
SEED = 602


def align(ticks, raw):
    """Causal as-of raw row at the host gripper feedback receive time."""
    ticks = ticks.sort_values("tick_id").drop_duplicates("grip_rx_ns").copy()
    raw = raw.sort_values("timestamp_ns")
    ts = raw.timestamp_ns.to_numpy()
    rx = ticks.grip_rx_ns.to_numpy(np.int64)
    arrival = raw.arrival_timestamp_ns.to_numpy()
    ix = np.searchsorted(ts, rx, side="right") - 1
    while np.any((ix >= 0) & (arrival[np.maximum(ix, 0)] > rx)):
        ix[(ix >= 0) & (arrival[np.maximum(ix, 0)] > rx)] -= 1
    r = raw.iloc[np.maximum(ix, 0)]
    ticks["force_age_ms_at_rx"] = (rx - ts[np.maximum(ix, 0)]) / 1e6
    regs = r[["reg_1", "reg_2"]].to_numpy(dtype=float)
    ticks["rail"] = ((regs == -(2**31)) | (regs == 2**31 - 1)).any(axis=1)
    ticks["raw_ok"] = (ix >= 0) & r.is_valid.to_numpy() & r.status.eq("ok").to_numpy()
    ticks[FORCES] = r[FORCES].to_numpy()
    ticks["s"] = ticks.q_measured_deg * ticks.close_sign
    return ticks.reset_index(drop=True)


def calibrate(runs, raw):
    training = [g for g in runs if g.split.iat[0] == "train"]
    steps, stationary, settled, force_motion_noise, periods = [], [], [], [], []
    for g in training:
        distinct = np.diff(np.sort(np.unique(g.s.to_numpy())))
        steps.append(np.min(distinct[distinct > 1e-5]))
        periods.extend(np.diff(g.grip_rx_ns) / 1e6)
        pre = g.feedback_stage.eq("pre_contact") & ~g.contact & g.raw_ok
        for i in range(0, len(g) - WINDOW + 1, WINDOW):
            w = g.iloc[i:i + WINDOW]
            if pre.iloc[i:i + WINDOW].all() and np.ptp(w.q_sent_deg) < 1e-5:
                stationary.append(np.ptp(w.s))
                force_motion_noise.append(np.ptp(w[FORCES].to_numpy(), axis=0))
                k = np.searchsorted(g.grip_rx_ns, w.grip_rx_ns.iat[0]-500_000_000)
                history = g.iloc[k:i+WINDOW]
                if (w.grip_rx_ns.iat[0]-g.grip_rx_ns.iat[0]>=500_000_000 and
                    pre.iloc[k:i+WINDOW].all() and np.ptp(history.q_sent_deg)<1e-5):
                    settled.append(np.ptp(w.s))
    period = float(np.median(periods))
    step = float(np.median(steps))
    floor = float(np.quantile(stationary, .95))
    noise = np.quantile(force_motion_noise, .95, axis=0)
    native_intervals = np.concatenate([
        np.diff(raw.loc[raw.run_uid.eq(g.run_uid.iat[0]), "timestamp_ns"].sort_values()) / 1e6
        for g in training
    ])
    return {
        "feedback_period_ms": period, "native_period_ms": float(np.median(native_intervals)),
        "encoder_step_deg": step, "quiet_window_n": len(stationary),
        "settled_window_n":len(settled), "settled_position_span_p95_deg":float(np.quantile(settled,.95)),
        "quiet_position_span_p95_deg": floor, "min_position_span_deg": max(6*step, 2*floor),
        "quiet_force_span_p95_N": dict(zip(SIDES, noise.tolist())),
        "feedback_gap_limit_ms": 2*period, "force_age_limit_ms": 3*float(np.median(native_intervals)),
        "contact_threshold_N": .1, "arm_limit_deg": ARM_LIMIT, "window_feedbacks": WINDOW,
        "stride_feedbacks": STRIDE, "direction_efficiency_min": .7, "seed": SEED,
        "block_length": 3, "bootstrap_draws": 400, "force_bin_lower_bounds_N": [0, 1, 2, 3, 4],
    }


def robust(x, y, step, bootstrap_indices):
    """Median pair slope with separated positions, moving-block pairs bootstrap."""
    a, b = np.triu_indices(len(x), 1)
    dx = x[b] - x[a]
    p = np.abs(dx) > 1.9*step
    slope = np.median((y[b[p]] - y[a[p]]) / dx[p])
    intercept = np.median(y - slope*x)
    residual = y - (intercept + slope*x)
    u, v = bootstrap_indices[:, a], bootstrap_indices[:, b]
    dx = x[v]-x[u]
    ratios = np.divide(y[v]-y[u], dx, out=np.full(dx.shape, np.nan), where=np.abs(dx) > 1.9*step)
    good = np.isfinite(ratios).any(axis=1)
    slopes = np.nanmedian(ratios[good], axis=1)
    lo, hi = np.quantile(slopes, [.025, .975]) if len(slopes) else [np.nan]*2
    return dict(K_N_per_deg=slope, intercept_N=intercept, K_low=lo, K_high=hi,
                residual_rmse_N=np.sqrt(np.mean(residual**2)), residual_mad_N=np.median(np.abs(residual)),
                n_separated_pairs=int(p.sum()), n_boot=int(good.sum()))


def analyze_run(g, cfg, rng):
    rows = []
    F = g.force_mean_N.to_numpy()
    # Reset windows at actual contact boundaries to keep brief initial/release samples.
    states = (F >= cfg["contact_threshold_N"]) & g.contact.to_numpy(dtype=bool)
    breaks = np.flatnonzero(np.r_[True, states[1:] != states[:-1], True])
    for a, b in zip(breaks[:-1], breaks[1:]):
        starts = list(range(a, max(a+1, b-WINDOW+1), STRIDE))
        for i in starts:
            w = g.iloc[i:min(i + WINDOW, b)]
            x = w.s.to_numpy()
            arm = w[ARMS].to_numpy()
            arm_span = np.ptp(arm, axis=0).max()
            net = x[-1]-x[0]
            path = np.abs(np.diff(x)).sum()
            efficiency = abs(net)/path if path > 1e-8 else 0.
            median_force = w.force_mean_N.median()
            mid = w.iloc[len(w)//2]
            row = dict(run_uid=mid.run_uid, episode_uid=mid.episode_uid, split=mid.split,
                       object_id=mid.object_id, start_tick=int(w.tick_id.iat[0]), end_tick=int(w.tick_id.iat[-1]),
                       start_rx_ns=int(w.grip_rx_ns.iat[0]), end_rx_ns=int(w.grip_rx_ns.iat[-1]),
                       n_feedback=len(w), n_positions=w.s.round(5).nunique(), s_span_deg=float(np.ptp(x)),
                       s_min_deg=x.min(), s_max_deg=x.max(), s_net_deg=net, direction_efficiency=efficiency,
                       direction="loading" if net>0 else "unloading" if net<0 else "stationary",
                       stage=mid.stage, feedback_stage=mid.feedback_stage, force_median_N=median_force,
                       force_min_N=w.force_mean_N.min(), force_max_N=w.force_mean_N.max(),
                       median_left_minus_right_N=(w.force_left_N-w.force_right_N).median(),
                       force_bin=LABELS[np.digitize(median_force, BINS[1:-1])],
                       max_arm_span_deg=arm_span, max_force_age_ms=w.force_age_ms_at_rx.max(),
                       bilateral_above_noise=bool((w[FORCES[:2]].min().to_numpy() >
                           [cfg["quiet_force_span_p95_N"][k] for k in SIDES[:2]]).all()),
                       target_N=mid.force_target_effective_N)
            force = w.force_mean_N.to_numpy()
            ordered_force = force if net >= 0 else -force
            reversal = np.max(np.maximum.accumulate(ordered_force)-ordered_force)
            row["force_reverse_excursion_N"] = reversal
            row["force_reverses_during_motion"] = bool(reversal > max(
                6*cfg["quiet_force_span_p95_N"]["mean"], .35*np.ptp(force)))
            imbalance_span = np.ptp(w.force_left_N-w.force_right_N)
            row["finger_imbalance_span_N"] = imbalance_span
            row["possible_load_redistribution"] = bool(imbalance_span > max(
                6*sum(cfg["quiet_force_span_p95_N"][k] for k in SIDES[:2]), .5*np.ptp(force)))
            for k, v in enumerate(np.median(arm, axis=0)):
                row[f"arm_{k}_median_deg"] = v
            reasons = []
            if not states[a]: reasons.append("no_verified_contact")
            if len(w)<WINDOW: reasons.append("short_run")
            if not w.raw_ok.all() or w[FORCES + ["s"] + ARMS].isna().any().any(): reasons.append("invalid")
            if w.rail.any(): reasons.append("register_rail")
            if w.force_age_ms_at_rx.max()>cfg["force_age_limit_ms"]: reasons.append("stale_force")
            if len(w)>1 and np.diff(w.grip_rx_ns).max()/1e6 > cfg["feedback_gap_limit_ms"]: reasons.append("feedback_gap")
            if np.ptp(x)<cfg["min_position_span_deg"] or row["n_positions"]<4: reasons.append("weak_motion")
            if efficiency<cfg["direction_efficiency_min"]: reasons.append("direction_unclear")
            if arm_span>ARM_LIMIT: reasons.append("arm_moved")
            row["flags"] = "|".join(reasons) if reasons else "ok"
            row["valid"] = not reasons
            # Keep arm-confounded fits visible for sensitivity at alternate arm thresholds.
            fit = not (set(reasons)-{"arm_moved"})
            if fit:
                starts_b = rng.integers(0, WINDOW-3+1, (400, 3))
                boot = (starts_b[:, :, None] + np.arange(3)).reshape(400,-1)[:, :WINDOW]
            for side, col in zip(SIDES, FORCES):
                y = w[col].to_numpy()
                result = {**row, "channel": side,
                          "force_excursion_exceeds_noise": bool(np.ptp(y)>cfg["quiet_force_span_p95_N"][side])}
                if fit: result.update(robust(x, y, cfg["encoder_step_deg"], boot))
                rows.append(result)
    return rows


def matched_branches(df, cfg):
    """Find observed, temporally disjoint opposite-branch support; retain failures."""
    rows = []
    for uid, g in df.query("valid and channel == 'mean' and bilateral_above_noise").groupby("run_uid"):
        load = g.loc[g.direction.eq("loading")]
        unload = g.loc[g.direction.eq("unloading")]
        for _, a in load.iterrows():
            for _, b in unload.loc[unload.start_tick > a.end_tick].iterrows():
                lo, hi = max(a.s_min_deg, b.s_min_deg), min(a.s_max_deg, b.s_max_deg)
                if hi-lo < cfg["min_position_span_deg"]:
                    continue
                sep = max(abs(a[f"arm_{i}_median_deg"]-b[f"arm_{i}_median_deg"]) for i in range(6))
                x = (lo+hi)/2
                gap = (a.intercept_N + x*a.K_N_per_deg) - (b.intercept_N + x*b.K_N_per_deg)
                rows.append(dict(run_uid=uid, object_id=a.object_id, split=a.split,
                                 loading_tick=a.start_tick, unloading_tick=b.start_tick,
                                 loading_stage=a.stage, unloading_stage=b.stage,
                                 position_overlap_deg=hi-lo, comparison_s_deg=x, max_arm_difference_deg=sep,
                                 pose_matched=sep<=ARM_LIMIT, loading_minus_unloading_N=gap if sep<=ARM_LIMIT else np.nan))
    return pd.DataFrame(rows, columns=["run_uid","object_id","split","loading_tick","unloading_tick","loading_stage",
        "unloading_stage","position_overlap_deg","comparison_s_deg","max_arm_difference_deg","pose_matched","loading_minus_unloading_N"])


def reference_travel(runs, cfg):
    """First sustained loading through 0.5 and 1.5 N in one Teacher takeover."""
    rows = []
    for g in runs:
        stage = g.feedback_stage.isin(["reset", "force_feedback"]).to_numpy()
        indices = np.flatnonzero(stage)
        if not len(indices):
            raise ValueError(f"No Teacher takeover in {g.run_uid.iat[0]}")
        begin, end = indices[0], indices[-1]
        F, x = g.force_mean_N.to_numpy(), g.s.to_numpy()
        start, crossings = max(1,begin-1), []
        for threshold in (.5,1.5):
            crossing = next((i for i in range(start,end-1)
                             if F[i-1]<threshold<=min(F[i:i+3])), None)
            if crossing is None: break
            weight = (threshold-F[crossing-1]) / (F[crossing]-F[crossing-1])
            position = x[crossing-1] + weight*(x[crossing]-x[crossing-1])
            crossings.append((crossing, position))
            start = crossing
        r = dict(run_uid=g.run_uid.iat[0], episode_uid=g.episode_uid.iat[0], split=g.split.iat[0],
                 object_id=g.object_id.iat[0], low_force_N=.5, high_force_N=1.5)
        if len(crossings)<2:
            rows.append({**r,"quality":"no_bracket"}); continue
        (i,p),(j,q) = crossings
        w = g.iloc[i-1:j+1]
        span = w[ARMS].max()-w[ARMS].min()
        path = np.abs(np.diff(w.s)).sum()
        quality = []
        if not w.contact.all() or w.force_mean_N.min()<cfg["contact_threshold_N"]: quality.append("interrupted_contact")
        if not w.raw_ok.all() or w.rail.any() or w.force_age_ms_at_rx.max()>cfg["force_age_limit_ms"]: quality.append("raw_quality")
        if np.diff(w.grip_rx_ns).max()/1e6>cfg["feedback_gap_limit_ms"]: quality.append("feedback_gap")
        if span.max()>ARM_LIMIT: quality.append("arm_moved")
        if not path or (w.s.iat[-1]-w.s.iat[0])/path<cfg["direction_efficiency_min"]: quality.append("direction_unclear")
        low_bracket, high_bracket = sorted(x[i-1:i+1]), sorted(x[j-1:j+1])
        rows.append({**r,"quality":"|".join(quality) if quality else "ok","start_tick":int(g.tick_id.iat[i-1]),
                     "end_tick":int(g.tick_id.iat[j]),"n_feedback":len(w),"delta_s_deg":q-p,
                     "delta_s_bracket_low_deg":high_bracket[0]-low_bracket[1],
                     "delta_s_bracket_high_deg":high_bracket[1]-low_bracket[0],
                     "max_arm_span_deg":span.max(),"duration_ms":(g.grip_rx_ns.iat[j]-g.grip_rx_ns.iat[i-1])/1e6})
    return pd.DataFrame(rows)


def figures(runs, df):
    colors = {"loading":"#237a94", "unloading":"#be6539"}
    fig, axes = plt.subplots(2, 5, figsize=(16,6.2), sharey=True, constrained_layout=True)
    for ax,g in zip(axes.flat, sorted(runs,key=lambda v:(v.object_id.iat[0],v.split.iat[0]=="dev",v.run_uid.iat[0]))):
        uid = g.run_uid.iat[0]
        rows = df[(df.run_uid==uid) & df.valid & (df.channel=="mean")]
        good = g.raw_ok & g.contact & (g.force_mean_N>=.1)
        q = g.s.where(good)
        ax.plot(q,g.force_mean_N.where(good),color=".68",lw=.9)
        for _,r in rows.iterrows():
            w = g[g.tick_id.between(r.start_tick,r.end_tick)]
            ax.plot(w.s,w.force_mean_N,lw=1.25,color=colors[r.direction])
        ax.set_title(f"{uid[:7]} · {g.force_target_effective_N.median():g} N · {g.split.iat[0]}",
                     fontsize=9)
        ax.grid(alpha=.18)
    for ax,label in zip(axes[:,0],["Bottle","Plush toy"]): ax.set_ylabel(label+"\nMean force (N)")
    fig.supxlabel("Measured gripper angle (deg, increasing toward closure)")
    fig.suptitle("Contact traces in time order · grey: observed · blue: retained closing windows · rust: retained opening windows",fontsize=12)
    fig.savefig(OUT/"figures"/"force_displacement.png",dpi=165); plt.close(fig)
    v = df.query("valid and channel == 'mean'").copy()
    fig, axes = plt.subplots(1,2,figsize=(10,4.8),sharey=True, constrained_layout=True)
    for ax,(direction, label) in zip(axes, [("loading","Closing"),("unloading","Opening")]):
        d = v[v.direction==direction].groupby(["object_id","run_uid","split","force_bin"],as_index=False).K_N_per_deg.median()
        for (obj,uid,split), a in d.groupby(["object_id","run_uid","split"]):
            x = np.array([LABELS.index(f) for f in a.force_bin]) + (-.12 if obj=="bottle" else .12)
            ax.scatter(x,a.K_N_per_deg,color="#21799b" if obj=="bottle" else "#b4602d",
                       marker="D" if split=="dev" else "o",s=28,alpha=.8)
        ax.set(xticks=np.arange(len(LABELS)),xticklabels=LABELS,xlabel="Window median mean force (N)",title=label)
        ax.grid(alpha=.18); ax.axhline(0,color=".55",lw=.7)
    axes[0].set_ylabel("Per-recording median local slope (N/deg)")
    fig.suptitle("Effective contact slopes · blue: bottle · rust: plush toy · diamond: development recording",fontsize=11)
    fig.savefig(OUT/"figures"/"stiffness_force_bins.png",dpi=165); plt.close(fig)


def sensitivity(runs, cfg, primary):
    alt = {**cfg, "min_position_span_deg":max(6*cfg["encoder_step_deg"],2*cfg["settled_position_span_p95_deg"])}
    rng = np.random.default_rng(SEED)
    settled = pd.DataFrame([r for g in runs for r in analyze_run(g,alt,rng)])
    summary, counts = [], []
    for label,allrows,threshold in [
        ("short_constant_command",primary,cfg["min_position_span_deg"]),("settled_constant_command",settled,alt["min_position_span_deg"])
    ]:
        for arm in (.5,1.,2.):
            d = allrows.query("channel=='mean' and K_N_per_deg==K_N_per_deg and max_arm_span_deg<=@arm").copy()
            d["valid"] = True
            pairs = matched_branches(d,{**cfg,"min_position_span_deg":threshold})
            if label=="settled_constant_command" and arm==ARM_LIMIT:
                pairs.to_csv(OUT/"hysteresis_sensitivity_pairs.csv",index=False,float_format="%.9g")
            counts.append(dict(excitation_rule=label,min_s_span_deg=threshold,arm_window_limit_deg=arm,
                               accepted_windows=len(d),independent_recordings=d.run_uid.nunique(),
                               position_overlap_pairs=len(pairs),position_and_pose_pairs=int(pairs.pose_matched.sum())))
            for (obj,uid,split,direction,band),w in d.groupby(["object_id","run_uid","split","direction","force_bin"]):
                summary.append(dict(excitation_rule=label,min_s_span_deg=threshold,arm_window_limit_deg=arm,
                            object_id=obj,run_uid=uid,split=split,direction=direction,force_bin=band,
                            n_windows=len(w), K_median_N_per_deg=w.K_N_per_deg.median()))
    pd.DataFrame(summary).to_csv(OUT/"stiffness_sensitivity.csv",index=False,float_format="%.9g")
    pd.DataFrame(counts).to_csv(OUT/"stiffness_support.csv",index=False,float_format="%.9g")


def common_band_figure(travel):
    fig,ax = plt.subplots(figsize=(8,5), constrained_layout=True)
    d = travel.sort_values(["object_id","split","run_uid"]).reset_index(drop=True)
    y = np.arange(len(d))
    for i,r in d.iterrows():
        if pd.isna(r.get("delta_s_deg")): continue
        col = "#21799b" if r.object_id=="bottle" else "#b4602d"
        ax.hlines(i,r.delta_s_bracket_low_deg,r.delta_s_bracket_high_deg,color=col,lw=1.5)
        ax.scatter(r.delta_s_deg,i,s=45,edgecolors=col, facecolors=col if r.quality=="ok" else "white",
                   marker="D" if r.split=="dev" else "o",zorder=3)
    ax.set(yticks=y,yticklabels=[("Bottle" if r.object_id=="bottle" else "Plush")+"  "+r.run_uid[:7] for _,r in d.iterrows()],
           xlabel="Measured gripper closure from 0.5 N to 1.5 N (deg)",xlim=(0,None))
    ax.invert_yaxis(); ax.grid(axis="x",alpha=.2)
    ax.set_title("Same force rise across ten grasps\nFilled: arm span ≤1° on every axis · open: arm moved · diamond: development grasp",fontsize=11)
    fig.savefig(OUT/"figures"/"same_force_travel.png",dpi=165);plt.close(fig)


def main():
    (OUT/"figures").mkdir(exist_ok=True)
    ticks, raw = [pl.read_parquet(OUT/name).to_pandas() for name in ["aligned_ticks.parquet","native_force.parquet"]]
    runs = [align(g, raw[raw.run_uid.eq(uid)]) for uid,g in ticks.groupby("run_uid")]
    cfg = calibrate(runs,raw)
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame([r for g in runs for r in analyze_run(g,cfg,rng)])
    df.to_csv(OUT/"stiffness_analysis.csv",index=False,float_format="%.9g")
    pairs = matched_branches(df,cfg)
    pairs.to_csv(OUT/"hysteresis_pairs.csv",index=False,float_format="%.9g")
    travel = reference_travel(runs,cfg)
    travel.to_csv(OUT/"common_force_travel.csv",index=False,float_format="%.9g")
    (OUT/"stiffness_config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    sensitivity(runs,cfg,df)
    figures(runs,df)
    common_band_figure(travel)
    valid = df.query("valid and channel == 'mean'")
    print("thresholds",cfg)
    print(valid.groupby(["object_id","run_uid","direction"]).K_N_per_deg.agg(["size","median"]).to_string())
    print("overlapping position pairs",len(pairs),"also pose matched",pairs.pose_matched.sum())
    print(travel.to_string(index=False))


if __name__=="__main__":
    main()
