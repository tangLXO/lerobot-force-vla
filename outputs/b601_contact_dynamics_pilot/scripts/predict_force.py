"""CPU ridge predictions from already-delivered force, measured position and submitted commands."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for library_threads in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[library_threads] = "1"
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
HORIZONS = (20, 40, 100, 200)
HISTORY_MS = np.arange(20, 1501, 20)
BIN_END_MS = (20, 40, 80, 160, 320, 640, 1000, 1500)
MS = 1_000_000
MAX_AGE = 50 * MS  # force and joint max ages in the recorded Owner contract
RIDGE_PENALTIES = np.array([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])
MODELS = ("P0", "P1", "P2", "P3")
HELD = {"7816e7b8-4bfe-4650-ac69-aa9c9383cb0c", "9d6d8602-f8c4-4377-bbde-326fb7bc955a"}


class NativeForce:
    def __init__(self, data):
        data = data.sort_values("sequence")
        data = data[data.is_valid & (data.status == "ok")].dropna(subset=["force_mean_N"])
        self.measured = data.timestamp_ns.to_numpy(dtype="int64")
        arrived = data.arrival_timestamp_ns.to_numpy(dtype="int64")
        self.available = np.maximum(self.measured, arrived)
        self.force = data.force_mean_N.to_numpy()
        self.sequence = data.sequence.to_numpy()
        # In this corpus monotonic time and availability permit a vectorized latest_causal_sample.
        assert (np.diff(self.measured) >= 0).all() and (np.diff(self.available) >= 0).all()

    def causal(self, query):
        indices = self.available.searchsorted(query, side="right") - 1
        valid = (indices >= 0) & (query - self.measured[indices] <= MAX_AGE)
        return np.where(valid, self.force[indices], np.nan), indices

    def label(self, query, tolerance_ns):
        right = self.measured.searchsorted(query).clip(0, len(self.measured) - 1)
        left = (right - 1).clip(0)
        index = np.where(query - self.measured[left] <= self.measured[right] - query, left, right)
        good = (query >= self.measured[0]) & (query <= self.measured[-1])
        good &= np.abs(self.measured[index] - query) <= tolerance_ns
        return np.where(good, self.force[index], np.nan), index


def calibrate(train, natives):
    """Derive only instrument/quiet-baseline thresholds, before any dev scoring."""
    rows = []
    for uid, ticks in train.groupby("run_uid"):
        force = natives[uid]
        origin = ticks.grip_send_end_ns.to_numpy(dtype="int64")
        f0, _ = force.causal(origin)
        # Use only the prefix before the first real contact event.
        hit = np.flatnonzero(ticks.feedback_stage.ne("pre_contact"))
        end = hit[0] if len(hit) else len(ticks)
        if end < 20:
            raise ValueError(f"No usable pre-contact calibration interval in {uid}")
        q = ticks.q_measured_deg.to_numpy()
        u = ticks.q_sent_deg.to_numpy()
        dq = np.abs(np.diff(q))
        quantum = np.quantile(dq[dq > 1e-7], .05)
        q_hold = np.lib.stride_tricks.sliding_window_view(q[:end], 12)
        u_hold = np.lib.stride_tricks.sliding_window_view(u[:end], 12)
        stationary = np.ptp(u_hold, axis=1) <= quantum
        q_jitter = np.quantile(np.ptp(q_hold[stationary], axis=1), .95) if stationary.any() else 0.
        row = {"quantum_deg": quantum, "quiet_position_span_deg": q_jitter,
               "quiet_force_ceiling_N": np.nanquantile(f0[:end], .995),
               "period_ns": np.median(np.diff(force.measured))}
        for h in HORIZONS:
            query = origin[:end] + h * MS
            y, _ = force.label(query, row["period_ns"])
            row[f"dir_{h}"] = np.nanquantile(np.abs((y - f0[:end])[query < origin[end-1]]), .95)
        rows.append(row)
    median = pd.DataFrame(rows).median().to_dict()
    return {"excitation_deg": max(4 * median["quantum_deg"], median["quiet_position_span_deg"]),
            "contact_proxy_N": median["quiet_force_ceiling_N"] + max(median[f"dir_{h}"] for h in HORIZONS),
            "label_tolerance_ns": int(median["period_ns"]),
            "direction_deadband_N": {str(h): median[f"dir_{h}"] for h in HORIZONS},
            "median_calibration": median}


def history_features(ticks, native):
    """Each 20-ms grid cell uses observations physically available at that cell's time."""
    t = ticks.grip_send_end_ns.to_numpy(dtype="int64")
    decision = ticks.decision_anchor_ns.to_numpy(dtype="int64")
    rx = ticks.grip_rx_ns.to_numpy(dtype="int64")
    assert (rx <= decision).all() and (decision <= t).all()
    assert (np.diff(decision) > 0).all() and (np.diff(t) > 0).all()
    assert (t[:-1] < decision[1:]).all()
    q = (ticks.q_measured_deg * ticks.close_sign).to_numpy()
    u = (ticks.q_sent_deg * ticks.close_sign).to_numpy()
    now, raw_index = native.causal(t)
    grid = t[:, None] - HISTORY_MS * MS
    qi = decision.searchsorted(grid, side="right") - 1
    ui = t.searchsorted(grid, side="right") - 1
    fh, _ = native.causal(grid)
    valid = np.isfinite(now) & np.isfinite(fh).all(axis=1) & (qi >= 0).all(axis=1) & (ui >= 0).all(axis=1)
    valid &= (t - rx <= MAX_AGE) & (grid - rx[qi] <= MAX_AGE).all(axis=1)
    valid &= (grid - t[ui] <= MAX_AGE).all(axis=1)
    # A causal history can include a contact transition, but may not jump over an unrecorded tick.
    block = np.r_[0, np.cumsum(np.diff(ticks.tick_id) != 1)]
    valid &= block[ui[:, -1]] == block
    p1 = np.c_[now, q, u - q]
    names = ["force_mean_N", "measured_close_deg", "command_minus_measured_deg"]
    hist = []
    lo = 0
    for hi in BIN_END_MS:
        members = (HISTORY_MS > lo) & (HISTORY_MS <= hi)
        for a, desc in ((fh - now[:, None], "force"), (q[qi] - q[:, None], "position"),
                        (u[ui] - u[:, None], "command")):
            hist.append(a[:, members].mean(axis=1))
            names.append(f"{desc}_past_minus_current_{lo}_{hi}ms")
        lo = hi
    return np.column_stack([p1, *hist]), valid, now, raw_index, names


def local_stiffness(ticks, native, calibration):
    """A real-time effective-slope proxy from the last 300 ms of *received* position samples."""
    decision = ticks.decision_anchor_ns.to_numpy(dtype="int64")
    t = ticks.grip_send_end_ns.to_numpy(dtype="int64")
    rx = ticks.grip_rx_ns.to_numpy(dtype="int64")
    q = (ticks.q_measured_deg * ticks.close_sign).to_numpy()
    u = (ticks.q_sent_deg * ticks.close_sign).to_numpy()
    # Reuse is a repeat readout, not a new motion/force observation.
    ids = np.flatnonzero(np.r_[True, np.diff(ticks.grip_rx_seq) != 0])
    rx, q_fresh, seen = rx[ids], q[ids], decision[ids]
    assert (np.diff(rx) > 0).all()
    force, _ = native.causal(rx)
    start = rx.searchsorted(t - 300 * MS)
    stop = seen.searchsorted(t, side="right")
    minimum = calibration["excitation_deg"]
    floor = calibration["contact_proxy_N"]
    now, _ = native.causal(t)
    values = np.zeros((len(t), 3))
    for i, (a, b) in enumerate(zip(start, stop, strict=True)):
        if b-a < 6 or rx[b-1]-rx[a] < 150 * MS or now[i] <= floor:
            continue
        x, y = q_fresh[a:b], force[a:b]
        if not np.isfinite(y).all() or y.min() <= floor:
            continue
        span = np.ptp(x)
        path = np.abs(np.diff(x)).sum()
        if span < minimum or abs(x[-1]-x[0]) < .65 * path:
            continue
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        take = np.tril(np.abs(dx) >= max(minimum, .30 * span), k=-1)
        if take.sum() < 4:
            continue
        slope = np.median(dy[take] / dx[take])
        values[i] = 1., slope, slope * (u[i] - q[i])
    return values


def assemble(ticks_all, raw_by_uid, calibration):
    features, metadata = [], []
    for uid, ticks in ticks_all.groupby("run_uid", sort=False):
        ticks = ticks.sort_values("decision_anchor_ns").reset_index(drop=True)
        native = raw_by_uid[uid]
        x2, valid, now, raw_i, names = history_features(ticks, native)
        x3 = local_stiffness(ticks, native, calibration)
        features.append(np.c_[x2, x3])
        t = ticks.grip_send_end_ns.to_numpy(dtype="int64")
        meta = ticks[["run_uid", "episode_uid", "object_id", "split", "frame_index", "tick_id", "stage",
                      "decision_anchor_ns", "grip_send_end_ns", "grip_rx_ns"]].copy()
        meta["force_input_N"] = now
        meta["force_input_seq"] = native.sequence[raw_i]
        meta["force_input_measured_ns"] = native.measured[raw_i]
        meta["force_input_available_ns"] = native.available[raw_i]
        meta["local_stiffness_valid"] = x3[:, 0].astype(bool)
        meta["local_stiffness_N_deg"] = np.where(x3[:, 0], x3[:, 1], np.nan)
        for h in HORIZONS:
            query = t + h * MS
            y, li = native.label(query, calibration["label_tolerance_ns"])
            valid &= np.isfinite(y) & (native.measured[li] > t) & (native.measured[li] <= t[-1])
            # Do not forecast into another recorded epoch or through an interruption.
            lti = (t.searchsorted(native.measured[li], side="right") - 1).clip(0, len(t)-1)
            block = np.r_[0, np.cumsum(np.diff(ticks.tick_id) != 1)]
            valid &= block[lti] == block
            meta[f"force_target_{h}_N"] = y
            meta[f"force_target_{h}_seq"] = native.sequence[li]
            meta[f"force_target_{h}_measured_ns"] = native.measured[li]
            meta[f"force_target_{h}_intervening_submissions"] = lti - np.arange(len(t))
        # A horizon shares exactly the same valid origins as every other horizon and every model.
        metadata.append(meta.loc[valid].reset_index(drop=True))
        features[-1] = features[-1][valid]
    return np.vstack(features), pd.concat(metadata, ignore_index=True), names + [
        "effective_slope_valid", "effective_slope_N_deg", "effective_slope_times_command_gap_N"]


def ridge(x, y, xt, strengths):
    """Standardize inside each fit, then center, eigensolve and intercept-correct the ridge."""
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-12] = 1.
    xx = (x-mean)/std
    vv = (xt-mean)/std
    eig, vectors = np.linalg.eigh(xx.T @ xx / len(xx))
    y_mean = y.mean(axis=0)
    xy = vectors.T @ (xx.T @ (y-y_mean)) / len(xx)
    result = np.empty((len(xt), len(strengths), y.shape[1]))
    for j, strength in enumerate(strengths):
        weights = vectors @ (xy / (eig[:, None]+strength))
        result[:, j, :] = vv @ weights + y_mean
    return result


def scores(target_delta, prediction, deadband):
    error = prediction-target_delta
    def direction(values):
        return np.where(values > deadband, 1, np.where(values < -deadband, -1, 0))
    actual = direction(target_delta)
    moving = actual != 0
    hit = direction(prediction) == actual
    return {"n": len(error), "mae_N": np.abs(error).mean(), "rmse_N": np.sqrt(np.mean(error**2)),
            "direction_accuracy_3way": hit.mean(), "n_true_moving": moving.sum(),
            "moving_direction_accuracy": hit[moving].mean() if moving.any() else np.nan,
            "true_steady_fraction": 1-moving.mean(), "deadband_N": deadband}


def score_groups(pred, calibration):
    records = []
    for horizon, sub in pred.groupby("horizon_ms"):
        groups = [("overall", "all", sub)]
        for unit in ("object_id", "run_uid", "stage", "contact_group", "local_stiffness_valid"):
            groups.extend((unit, str(k), g) for k, g in sub.groupby(unit))
        for (uid, stage), g in sub.groupby(["run_uid", "stage"]):
            groups.append(("run_stage", f"{uid}/{stage}", g))
        for (obj, contact), g in sub.groupby(["object_id", "contact_group"]):
            groups.append(("object_contact_group", f"{obj}/{contact}", g))
        for category, key, group in groups:
            actual = (group.target_force_N - group.force_input_N).to_numpy()
            results = {}
            for model in (*MODELS, "P2_mask"):
                delta = group[f"{model}_delta_N"].to_numpy()
                results[model] = scores(actual, delta, calibration["direction_deadband_N"][str(horizon)])
            for model, metrics in results.items():
                row = {"split": "dev", "grouping": category, "group": key, "horizon_ms": horizon,
                       "model": model, **metrics, "n_recordings": group.run_uid.nunique(),
                       "mae_gain_vs_P0_N": results["P0"]["mae_N"] - metrics["mae_N"],
                       "mae_gain_vs_P2_N": results["P2"]["mae_N"] - metrics["mae_N"]}
                records.append(row)
    return pd.DataFrame(records)


def render(metrics, path_suffix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    panels = [("overall", "all", "Both development recordings"), ("contact_group", "contact", "Contact ticks"),
              ("object_id", "bottle", "Bottle • one recording"), ("object_id", "small_plush_toy", "Plush • one recording")]
    colors = ("#4d5358", "#b26a28", "#227c80", "#69549b")
    markers = ("o", "^", "s", "D")
    for ax, (scope, key, title) in zip(axes.flat, panels, strict=True):
        data = metrics[(metrics.grouping == scope) & (metrics.group == key)]
        for model, color, marker in zip(MODELS, colors, markers, strict=True):
            rows = data[data.model == model].sort_values("horizon_ms")
            ax.plot(rows.horizon_ms, rows.mae_N, marker=marker, color=color, label=model, linewidth=1.7)
        ax.set(title=title, ylabel="Force MAE (N)", xlabel="Forecast horizon (ms)", xticks=HORIZONS, ylim=(0, None))
        ax.grid(axis="y", alpha=.24)
    axes[0, 0].legend(ncol=4, fontsize=9)
    fig.savefig(OUT / f"figures/force_prediction{path_suffix}.png", dpi=180)
    plt.close(fig)


def draw_examples():
    import matplotlib.pyplot as plt
    import polars as pl

    rows = pl.read_parquet(OUT / "force_prediction_samples_wide_ridge.parquet").to_pandas()
    rows = rows[rows.horizon_ms == 40]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), layout="constrained")
    colors = {"Target": "#101e26", "P0": "#948a73", "P1": "#ae6235", "P2": "#17747b", "P3": "#7b4088"}
    styles = {"Target": "-", "P0": "--", "P1": ":", "P2": "--", "P3": "-."}
    for axis_row, (obj, episode) in zip(axes, rows.groupby("object_id"), strict=True):
        for ax, stage in zip(axis_row, ("loading", "unloading_release"), strict=True):
            event_ns = episode.loc[episode.stage == stage, "grip_send_end_ns"].iloc[0]
            seconds = (episode.grip_send_end_ns-event_ns)/1e9
            view = episode.loc[seconds.between(-.25, .75)]
            x = seconds.loc[view.index]
            for name in colors:
                y = view.target_force_N if name == "Target" else view.force_input_N + view[f"{name}_delta_N"]
                ax.plot(x, y, styles[name], color=colors[name], linewidth=2 if name=="Target" else 1.35,
                        label=name)
            ax.axvline(0, color="#808080", linewidth=.8, alpha=.55)
            action = "first loading tick" if stage == "loading" else "first releasing tick"
            obj_name = "Bottle" if obj == "bottle" else "Plush"
            ax.set(title=f"{obj_name} • {action}", xlabel="Forecast origin relative to event (s)",
                   ylabel="Force 40 ms after origin (N)")
            ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(ncol=5, fontsize=8)
    fig.savefig(OUT / "figures/force_prediction_traces.png", dpi=180)
    plt.close(fig)


def audit_inputs():
    """Truncate held recordings at event ticks and check the native causal selection by direct filtering."""
    ticks = pd.read_parquet(OUT / "aligned_ticks.parquet")
    raw = pd.read_parquet(OUT / "native_force.parquet")
    config = json.loads((OUT / "prediction_config.json").read_text())
    calibration = config["calibration_train_only"]
    tested = []
    for uid, ep in ticks[ticks.split == "dev"].groupby("run_uid"):
        ep = ep.sort_values("decision_anchor_ns").reset_index(drop=True)
        stream = raw[raw.run_uid == uid].sort_values("sequence")
        native = NativeForce(stream)
        full, valid, _, _, _ = history_features(ep, native)
        local = local_stiffness(ep, native, calibration)
        for stage in ("loading", "stable_hold", "unloading_release"):
            ids = np.flatnonzero((ep.stage == stage).to_numpy() & valid)
            i = int(ids[len(ids)//2])
            cutoff = int(ep.grip_send_end_ns.iloc[i])
            prefix = ep.iloc[:i+1]
            available = stream[(stream.timestamp_ns <= cutoff) & (stream.arrival_timestamp_ns <= cutoff)]
            short = NativeForce(available)
            x2, ok, _, _, _ = history_features(prefix, short)
            assert ok[-1]
            np.testing.assert_array_equal(x2[-1], full[i])
            np.testing.assert_array_equal(local_stiffness(prefix, short, calibration)[-1], local[i])
            for t in cutoff - np.r_[0, HISTORY_MS] * MS:
                f, idx = native.causal(t)
                eligible = stream[stream.is_valid & stream.status.eq("ok") & (stream.arrival_timestamp_ns <= t)
                                  & stream.timestamp_ns.between(t-MAX_AGE, t)]
                chosen = eligible.sort_values(["timestamp_ns", "sequence"]).iloc[-1]
                assert chosen.sequence == native.sequence[idx] and f == chosen.force_mean_N
            tested.append({"run_uid": uid, "stage": stage, "tick": int(ep.tick_id.iloc[i]),
                           "history_grid_lookups_checked": 76, "full_vs_prefix_equal": True})
    (OUT / "prediction_audit.json").write_text(json.dumps(tested, indent=2)+"\n", encoding="utf-8")


def main(extended_grid=False):
    # The wider comparison was triggered by train-fold MAE reaching the original grid boundary.
    grid = (np.r_[RIDGE_PENALTIES, 3., 10., 30., 100., 300., 1e3, 1e4]
            if extended_grid else RIDGE_PENALTIES)
    path_suffix = "_wide_ridge" if extended_grid else ""
    ticks = pd.read_parquet(OUT / "aligned_ticks.parquet")
    native = pd.read_parquet(OUT / "native_force.parquet")
    raw_by_uid = {uid: NativeForce(g) for uid, g in native.groupby("run_uid")}
    train_ticks = ticks[ticks.split == "train"]
    dev_ticks = ticks[ticks.split == "dev"]
    assert len(set(train_ticks.run_uid)) == 8 and set(dev_ticks.run_uid) == HELD
    calibration = calibrate(train_ticks, raw_by_uid)
    xtr, tr, names = assemble(train_ticks, raw_by_uid, calibration)
    train_uids = tr.run_uid.unique()
    xdv, dv, _ = assemble(dev_ticks, raw_by_uid, calibration)
    dy = tr[[f"force_target_{h}_N" for h in HORIZONS]].to_numpy() - tr.force_input_N.to_numpy()[:, None]
    predictions = {"P0": np.zeros((len(dv), len(HORIZONS)))}
    cv_rows, selected = [], {}
    boundaries = {"P1": 3, "P2": len(names)-3, "P3": len(names), "P2_mask": len(names)-2}
    losses = {model: [] for model in boundaries}
    for uid in train_uids:
        fold_cal = calibrate(train_ticks[train_ticks.run_uid != uid], raw_by_uid)
        fold_x, fold_meta, _ = assemble(train_ticks, raw_by_uid, fold_cal)
        fold_dy = fold_meta[[f"force_target_{h}_N" for h in HORIZONS]].to_numpy() - fold_meta.force_input_N.to_numpy()[:, None]
        test = fold_meta.run_uid.to_numpy() == uid
        for model, count in boundaries.items():
            predicted = ridge(fold_x[~test, :count], fold_dy[~test], fold_x[test, :count], grid)
            mae = np.abs(predicted-fold_dy[test, None, :]).mean(axis=0)
            losses[model].append(mae)
            for i, alpha in enumerate(grid):
                for j, h in enumerate(HORIZONS):
                    cv_rows.append({"held_training_run_uid": uid, "model": model, "lambda": alpha,
                                    "horizon_ms": h, "mae_N": mae[i, j], "n": test.sum()})
    for model, count in boundaries.items():
        chosen = np.mean(losses[model], axis=0).argmin(axis=0)
        selected[model] = dict(zip(map(str, HORIZONS), grid[chosen].tolist(), strict=True))
        pool = ridge(xtr[:, :count], dy, xdv[:, :count], grid)
        predictions[model] = pool[:, chosen, np.arange(len(chosen))]
    long = []
    for j, h in enumerate(HORIZONS):
        base = dv[[k for k in dv if not k.startswith("force_target_")]].copy()
        base["horizon_ms"] = h
        base["target_force_N"] = dv[f"force_target_{h}_N"]
        base["target_seq"] = dv[f"force_target_{h}_seq"]
        base["target_measured_ns"] = dv[f"force_target_{h}_measured_ns"]
        base["intervening_submissions_for_interpretation_only"] = dv[f"force_target_{h}_intervening_submissions"]
        base["label_time_error_ms"] = (base.target_measured_ns-base.grip_send_end_ns)/MS - h
        for model, value in predictions.items():
            base[f"{model}_delta_N"] = value[:, j]
        long.append(base)
    pred = pd.concat(long, ignore_index=True)
    pred["contact_group"] = np.where(pred.stage == "no_contact", "no_contact", "contact")
    metrics = score_groups(pred, calibration)
    pred.to_parquet(OUT / f"force_prediction_samples{path_suffix}.parquet", index=False)
    pd.DataFrame(cv_rows).to_csv(OUT/f"ridge_train_cv{path_suffix}.csv", index=False)
    selection = "wide_ridge" if extended_grid else "initial_ridge"
    metrics.to_csv(OUT/f"force_prediction_metrics_{selection}.csv", index=False)
    protocols = ("initial_ridge", "wide_ridge")
    if all((OUT/f"force_prediction_metrics_{key}.csv").exists() for key in protocols):
        tables = [pd.read_csv(OUT/f"force_prediction_metrics_{key}.csv").assign(ridge_search=key) for key in protocols]
        pd.concat(tables, ignore_index=True).to_csv(OUT/"force_prediction_metrics.csv", index=False)
    config = {"origin": "successful gripper receipt completion, host monotonic ns",
              "history_ms": HISTORY_MS.tolist(), "bin_end_ms": BIN_END_MS, "ridge_grid": grid.tolist(),
              "calibration_train_only": calibration, "selected_lambda": selected, "features": names,
              "feature_prefix_length_by_model": boundaries, "train_origins": len(tr), "dev_origins": len(dv),
              "train_origins_by_recording": tr.groupby("run_uid").size().to_dict(),
              "dev_origins_by_recording": dv.groupby("run_uid").size().to_dict(),
              "fraction_with_intervening_submit_by_horizon": pred.assign(
                  intervened=pred.intervening_submissions_for_interpretation_only > 0
              ).groupby("horizon_ms").intervened.mean().to_dict(),
              "label_error_abs_ms_quantiles_dev": pred.label_time_error_ms.abs().quantile([.5,.95,.99,1]).to_dict(),
              "train_valid_stiffness": int(tr.local_stiffness_valid.sum()),
              "dev_valid_stiffness": int(dv.local_stiffness_valid.sum())}
    (OUT/f"prediction_config{path_suffix}.json").write_text(json.dumps(config, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(metrics[(metrics.grouping == "overall") & metrics.model.isin(MODELS)].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true", help="Render saved metrics with matplotlib.")
    parser.add_argument("--audit", action="store_true", help="Check exact feature invariance to removing the future.")
    parser.add_argument("--wide-ridge", action="store_true", help="Run wider training-only regularization selection.")
    args = parser.parse_args()
    if args.audit:
        audit_inputs()
    elif args.plot_only:
        suffix = "_wide_ridge" if args.wide_ridge else ""
        grid = "wide_ridge" if args.wide_ridge else "initial_ridge"
        render(pd.read_csv(OUT / f"force_prediction_metrics_{grid}.csv"), suffix)
        if args.wide_ridge:
            draw_examples()
    else:
        main(args.wide_ridge)
