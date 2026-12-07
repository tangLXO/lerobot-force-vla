"""Compare causal contact-history representations on the stage-seven Teacher action task."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "outputs/b601_algorithm_stage7/contact"
COMMON_STAGES = ("loading", "stable_hold")
SEEDS = (42, 43, 44)
WINDOWS = (20, 50, 100, 200, 500, 1500)
BINS = 8
WIDTH = 72


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def pack(fixed, additional=None):
    features = fixed if additional is None else np.column_stack((fixed, additional))
    if features.shape[1] > WIDTH:
        raise ValueError("Feature bank exceeds the predeclared common action-head size")
    x = np.zeros((len(features), WIDTH), dtype="f4")
    x[:, : features.shape[1]] = features
    return x


def describe_history(values, mask, timestamps, anchor, current, duration_ms):
    """Center on the known current value and pool native observations by their actual acquisition times."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 2:
        values = values[:, :, None]
    current = np.asarray(current, dtype=np.float64).reshape(len(anchor), 1, values.shape[2])
    values = np.where(mask[:, :, None], values - current, 0)
    age = anchor[:, None] - timestamps
    inside = mask & (age >= 0) & (age <= duration_ms * 1_000_000)
    n = inside.sum(axis=1)
    weight = np.maximum(1, n)[:, None]
    average = (values * inside[:, :, None]).sum(axis=1) / weight
    latest = np.maximum(0, inside.shape[1] - 1 - inside[:, ::-1].argmax(axis=1))
    earliest = inside.argmax(axis=1)
    rows = np.arange(len(anchor))
    span = np.maximum(1, timestamps[rows, latest] - timestamps[rows, earliest])
    slope = (values[rows, latest] - values[rows, earliest]) * (20_000_000 / span[:, None])
    slope[n < 2] = 0
    hi = np.max(np.where(inside[:, :, None], values, -np.inf), axis=1)
    lo = np.min(np.where(inside[:, :, None], values, np.inf), axis=1)
    hi[n == 0] = 0
    lo[n == 0] = 0
    stats = np.column_stack((slope, average, hi - lo, (n >= 2)))
    ordered = []
    duration_ns = duration_ms * 1_000_000
    for slot in range(BINS):
        # Oldest bin includes the left endpoint and the newest includes the decision.
        older = duration_ns * (BINS - slot) // BINS
        newer = duration_ns * (BINS - slot - 1) // BINS
        take = inside & (age <= older) & ((age > newer) if slot < BINS - 1 else (age >= 0))
        count = take.sum(axis=1)
        mean = (values * take[:, :, None]).sum(axis=1) / np.maximum(1, count)[:, None]
        ordered.extend([mean, (count > 0)[:, None]])
    return (
        stats.astype("f4"),
        np.column_stack(ordered).astype("f4"),
        np.column_stack((slope, n >= 2)).astype("f4"),
    )


def local_slope(force, fm, ft, arrival, position, pm, pt, sign, excitation_deg, force_floor):
    """Estimate a causal N/degree slope using fresh positions and force published by each receipt."""
    estimate = np.zeros((len(force), 2), dtype="f4")
    for i in range(len(force)):
        q = position[i, pm[i]] * sign[i]
        qt = pt[i, pm[i]]
        if len(q) < 6 or qt[-1] - qt[0] < 150_000_000:
            continue
        f = force[i, fm[i]].mean(axis=1)
        ts = ft[i, fm[i]]
        available = arrival[i, fm[i]]
        if not len(f) or f[-1] <= force_floor:
            continue
        # A sample valid at the decision may have arrived after an earlier position receipt.
        fp = np.full(len(qt), np.nan)
        for k, tick in enumerate(qt):
            ok = (ts <= tick) & (available <= tick) & (tick - ts <= 7_600_000)
            if ok.any():
                ix = np.flatnonzero(ok)
                fp[k] = f[ix[np.argmax(ts[ix])]]
        keep = np.isfinite(fp)
        q, fp, qt = q[keep], fp[keep], qt[keep]
        if len(q) < 6 or qt[-1] - qt[0] < 150_000_000 or fp.min() <= force_floor:
            continue
        travel, path = np.ptp(q), np.abs(np.diff(q)).sum()
        if travel < excitation_deg or abs(q[-1] - q[0]) < 0.65 * path:
            continue
        dq = q[:, None] - q[None, :]
        df = fp[:, None] - fp[None, :]
        pairs = np.tril(np.abs(dq) >= max(excitation_deg, 0.30 * travel), k=-1)
        if pairs.sum() >= 4:
            estimate[i] = [1, np.median(df[pairs] / dq[pairs])]
    return estimate


def build_history(episodes, frame, duration, slope=False):
    from lerobot.force_student.pilot_data import causal_inputs

    packed = {}
    keys = []
    cal = json.loads(
        (ROOT / "outputs/b601_contact_dynamics_pilot/prediction_config_decision_timing.json").read_text()
    )
    for episode in episodes:
        t = episode.ticks
        which = t.valid_feedback_label.to_numpy(bool)
        subset = t.loc[which]
        h = {k: np.asarray(a)[which] for k, a in causal_inputs(episode, duration).items()}
        anchor = subset.decision_anchor_ns.to_numpy(np.int64)
        sign = subset.close_sign.to_numpy()
        force = h["force"]
        fm, ft = h["force_mask"].astype(bool), h["force_time_ns"].astype("int64")
        pos, pm = h["position"], h["position_mask"].astype(bool)
        pt = h["position_time_ns"].astype("int64")
        cmd, cm = h["command"], h["command_mask"].astype(bool)
        ct = h["command_time_ns"].astype("int64")
        fs, fo, trend = describe_history(
            force, fm, ft, anchor, subset[["force_left_N", "force_right_N"]], duration
        )
        ps, po, _ = describe_history(
            pos * sign[:, None], pm, pt, anchor, subset.q_measured_deg * sign, duration
        )
        _, co, _ = describe_history(
            cmd * sign[:, None], cm, ct, anchor, subset.q_prev_sent_deg * sign, duration
        )
        groups = {
            "stats": np.column_stack((fs, ps)),
            "force": fo,
            "position": po,
            "command": co,
            "trend": trend,
        }
        if slope:
            groups["slope"] = local_slope(
                force,
                fm,
                ft,
                h["force_arrival_ns"],
                pos,
                pm,
                pt,
                sign,
                cal["calibration"]["excitation_deg"],
                cal["calibration"]["contact_proxy_N"],
            )
        for key, values in groups.items():
            packed.setdefault(key, []).append(values)
        keys.extend(zip(subset.run_uid, subset.tick_id, strict=True))
    source = pd.MultiIndex.from_tuples(keys)
    target = pd.MultiIndex.from_frame(frame[["run_uid", "tick_id"]])
    order = source.get_indexer(target)
    if source.has_duplicates or len(order) != len(source) or (order < 0).any():
        raise ValueError("Feedback anchors differ between the shared action table and contact feature reader")
    return {key: np.concatenate(parts)[order] for key, parts in packed.items()}


class HistoryProjection:
    """Supervised four-coordinate linear PLS fitted on relative histories from training recordings only."""

    def __init__(self, mean, scale, coefficients):
        self.mean, self.scale, self.coefficients = mean, scale, coefficients

    @classmethod
    def fit(cls, inputs, y, run):
        _, ids, counts = np.unique(run, return_inverse=True, return_counts=True)
        weights = 1 / counts[ids]
        weights /= weights.sum()
        mean = np.average(inputs, axis=0, weights=weights)
        scale = np.sqrt(np.average((inputs - mean) ** 2, axis=0, weights=weights))
        scale[scale < 1e-6] = 1
        residual_features = (inputs - mean) / scale
        residual_features = residual_features * np.sqrt(weights[:, None])
        b = (y - np.average(y, weights=weights)) * np.sqrt(weights)
        rotations, loadings = [], []
        for _ in range(4):
            w = residual_features.T @ b
            if np.linalg.norm(w) < 1e-12:
                break
            w /= np.linalg.norm(w)
            t = residual_features @ w
            p = residual_features.T @ t / (t @ t)
            q = b @ t / (t @ t)
            residual_features = residual_features - t[:, None] * p[None, :]
            b = b - t * q
            rotations.append(w)
            loadings.append(p)
        if not rotations:
            raise ValueError("Training histories carry no supervised PLS component")
        weight_matrix, loading_matrix = np.column_stack(rotations), np.column_stack(loadings)
        return cls(mean, scale, weight_matrix @ np.linalg.pinv(loading_matrix.T @ weight_matrix))

    def transform(self, inputs):
        return (((inputs - self.mean) / self.scale) @ self.coefficients).astype("f4")

    def save(self, path):
        np.savez(path, mean=self.mean, scale=self.scale, coefficients=self.coefficients)


def pooled_scores(rows, y, pred):
    from lerobot.force_student.pilot_experiment import score_actions

    by_stage = []
    for stage in COMMON_STAGES:
        select = rows.stage.to_numpy() == stage
        if not select.any():
            raise ValueError(f"Missing primary stage {stage} in a held recording")
        by_stage.append(score_actions(y[select], pred[select]))
    return {key: float(np.mean([r[key] for r in by_stage])) for key in ("mae_deg", "direction_accuracy")}


def screen_windows(episodes, frame, base_inputs, y, out):
    from lerobot.force_student.pilot_experiment import fit_action_mlp

    train = frame.split.eq("train").to_numpy()
    runs = sorted(frame.loc[train, "run_uid"].unique())
    table, curves = [], []
    screen = out / "screen"
    screen.mkdir(exist_ok=True)
    for duration in (0, *WINDOWS):
        if duration:
            stats = build_history(episodes, frame, duration)["stats"]
            inputs = pack(base_inputs, stats)
        else:
            inputs = pack(base_inputs)
        for run in runs:
            val = frame.run_uid.eq(run).to_numpy()
            fit = fit_action_mlp(
                inputs, y, train & ~val, seed=42, steps=100, batch_size=128, lr=3e-4, device="cpu"
            )
            pred = fit.predict(inputs[val])
            scores = pooled_scores(frame.loc[val], y[val], pred)
            table.append({"duration_ms": duration, "held_train_run": run, **scores})
            fit.save(screen / f"{duration}ms_{run[:8]}.pt")
            curves.extend({"duration_ms": duration, "held_train_run": run, **item} for item in fit.curve)
        print(f"Training-only CV: {duration} ms complete", flush=True)
    rows = pd.DataFrame(table)
    rows.to_csv(out / "window_folds.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "screen_training_curves.csv", index=False)
    by = rows.groupby("duration_ms")[["mae_deg", "direction_accuracy"]].mean()
    best = int(by.iloc[1:].mae_deg.idxmin())
    selected = int(by.iloc[1:].loc[lambda d: d.mae_deg <= 1.05 * by.loc[best, "mae_deg"]].index.min())
    by.to_csv(out / "window_scores.csv")
    return selected, best


def match_alternatives(frame, opposite_gain=False):
    """Find training donors without using the action, the model error or future observations."""
    subset = frame[
        ["run_uid", "object_id", "target_N", "gain_id", "stage", "force_left_N", "force_right_N"]
    ].copy()
    subset["lead"] = frame.close_sign * (frame.q_prev_sent_deg - frame.q_measured_deg)
    donors = np.full(len(frame), -1)
    is_train = frame.split.eq("train").to_numpy()
    src = subset[["force_left_N", "force_right_N", "lead"]].to_numpy(float)
    for i in np.flatnonzero(~is_train):
        row = subset.iloc[i]
        applicable = (
            is_train
            & subset.object_id.eq(row.object_id).to_numpy()
            & subset.target_N.eq(row.target_N).to_numpy()
            & subset.stage.eq(row.stage).to_numpy()
            & (subset.gain_id.ne(row.gain_id) if opposite_gain else subset.gain_id.eq(row.gain_id)).to_numpy()
        )
        diff = (src - src[i]) / [0.25, 0.25, 1.0]
        ix = np.flatnonzero(applicable & (np.abs(diff) <= 1).all(axis=1))
        if len(ix):
            donors[i] = ix[np.argmin((diff[ix] ** 2).sum(axis=1))]
    return donors


def read_meta(episodes, shared):
    frames = []
    for ep in episodes:
        t = ep.ticks.copy()
        start = t.q_measured_deg.where(t.feedback_stage.eq("reset")).ffill()
        t["reset_close_deg"] = t.close_sign * start
        frames.append(t.loc[t.valid_feedback_label])
    data = pd.concat(frames, ignore_index=True).set_index(["run_uid", "tick_id"])
    if "run_uid" not in shared or "tick_id" not in shared:
        raise ValueError("The shared action table must identify decision anchors")
    ix = pd.MultiIndex.from_frame(shared[["run_uid", "tick_id"]])
    data = data.loc[ix].reset_index()
    if data.run_uid.isna().any() or data.reset_close_deg.isna().any():
        raise ValueError("A feedback target has no observed contact reset")
    return data


def append_metrics(meta, y, pred, key, seed, tables):
    from lerobot.force_student.pilot_experiment import score_actions

    dev = meta.split.eq("dev")
    for uid, run in meta.loc[dev].groupby("run_uid", sort=False):
        ix = run.index.to_numpy()
        short = {"model": key, "seed": seed, "run_uid": uid, "object": run.object_id.iat[0]}
        tables["primary"].append({**short, **pooled_scores(run, y[ix], pred[ix])})
        for stage, samples in run.groupby("stage"):
            ii = samples.index.to_numpy()
            tables["stages"].append({**short, "stage": stage, **score_actions(y[ii], pred[ii])})
        for eid, samples in run.groupby("event_id"):
            ii = samples.index.to_numpy()
            tables["events"].append(
                {
                    **short,
                    "event_id": eid,
                    "stage": samples.stage.iat[0],
                    "teacher_supported": bool(samples.event_supported.iat[0]),
                    "first_tick": int(samples.tick_id.min()),
                    "last_tick": int(samples.tick_id.max()),
                    **score_actions(y[ii], pred[ii]),
                }
            )


def full_experiment(episodes, shared, meta, base, y, selected, best, out, relative_base):
    from lerobot.force_student.pilot_experiment import fit_action_mlp, load_action_mlp, score_actions

    train = meta.split.eq("train").to_numpy()
    force = build_history(episodes, meta, selected)
    short = force if selected == 20 else build_history(episodes, meta, 20)
    slope_ms = max(200, selected)
    wide = build_history(episodes, meta, slope_ms, slope=True)
    ordered = np.column_stack((force["force"], force["position"], force["command"]))
    wide_ordered = np.column_stack((wide["force"], wide["position"], wide["command"]))
    proj = HistoryProjection.fit(ordered[train], y[train], meta.run_uid.to_numpy()[train])
    proj.save(out / "history_projection.npz")
    z = proj.transform(ordered)
    ds = np.load(out / "history_projection.npz")
    np.testing.assert_array_equal(
        HistoryProjection(ds["mean"], ds["scale"], ds["coefficients"]).transform(ordered), z
    )
    extra = {
        "current": (base, None),
        "short_trend": (base, short["trend"]),
        "ordered_force": (base, force["force"]),
        "ordered_force_position": (base, np.column_stack((force["force"], force["position"]))),
        "ordered_force_position_command": (base, ordered),
        "learned_history": (base, z),
        "current_reset_relative": (relative_base, None),
        "latent_reset_relative": (relative_base, z),
    }
    wide_baseline = "ordered_force_position_command"
    if slope_ms != selected:
        wide_baseline = "slope_window_base"
        extra[wide_baseline] = (base, wide_ordered)
    extra["excitation_flag"] = (base, np.column_stack((wide_ordered, wide["slope"][:, 0])))
    extra["excitation_and_slope"] = (base, np.column_stack((wide_ordered, wide["slope"])))
    if selected != best:
        alt = wide if slope_ms == best else build_history(episodes, meta, best)
        extra["sensitivity_best_duration"] = (
            base,
            np.column_stack((alt["force"], alt["position"], alt["command"])),
        )
    (out / "weights").mkdir(exist_ok=True)
    tables = {k: [] for k in ("primary", "stages", "events", "curves", "shortcut", "reloaded", "gain")}
    predictions = meta[
        ["run_uid", "tick_id", "split", "object_id", "gain_id", "stage", "event_id", "delta_close_deg"]
    ].copy()
    predictions["slope_valid"] = wide["slope"][:, 0].astype(bool)
    predictions["slope_N_per_deg"] = wide["slope"][:, 1]
    for j in range(z.shape[1]):
        predictions[f"history_z{j + 1}"] = z[:, j]
    same, opposite = match_alternatives(meta), match_alternatives(meta, True)
    predictions["same_gain_donor_run"] = np.where(same >= 0, meta.run_uid.to_numpy()[same], "")
    predictions["same_gain_donor_tick"] = np.where(same >= 0, meta.tick_id.to_numpy()[same], -1)
    predictions["opposite_gain_donor_run"] = np.where(opposite >= 0, meta.run_uid.to_numpy()[opposite], "")
    predictions["opposite_gain_donor_tick"] = np.where(opposite >= 0, meta.tick_id.to_numpy()[opposite], -1)
    feature_receipts = {}
    for key, (fixed, additional) in extra.items():
        inputs = pack(fixed, additional)
        feature_receipts[key] = {
            "common_slots": WIDTH,
            "used_slots": fixed.shape[1] + (0 if additional is None else additional.shape[1]),
            "feature_sha256": hashlib.sha256(inputs.tobytes()).hexdigest(),
        }
        for seed in SEEDS:
            fit = fit_action_mlp(
                inputs, y, train, seed=seed, steps=500, batch_size=128, lr=3e-4, device="cpu"
            )
            pred = np.asarray(fit.predict(inputs)).reshape(-1)
            if not np.isfinite(pred).all():
                raise ValueError(f"Non-finite action from {key}/{seed}")
            path = out / "weights" / f"{key}_s{seed}.pt"
            fit.save(path)
            again = np.asarray(load_action_mlp(path).predict(inputs)).reshape(-1)
            error = float(np.max(np.abs(again - pred)))
            if error > 1e-5:
                raise ValueError(f"Checkpoint prediction mismatch in {key}/{seed}, {error}")
            tables["reloaded"].append(
                {"model": key, "seed": seed, "max_abs_deg": error, "input_dim": inputs.shape[1]}
            )
            tables["curves"].extend({"model": key, "seed": seed, **row} for row in fit.curve)
            append_metrics(meta, y, pred, key, seed, tables)
            predictions[f"{key}_s{seed}"] = pred
            for uid, run in meta.loc[~train].groupby("run_uid", sort=False):
                ri = run.index.to_numpy()
                if key in {"learned_history", "latent_reset_relative", "ordered_force_position_command"}:
                    ix = ri[same[ri] >= 0]
                    if len(ix):
                        swapped_inputs = pack(fixed[ix], additional[same[ix]])
                        swapped = fit.predict(swapped_inputs)
                        tables["shortcut"].append(
                            {
                                "model": key,
                                "seed": seed,
                                "run_uid": uid,
                                "eligible": len(ix),
                                "all": len(ri),
                                "history_rms_change": float(
                                    np.sqrt(np.mean((additional[same[ix]] - additional[ix]) ** 2))
                                ),
                                "mean_abs_action_change_deg": float(np.abs(swapped - pred[ix]).mean()),
                                "recorded_mae_deg": score_actions(y[ix], pred[ix])["mae_deg"],
                                "swapped_mae_deg": score_actions(y[ix], swapped)["mae_deg"],
                            }
                        )
                if key in {"current", "learned_history", "latent_reset_relative"}:
                    ix = ri[opposite[ri] >= 0]
                    if len(ix):
                        donor = opposite[ix]
                        matches = np.sign(np.where(np.abs(y[ix]) > 0.02, y[ix], 0)) == np.sign(
                            np.where(np.abs(y[donor]) > 0.02, y[donor], 0)
                        )
                        tables["gain"].append(
                            {
                                "model": key,
                                "seed": seed,
                                "run_uid": uid,
                                "n": len(ix),
                                "all": len(ri),
                                "distinct_donor_runs": len(np.unique(meta.run_uid.to_numpy()[donor])),
                                "teacher_pair_delta_mae_deg": float(np.abs(y[ix] - y[donor]).mean()),
                                "teacher_threeway_agreement": float(matches.mean()),
                                "model_mae_deg": score_actions(y[ix], pred[ix])["mae_deg"],
                            }
                        )
        print(f"Development: {key}, all three fixed seeds trained and reloaded", flush=True)
    for key, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / f"{key}.csv", index=False)
    predictions.to_parquet(out / "predictions.parquet", index=False)
    write_json(out / "feature_receipts.json", feature_receipts)
    return {
        "selected_window_ms": selected,
        "minimum_cv_window_ms": best,
        "slope_window_ms": slope_ms,
        "slope_base": wide_baseline,
        "fully_fitted_models": list(extra),
        "weights_reloaded": len(tables["reloaded"]),
    }


def selection_checks(out):
    df = pd.read_csv(out / "primary.csv")
    mean = df.groupby(["model", "object"], as_index=False)[["mae_deg", "direction_accuracy"]].mean()
    mean.to_csv(out / "seed_means.csv", index=False)
    base = df.loc[df.model.eq("current")].set_index(["seed", "run_uid"])
    result = {}
    for key, group in df.groupby("model"):
        other = group.set_index(["seed", "run_uid"]).reindex(base.index)
        improve = (other.mae_deg < base.mae_deg) & (other.direction_accuracy >= base.direction_accuracy)
        joint = improve.groupby(level="seed").all()
        result[key] = {
            "joint_passing_seeds": [int(seed) for seed in joint.index[joint]],
            "pass": bool(joint.sum() >= 2),
        }
    return result


def verify_cutoff(episodes, meta, duration):
    from dataclasses import replace

    ep = next(ep for ep in episodes if ep.split == "dev")
    view = meta.loc[meta.run_uid.eq(ep.run_uid)].reset_index(drop=True)
    i = min(12, len(view) - 2)
    frame, anchor = int(view.frame_index.iat[i]), int(view.decision_anchor_ns.iat[i])
    before = build_history([ep], view, duration, slope=True)
    modified, native = ep.ticks.copy(), ep.native.copy()
    modified.loc[frame:, "q_sent_deg"] += 130
    modified.loc[frame + 1 :, "q_measured_deg"] -= 80
    after = (native.timestamp_ns > anchor) | (native.arrival_timestamp_ns > anchor)
    native.loc[after, ["force_left_N", "force_right_N"]] += 17
    replay = build_history([replace(ep, ticks=modified, native=native)], view, duration, slope=True)
    changes = {k: float(np.max(np.abs(replay[k][i] - before[k][i]))) for k in before}
    if max(changes.values()) != 0:
        raise ValueError(f"Post-decision values changed selected contact features: {changes}")
    next_rows = max(float(np.max(np.abs(replay[k][i + 1 :] - before[k][i + 1 :]))) for k in before)
    if next_rows <= 0:
        raise ValueError("A cutoff test mutated no subsequently observable features")
    return {
        "run_uid": ep.run_uid,
        "frame": frame,
        "anchor_ns": anchor,
        "future_raw_count": int(after.sum()),
        "same_anchor_max_diff": changes,
        "later_max_diff": next_rows,
    }


def main():
    import torch

    from lerobot.force_student.pilot_data import load_pilot_data
    from lerobot.force_student.pilot_experiment import action_table, feature_columns

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--reuse-screen", action="store_true", help="Use existing eight-fold results in the output directory"
    )
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    episodes = load_pilot_data(ROOT)
    shared = action_table(episodes, window_ms=100)
    meta = read_meta(episodes, shared)
    y = meta.delta_close_deg.to_numpy()
    cols = feature_columns("B1")
    base_inputs = shared[cols].to_numpy("f4")
    relative = base_inputs.copy()
    relative[:, cols.index("position_close")] -= meta.reset_close_deg.to_numpy("f4")
    if args.reuse_screen:
        scores = pd.read_csv(out / "window_scores.csv").query("duration_ms > 0").set_index("duration_ms")
        best = int(scores.mae_deg.idxmin())
        selected = int(scores.loc[scores.mae_deg <= 1.05 * scores.mae_deg.min()].index.min())
    else:
        selected, best = screen_windows(episodes, meta, base_inputs, y, out)
    receipt = full_experiment(episodes, shared, meta, base_inputs, y, selected, best, out, relative)
    receipt.update(
        action_head="common 128-SiLU-128-SiLU-1, fixed 72 input slots, host CPU",
        base_names=cols,
        direction_deadband_deg=0.02,
        n_train=int(meta.split.eq("train").sum()),
        n_development=int(meta.split.eq("dev").sum()),
        seeds=list(SEEDS),
        epoch_count=len(episodes),
        selection=selection_checks(out),
        cutoff=verify_cutoff(episodes, meta, selected),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    write_json(out / "receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
