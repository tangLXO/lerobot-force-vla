"""Independent action checks, one conditional 200 ms input ablation and report figures."""

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
contact = importlib.import_module("examples.force_student.stage7_contact")


def sensitivity():
    """Resolve the individual input contributions in the prespecified 200 ms slope baseline."""
    import torch

    from lerobot.force_student.pilot_data import load_pilot_data
    from lerobot.force_student.pilot_experiment import (
        action_table,
        feature_columns,
        fit_action_mlp,
        load_action_mlp,
    )

    torch.set_num_threads(1)
    episodes = load_pilot_data(ROOT)
    frame = action_table(episodes)
    y = frame.delta_close_deg.to_numpy()
    tr = frame.split.eq("train").to_numpy()
    base = frame[feature_columns("B1")].to_numpy("f4")
    history = contact.build_history(episodes, frame, 200)
    output = OUT / "sensitivity"
    output.mkdir(exist_ok=True)
    predictions = frame[
        ["run_uid", "tick_id", "split", "object_id", "stage", "event_id", "delta_close_deg"]
    ].copy()
    tables = {k: [] for k in ("primary", "stages", "events", "curves", "reloaded")}
    for key, additional in [
        ("force_200ms", history["force"]),
        ("force_position_200ms", np.column_stack((history["force"], history["position"]))),
    ]:
        inputs = contact.pack(base, additional)
        for seed in contact.SEEDS:
            fit = fit_action_mlp(inputs, y, tr, seed=seed, steps=500, batch_size=128, lr=3e-4)
            pred = fit.predict(inputs)
            path = output / f"{key}_s{seed}.pt"
            fit.save(path)
            replay = load_action_mlp(path).predict(inputs)
            np.testing.assert_array_equal(pred, replay)
            tables["reloaded"].append(
                {"model": key, "seed": seed, "max_abs_deg": float(np.abs(replay - pred).max())}
            )
            contact.append_metrics(frame, y, pred, key, seed, tables)
            predictions[f"{key}_s{seed}"] = pred
            tables["curves"].extend({"model": key, "seed": seed, **row} for row in fit.curve)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    print(
        pd.DataFrame(tables["primary"]).groupby(["model", "object"])[["mae_deg", "direction_accuracy"]].mean()
    )


def probe_shortcuts(frame, pred):
    """Read opening, current force and gain from a frozen relative history code."""
    train = frame.split.eq("train").to_numpy()
    z = pred[[f"history_z{i}" for i in range(1, 5)]].to_numpy()
    q = (frame.close_sign * frame.q_measured_deg).to_numpy()
    f = frame[["force_left_N", "force_right_N"]].to_numpy().mean(axis=1)
    gain = frame.gain_id.eq("B").to_numpy(float)
    target = np.column_stack((q, f, gain))
    rows = []
    for name, features in [("train_mean", np.zeros((len(q), 1))), ("four_dim_history_z", z)]:
        # Eight training recordings have equal total weight; use the same regularization for all three readouts.
        _, run_ids, counts = np.unique(
            frame.run_uid.to_numpy()[train], return_inverse=True, return_counts=True
        )
        weights = 1.0 / counts[run_ids]
        mu = np.average(features[train], axis=0, weights=weights)
        sd = np.sqrt(np.average((features[train] - mu) ** 2, axis=0, weights=weights))
        sd[sd < 1e-8] = 1.0
        norm = (features - mu) / sd
        m = np.average(target[train], axis=0, weights=weights)
        design = norm[train] * np.sqrt(weights[:, None])
        rhs = (target[train] - m) * np.sqrt(weights[:, None])
        beta = np.linalg.solve(design.T @ design + 0.01 * np.eye(design.shape[1]), design.T @ rhs)
        estimate = norm @ beta + m
        for uid, run in frame.loc[~train].groupby("run_uid"):
            ix = run.index.to_numpy()
            rows.append(
                {
                    "readout": name,
                    "run_uid": uid,
                    "n": len(ix),
                    "object": run.object_id.iat[0],
                    "opening_mae_deg": np.mean(np.abs(q[ix] - estimate[ix, 0])),
                    "force_mae_N": np.mean(np.abs(f[ix] - estimate[ix, 1])),
                    "gain_acc": np.mean((estimate[ix, 2] >= 0.5) == gain[ix]),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "latent_shortcut_probes.csv", index=False)


def recheck_features(episodes, frame, full, secondary):
    """Reconstruct every final feature bank and reload the original primary, sensitivity and fold weights."""
    from lerobot.force_student import pilot_data, pilot_experiment

    shared = pilot_experiment.action_table(episodes)
    np.testing.assert_array_equal(shared.control_dt, shared.dt_control_s)
    cols = pilot_experiment.feature_columns("B1")
    base = shared[cols].to_numpy("f4")
    meta = contact.read_meta(episodes, shared)
    relative = base.copy()
    relative[:, cols.index("position_close")] -= meta.reset_close_deg.to_numpy("f4")
    hist = {
        duration: contact.build_history(episodes, frame, duration, slope=(duration == 200))
        for duration in contact.WINDOWS
    }
    chosen = json.loads((OUT / "receipt.json").read_text(encoding="utf-8"))["selected_window_ms"]
    wide = hist[max(chosen, 200)]
    ordered = np.column_stack(tuple(hist[chosen][k] for k in ("force", "position", "command")))
    long_ordered = np.column_stack(tuple(wide[k] for k in ("force", "position", "command")))
    saved_z = np.load(OUT / "history_projection.npz")
    z = contact.HistoryProjection(saved_z["mean"], saved_z["scale"], saved_z["coefficients"]).transform(
        ordered
    )
    np.testing.assert_array_equal(z, full[[f"history_z{i}" for i in range(1, 5)]].to_numpy())
    modes = {
        "current": (base, None),
        "short_trend": (base, hist[20]["trend"]),
        "ordered_force": (base, hist[chosen]["force"]),
        "ordered_force_position": (base, np.column_stack((hist[chosen]["force"], hist[chosen]["position"]))),
        "ordered_force_position_command": (base, ordered),
        "learned_history": (base, z),
        "current_reset_relative": (relative, None),
        "latent_reset_relative": (relative, z),
        "slope_window_base": (base, long_ordered),
        "excitation_flag": (base, np.column_stack((long_ordered, wide["slope"][:, 0]))),
        "excitation_and_slope": (base, np.column_stack((long_ordered, wide["slope"]))),
        "force_200ms": (base, wide["force"]),
        "force_position_200ms": (base, np.column_stack((wide["force"], wide["position"]))),
    }
    original = json.loads((OUT / "feature_receipts.json").read_text(encoding="utf-8"))
    checks = []
    for name, (condition, added) in modes.items():
        bank = contact.pack(condition, added)
        digest = hashlib.sha256(bank.tobytes()).hexdigest()
        if name in original and digest != original[name]["feature_sha256"]:
            raise ValueError(f"Input bank changed for {name}")
        directory, target = (OUT / "weights", full) if name in original else (OUT / "sensitivity", secondary)
        for seed in contact.SEEDS:
            weight = pilot_experiment.load_action_mlp(directory / f"{name}_s{seed}.pt")
            diff = np.abs(weight.predict(bank) - target[f"{name}_s{seed}"].to_numpy()).max()
            checks.append(
                {
                    "stage": "full",
                    "model": name,
                    "seed": seed,
                    "fold": "",
                    "difference": float(diff),
                    "feature_sha256": digest,
                }
            )
    folds = pd.read_csv(OUT / "window_folds.csv")
    for duration in (0, *contact.WINDOWS):
        bank = contact.pack(base, hist[duration]["stats"] if duration else None)
        digest = hashlib.sha256(bank.tobytes()).hexdigest()
        for row in folds[folds.duration_ms.eq(duration)].itertuples():
            test = frame.run_uid.eq(row.held_train_run).to_numpy()
            held = frame.loc[test]
            weight = pilot_experiment.load_action_mlp(
                OUT / "screen" / f"{duration}ms_{row.held_train_run[:8]}.pt"
            )
            pred = weight.predict(bank[test])
            s = contact.pooled_scores(held, held.delta_close_deg.to_numpy(), pred)
            diff = max(abs(s["mae_deg"] - row.mae_deg), abs(s["direction_accuracy"] - row.direction_accuracy))
            checks.append(
                {
                    "stage": "screen",
                    "model": f"{duration}ms",
                    "seed": 42,
                    "fold": row.held_train_run,
                    "difference": float(diff),
                    "feature_sha256": digest,
                }
            )
    rows = pd.DataFrame(checks)
    rows.to_csv(OUT / "final_loader_reloads.csv", index=False)
    if rows.difference.max() > 1e-6:
        raise ValueError("One or more final-loader weights did not reproduce")
    return {
        "verified_weight_count": len(rows),
        "original_full_input_digests_matched": len(original),
        "control_dt": "verified elementwise equal to originally recorded dt_control_s",
        "max_prediction_difference_deg": float(rows.loc[rows.stage.eq("full"), "difference"].max()),
        "max_fold_metric_difference": float(rows.loc[rows.stage.eq("screen"), "difference"].max()),
        "reader_sha256": hashlib.sha256(Path(pilot_data.__file__).read_bytes()).hexdigest(),
        "action_experiment_sha256": hashlib.sha256(Path(pilot_experiment.__file__).read_bytes()).hexdigest(),
    }


def verify():
    """Recompute recording-level action scores using the archived predictions and source labels."""
    import torch

    from lerobot.force_student.pilot_data import load_pilot_data
    from lerobot.force_student.pilot_experiment import action_table, feature_columns, fit_action_mlp

    torch.set_num_threads(1)
    episodes = load_pilot_data(ROOT)
    frame = pd.concat([ep.ticks.loc[ep.ticks.valid_feedback_label] for ep in episodes], ignore_index=True)
    full = pd.read_parquet(OUT / "predictions.parquet")
    confirm = pd.read_parquet(OUT / "sensitivity/predictions.parquet")
    np.testing.assert_array_equal(
        frame[["run_uid", "tick_id"]].to_numpy(), full[["run_uid", "tick_id"]].to_numpy()
    )
    np.testing.assert_array_equal(
        frame[["run_uid", "tick_id"]].to_numpy(), confirm[["run_uid", "tick_id"]].to_numpy()
    )
    np.testing.assert_allclose(
        frame.delta_close_deg, frame.close_sign * (frame.q_sent_deg - frame.q_prev_sent_deg), atol=0
    )
    probe_shortcuts(frame, full)
    truth = frame.delta_close_deg.to_numpy()
    common = action_table(episodes)
    history = contact.build_history(episodes, frame, 20)
    design = contact.pack(common[feature_columns("B1")].to_numpy("f4"), history["trend"])
    replay = fit_action_mlp(design, truth, frame.split.eq("train").to_numpy(), seed=42)
    replay_error = float(np.max(np.abs(replay.predict(design) - full.short_trend_s42.to_numpy())))
    if replay_error > 1e-5:
        raise ValueError("A fresh-process CPU fit changed the archived 20 ms candidate")
    diffs = []
    stage_counts = []
    for path, archive in [(OUT, full), (OUT / "sensitivity", confirm)]:
        scores = pd.read_csv(path / "primary.csv")
        for row in scores.itertuples():
            means = []
            for stage in contact.COMMON_STAGES:
                ix = (frame.run_uid.eq(row.run_uid) & frame.stage.eq(stage)).to_numpy()
                act = archive[f"{row.model}_s{row.seed}"].to_numpy(dtype="f8")[ix]
                target = truth[ix]
                a_cls = np.where(np.abs(act) > 0.02, np.sign(act), 0)
                t_cls = np.where(np.abs(target) > 0.02, np.sign(target), 0)
                means.append([np.abs(act - target).mean(), (a_cls == t_cls).mean()])
            d = np.abs(np.mean(means, axis=0) - [row.mae_deg, row.direction_accuracy])
            diffs.append(d.max())
        expected = len(scores)
        if len(diffs) < expected:
            raise ValueError("Missing independent dev run/seed comparisons")
    for (uid, stage), sub in frame.loc[frame.split.eq("dev")].groupby(["run_uid", "stage"]):
        stage_counts.append(
            {
                "run_uid": uid,
                "stage": stage,
                "n": len(sub),
                "events": sub.event_id.nunique(),
                "returned_event_count": sub.loc[sub.event_returned_to_band, "event_id"].nunique(),
                "slope_eligible": int(full.loc[sub.index, "slope_valid"].sum()),
            }
        )
    pd.DataFrame(stage_counts).to_csv(OUT / "development_coverage.csv", index=False)
    w = pd.read_csv(OUT / "window_folds.csv")
    if w.groupby("duration_ms").held_train_run.nunique().ne(8).any() or set(w.held_train_run) != set(
        frame.loc[frame.split.eq("train"), "run_uid"]
    ):
        raise ValueError("Window ranking folds include a development recording or omit training source")
    grouped = w.groupby("duration_ms")[["mae_deg", "direction_accuracy"]].mean()
    np.testing.assert_allclose(
        grouped, pd.read_csv(OUT / "window_scores.csv").set_index("duration_ms"), atol=1e-12
    )
    assert max(diffs) < 1e-12
    control = full.loc[full.split.eq("dev")]
    report = {
        "final_loader": recheck_features(episodes, frame, full, confirm),
        "fresh_500_update_refit_short_trend_seed42_max_difference_deg": replay_error,
        "recomputed_model_seed_recording_rows": len(diffs),
        "max_primary_metric_difference": float(max(diffs)),
        "native_decision_input_version": "1.0.0",
        "unique_train_folds": w.held_train_run.nunique(),
        "train_feedback": int(frame.split.eq("train").sum()),
        "development_feedback": int(frame.split.eq("dev").sum()),
        "slope_coverage": {str(k): int(v) for k, v in control.groupby("object_id").slope_valid.sum().items()},
        "primary_entry_sha256": hashlib.sha256(
            (ROOT / "examples/force_student/stage7_contact.py").read_bytes()
        ).hexdigest(),
        "supplemental_weights_verified": len(pd.read_csv(OUT / "sensitivity/reloaded.csv")),
        "prediction_sha256": hashlib.sha256((OUT / "predictions.parquet").read_bytes()).hexdigest(),
    }
    contact.write_json(OUT / "independent_check.json", report)
    print(json.dumps(report, indent=2))


def plot():
    """Render the screening, paired action comparison and training losses."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": ["Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    colors = {"bottle": "#305f9a", "small_plush_toy": "#c0632f"}
    marker = {"bottle": "o", "small_plush_toy": "s"}
    names = {"bottle": "红盖瓶", "small_plush_toy": "玩偶"}
    primary = pd.concat([pd.read_csv(OUT / "primary.csv"), pd.read_csv(OUT / "sensitivity/primary.csv")])
    windows = pd.read_csv(OUT / "window_folds.csv")
    fig, axs = plt.subplots(1, 3, figsize=(13.1, 4.2), gridspec_kw={"width_ratios": [1.0, 1.5, 1.5]})
    ax = axs[0]
    order = [0, *contact.WINDOWS]
    for _, group in windows.groupby("held_train_run"):
        vals = group.set_index("duration_ms").loc[order]
        ax.plot(range(len(order)), vals.mae_deg, "o-", color="#cad0d4", lw=0.65, ms=2, alpha=0.9)
    avg = windows.groupby("duration_ms").mae_deg.mean().loc[order]
    ax.plot(range(len(order)), avg, "o-", color="#183e57", lw=2, ms=4, label="八条录像等权均值")
    ax.set_xticks(
        range(len(order)), ["当前", "20", "50", "100", "200", "500", "1500"], rotation=35, ha="right"
    )
    ax.set(xlabel="统计特征的历史长度 (ms)", ylabel="动作 MAE (°/拍)", title="A　训练录像逐条留一")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    choices = [
        "current",
        "short_trend",
        "ordered_force",
        "learned_history",
        "force_200ms",
        "force_position_200ms",
        "slope_window_base",
        "excitation_and_slope",
    ]
    labels = [
        "当前力",
        "短趋势 20",
        "纯力 20",
        "隐向量 20",
        "纯力 200",
        "力＋实角 200",
        "力＋实角＋动作 200",
        "上述再加斜率",
    ]
    for j, metric in [(1, "mae_deg"), (2, "direction_accuracy")]:
        ax = axs[j]
        for s, obj in enumerate(colors):
            subset = primary[primary.object.eq(obj)]
            means = []
            for i, key in enumerate(choices):
                values = subset[subset.model.eq(key)][metric].to_numpy()
                if j == 2:
                    values = values * 100
                offset = -0.12 if s == 0 else 0.12
                ax.plot(
                    [i + offset] * len(values),
                    values,
                    marker=marker[obj],
                    ls="none",
                    c=colors[obj],
                    ms=3,
                    alpha=0.5,
                )
                means.append(values.mean())
            ax.plot(
                np.arange(len(choices)) + offset,
                means,
                marker=marker[obj],
                lw=1.2,
                c=colors[obj],
                ms=4,
                label=names[obj],
            )
        ax.set_xticks(range(len(labels)), labels, rotation=34, ha="right", fontsize=8)
        ax.set(
            ylabel=("动作 MAE (°/拍)" if j == 1 else "三类方向正确率 (%)"),
            title=("B　开发录像动作幅度" if j == 1 else "C　开发录像动作方向"),
        )
        ax.legend(frameon=False, loc="upper right" if j == 1 else "lower right", fontsize=8)
    for ax in axs:
        ax.grid(axis="y", lw=0.45, alpha=0.28)
        ax.title.set_fontsize(12)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.89, bottom=0.34, wspace=0.29)
    fig.text(
        0.055,
        0.045,
        "统计均对初次加载和稳定保力等权。A 中每条细线是一条训练录像；B、C 每种标记代表一条开发录像，浅点是三个训练种子。",
        fontsize=9,
    )
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"contact_action_comparison.{ext}", dpi=170)
    plt.close(fig)
    curves = pd.read_csv(OUT / "curves.csv")
    fig, ax = plt.subplots(figsize=(6.7, 3.65), layout="constrained")
    for key, label, color in [
        ("current", "当前力", "#71838b"),
        ("short_trend", "20 ms 双指趋势", "#305f9a"),
        ("slope_window_base", "200 ms 双指力、实角、动作", "#c0632f"),
        ("learned_history", "20 ms 四维隐向量", "#4e8765"),
    ]:
        d = curves[curves.model.eq(key)].groupby("step").loss.agg(["mean", "min", "max"])
        ax.plot(d.index, d["mean"], label=label, c=color, lw=1.6)
        ax.fill_between(d.index, d["min"], d["max"], color=color, alpha=0.13)
    ax.set(xlabel="优化器更新次数", ylabel="标准化动作的 Smooth L1 损失", title="同一动作头的训练曲线")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", lw=0.4, alpha=0.35)
    fig.savefig(OUT / "training_curves.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["sensitivity", "verify", "plot"])
    option = parser.parse_args().task
    {"sensitivity": sensitivity, "verify": verify, "plot": plot}[option]()
