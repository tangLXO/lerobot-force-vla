"""Execute the frozen Force-VLA closed-loop contact experiment on local CPU."""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stage8_feedback_protocol import (
    GAINS,
    REAL_VARIANTS,
    SEEDS,
    SETTINGS,
    SYN_VARIANTS,
    TRAIN_SEEDS,
    preregistration,
    scenarios,
    trial_metrics,
)

from lerobot.force_student.causal import CausalRegressionInference
from lerobot.force_student.contact_simulation import ContactBatch
from lerobot.force_student.data import normalized_window
from lerobot.force_student.multiscale_feedback import checkpoint_path, encode_feedback, load_real_policy
from lerobot.force_student.pilot_data import sha256_file
from lerobot.force_student.pilot_experiment import fit_action_mlp, load_action_mlp

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "outputs/b601_stage8_algorithm/closed_loop"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(json.dumps(preregistration()))
    path = out / "protocol.json"
    if path.exists() and json.loads(path.read_bytes()) != protocol:
        raise ValueError("The requested evaluation differs from the frozen protocol")
    if not path.exists():
        write_json(path, protocol)


class IncrementalIP:
    """Actual source-force change across successful updates plus integral deadband."""

    def __init__(self, gains):
        self.kp, self.ki = np.asarray(gains).T
        self.previous = None

    def __call__(self, batch):
        force = batch.force_now.astype(float).mean(axis=1)
        change = np.zeros_like(force) if self.previous is None else force - self.previous
        self.previous = force
        error = batch.target_n - force
        return self.ki * batch.dt_s * np.where(abs(error) > 0.03, error, 0.0) - self.kp * change


class LearnedPolicy:
    def __init__(self, model, variant):
        self.model, self.variant = model, variant

    def __call__(self, batch):
        return self.model.predict(encode_feedback(batch, self.variant))


class HistoricGRU:
    """Run the production checkpoint's own 20-tick nine-value encoding on simulated observations."""

    def __init__(self, path):
        self.net = CausalRegressionInference(path)
        self.rows = deque(maxlen=20)

    def observe(self, batch):
        left, right = batch.force_now.astype(float).T
        mean = (left + right) / 2
        vals = np.column_stack(
            (
                left,
                right,
                mean,
                batch.target_n,
                batch.target_n - mean,
                batch.prev_command_close_deg - batch.measured_close_deg,
                batch.dt_s,
                (batch.anchor_ns - batch.force_time_ns[:, -1]) / 1e9,
                mean >= 0.1,
            )
        )
        self.rows.append(normalized_window(vals, np.ones(len(left), dtype=bool), self.net.normalization))

    def warm(self, plant):
        for back in range(19, 0, -1):
            self.observe(plant.observation(back_ticks=back))

    def __call__(self, batch):
        self.observe(batch)
        window = torch.from_numpy(np.stack(self.rows, axis=1))
        with torch.inference_mode():
            action = self.net.model(window).cpu().numpy()
        norm = self.net.normalization
        return (action * norm["action_scale_deg_s"] + norm["action_mean_deg_s"]) * batch.dt_s


def rollout(trials, policy, *, collect=(), settings=SETTINGS):
    plant = ContactBatch(trials, settings)
    if isinstance(policy, HistoricGRU):
        policy.warm(plant)
    trace, states = {}, {v: [] for v in collect}
    for step in range(settings.ticks):
        batch = plant.observation()
        for variant in collect:
            states[variant].append(encode_feedback(batch, variant))
        outcomes = plant.advance(policy(batch))
        if not trace:
            trace = {
                name: np.empty(
                    (settings.ticks, len(trials)), dtype=(bool if val.dtype == bool else np.float32)
                )
                for name, val in outcomes.items()
            }
        for name, val in outcomes.items():
            trace[name][step] = val
    trace["stop_tick"] = plant.stop_tick
    return trace, {name: np.stack(rows) for name, rows in states.items()}


def infer_gains(out):
    source = ROOT / "outputs/b601_algorithm_stage7/small_brain"
    legacy = pd.read_csv(source / "gain_counterfactuals.csv")
    predictions = pd.read_parquet(source / "predictions.parquet")
    rows = predictions.merge(legacy, on=["run_uid", "tick_id", "stage", "gain_id"], validate="one_to_one")
    # A and B are archived evaluations of the same two I/P sufficient statistics.
    # Invert the known gain matrix, thus retaining the original successful-send and deadband history.
    x = np.linalg.solve(np.array([[2.5, 12.0], [2.0, 25.0]]), rows[["A", "B"]].to_numpy().T).T
    train = rows.split.eq("train").to_numpy()
    target = rows.truth.to_numpy()
    solution = np.linalg.lstsq(x[train], target[train], rcond=None)[0]
    if (solution < 0).any():
        raise ValueError("Train-only I/P fit yielded a negative gain")
    plausible = {
        "fixed_A": rows.A.to_numpy(),
        "fixed_B": rows.B.to_numpy(),
        "train_fitted_IP": x @ solution,
        "recorded_gain_oracle": np.where(rows.gain_id.eq("A"), rows.A, rows.B),
        **{f"learned_B2_s{s}": rows[f"B2_s{s}"].to_numpy() for s in SEEDS},
    }
    observations = rows[
        ["run_uid", "tick_id", "split", "stage", "event_id", "gain_id", "object_id", "target_N", "truth"]
    ].assign(**plausible)
    observations.to_parquet(out / "real_feedback_predictions.parquet", index=False)
    metrics = []
    for keys in (["split"], ["split", "run_uid", "object_id"], ["split", "stage"], ["split", "gain_id"]):
        for _, group in observations.groupby(keys, sort=False):
            truth = group.truth.to_numpy()
            actual = np.where(abs(truth) > 0.02, np.sign(truth), 0.0)
            for model in plausible:
                p = group[model].to_numpy()
                estimate = np.where(abs(p) > 0.02, np.sign(p), 0.0)
                metrics.append(
                    {
                        "level": "/".join(keys),
                        **group[keys].iloc[0].to_dict(),
                        "model": model,
                        "n": len(p),
                        "mae_deg": abs(p - truth).mean(),
                        "maximum_abs_error_deg": abs(p - truth).max(),
                        "direction_accuracy": (actual == estimate).mean(),
                        "opposite_active": int((actual * estimate < 0).sum()),
                    }
                )
    pd.DataFrame(metrics).to_csv(out / "real_feedback_scores.csv", index=False)
    matched = pd.read_csv(source / "gain_matched_observations.csv")
    receipt = {
        "kp": float(solution[0]),
        "ki": float(solution[1]),
        "fit_train_labels": int(train.sum()),
        "dev_labels": int((~train).sum()),
        "rank": int(np.linalg.matrix_rank(x[train])),
        "same_observation_counterfactual_opposite": int(rows.counterfactual_directions_conflict.sum()),
        "matched_5N_rows": len(matched),
        "matched_both_active": int(matched.both_active.sum()),
        "matched_opposite": int(matched.opposite.sum()),
        "oracle_max_deg": float(abs(plausible["recorded_gain_oracle"] - target).max()),
        "source_hashes": {
            p: sha256_file(source / p)
            for p in ("gain_counterfactuals.csv", "gain_matched_observations.csv", "predictions.parquet")
        },
    }
    write_json(out / "real_gain_fit.json", receipt)
    print("Real action references", receipt["kp"], receipt["ki"], flush=True)


def tune(out):
    cases = scenarios("tuning")
    rows = []
    for start in range(0, len(GAINS), 8):
        grid = GAINS[start : start + 8]
        trials = cases * len(grid)
        gains = np.repeat(np.asarray(grid), len(cases), axis=0)
        traces, _ = rollout(trials, IncrementalIP(gains))
        for i, trial in enumerate(trials):
            rows.append({"kp": gains[i, 0], "ki": gains[i, 1], **trial_metrics(trial, traces, i)})
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "tuning_trials.csv", index=False)
    scores, selected = [], {}
    for family in ("all", "soft", "firm"):
        part = raw if family == "all" else raw.loc[raw.family.eq(family)]
        ranked = []
        for (kp, ki), g in part.groupby(["kp", "ki"]):
            fail = 1 - g.loc[g.pulse.ne(0), "recovered"].astype(float).mean()
            objective = (
                g.mae_planned_N.mean()
                + 0.002 * g.cumulative_abs_delta_deg.mean()
                + 0.035 * g.overshoot_N.mean()
            )
            score = (g.early_stop.mean(), 1 - g.settled_before_pulse.mean(), fail, objective)
            ranked.append((score, kp, ki))
            scores.append(
                {
                    "family_tuned": family,
                    "kp": kp,
                    "ki": ki,
                    "n": len(g),
                    "stop_fraction": score[0],
                    "initial_unsettled": score[1],
                    "recovery_failure": fail,
                    "final_cost": objective,
                }
            )
        sc, kp, ki = min(ranked)
        selected[family] = {"kp": kp, "ki": ki, "objective": list(sc), "n": len(part) // len(GAINS)}
    pd.DataFrame(scores).to_csv(out / "gain_grid.csv", index=False)
    write_json(
        out / "tuned_gains.json",
        {
            "selection_only": ["train", "dev"],
            "grid_count": len(GAINS),
            "selected": selected,
            "tuning_trial_hash": sha256_file(out / "tuning_trials.csv"),
        },
    )
    print("Frozen gain pairs", selected, flush=True)


def selected_gains(out, trials, family):
    gains = json.loads((out / "tuned_gains.json").read_bytes())["selected"]
    return [[gains[t.profile.family if family else "all"][k] for k in ("kp", "ki")] for t in trials]


def train(out):
    trials = scenarios("demonstrations")
    weights = out / "weights"
    weights.mkdir(exist_ok=True)
    all_curves, registry = [], []
    for regime in ("mixed_AB", "family_selected"):
        if regime == "mixed_AB":
            gains = [(2.5, 12.0) if TRAIN_SEEDS.index(t.seed) % 2 == 0 else (2.0, 25.0) for t in trials]
        else:
            gains = selected_gains(out, trials, True)
        trace, features = rollout(trials, IncrementalIP(gains), collect=SYN_VARIANTS)
        use = trace["active"]
        labels = trace["delta"][use]
        sample_tick, trial_index = np.nonzero(use)
        ledger = pd.DataFrame(
            [
                {
                    "trial": i,
                    "profile": t.profile.name,
                    "target_N": t.target_n,
                    "pulse": t.pulse_sign,
                    "seed": t.seed,
                    "kp": gains[i][0],
                    "ki": gains[i][1],
                    "finished": bool(trace["stop_tick"][i] < 0),
                }
                for i, t in enumerate(trials)
            ]
        )
        ledger.to_csv(out / f"demonstrations_{regime}.csv", index=False)
        data = {name: values[use] for name, values in features.items()}
        np.savez_compressed(
            out / f"synthetic_{regime}.npz", labels=labels, tick=sample_tick, trial=trial_index, **data
        )
        for variant in SYN_VARIANTS:
            x = data[variant]
            valid = np.ones(len(x), dtype=bool)
            for seed in SEEDS:
                model = fit_action_mlp(
                    x, labels, valid, seed=seed, steps=500, batch_size=128, lr=0.0003, device="cpu"
                )
                path = weights / f"{regime}_{variant}_s{seed}.pt"
                model.save(path)
                restored = load_action_mlp(path)
                probes = np.arange(0, len(x), max(1, len(x) // 64))
                diff = float(np.max(abs(restored.predict(x[probes]) - model.predict(x[probes]))))
                if diff != 0:
                    raise ValueError("Saved synthetic feedback head differs")
                registry.append(
                    {
                        "regime": regime,
                        "fit_seed": seed,
                        "variant": variant,
                        "path": path.relative_to(out).as_posix(),
                        "sha256": sha256_file(path),
                        "n_actions": len(labels),
                        "n_train_trials": len(trials),
                        "n_stopped_training_demos": int((trace["stop_tick"] >= 0).sum()),
                        "max_reload_difference_deg": diff,
                    }
                )
                all_curves.extend(
                    {"regime": regime, "variant": variant, "fit_seed": seed, **point} for point in model.curve
                )
        print("Trained", regime, "on", len(labels), "simulated receipts", flush=True)
    pd.DataFrame(all_curves).to_csv(out / "training_curves.csv", index=False)
    write_json(out / "synthetic_weight_registry.json", registry)


def evaluate(out):
    trials = scenarios("evaluation")
    traces_dir = out / "traces"
    traces_dir.mkdir(exist_ok=True)
    histories = ROOT / "outputs/b601_algorithm_stage7/small_brain/verification.json"
    saved = json.loads(histories.read_bytes())
    historical = saved.get("legacy", saved.get("legacy_reloads", {}))
    if not historical:
        historical = next(
            v for v in saved.values() if isinstance(v, dict) and "frozen" in v and "total_s42" in v
        )
    conditions = [
        ("reference", "IP_unified", -1, IncrementalIP(selected_gains(out, trials, False)), ""),
        ("reference", "IP_family", -1, IncrementalIP(selected_gains(out, trials, True)), ""),
    ]
    for v in REAL_VARIANTS:
        path = checkpoint_path(ROOT, v, 42)
        conditions.append(("real_frozen", v, 42, LearnedPolicy(load_real_policy(ROOT, v, 42), v), str(path)))
    for key in ("frozen", "total_s42"):
        path = Path(historical[key]["path"])
        if sha256_file(path) != historical[key]["sha256"]:
            raise ValueError("Legacy checkpoint differs from validated receipt")
        conditions.append(("real_frozen", "GRU_" + key, 42, HistoricGRU(path), str(path)))
    for weight in json.loads((out / "synthetic_weight_registry.json").read_bytes()):
        path = out / weight["path"]
        if sha256_file(path) != weight["sha256"]:
            raise ValueError("Synthetic checkpoint digest differs")
        conditions.append(
            (
                weight["regime"],
                weight["variant"],
                weight["fit_seed"],
                LearnedPolicy(load_action_mlp(path), weight["variant"]),
                str(path),
            )
        )
    metrics, registry = [], []
    ledger = pd.DataFrame(
        [
            {
                "trial_index": i,
                "profile": t.profile.name,
                "family": t.profile.family,
                "profile_split": t.profile.split,
                "target_N": t.target_n,
                "pulse": t.pulse_sign,
                "seed": t.seed,
            }
            for i, t in enumerate(trials)
        ]
    )
    ledger.to_csv(out / "evaluation_trials.csv", index=False)
    for regime, variant, seed, policy, path in conditions:
        trace, _ = rollout(trials, policy)
        stem = f"{regime}_{variant}_s{seed}"
        filename = traces_dir / (stem + ".npz")
        np.savez_compressed(filename, **trace)
        metrics.extend(
            {
                "regime": regime,
                "variant": variant,
                "fit_seed": seed,
                "trial_index": i,
                **trial_metrics(t, trace, i),
            }
            for i, t in enumerate(trials)
        )
        registry.append(
            {
                "regime": regime,
                "variant": variant,
                "fit_seed": seed,
                "checkpoint": path,
                "checkpoint_sha256": sha256_file(Path(path)) if path else None,
                "trace": filename.relative_to(out).as_posix(),
                "trace_sha256": sha256_file(filename),
            }
        )
        print(stem, "complete", flush=True)
    pd.DataFrame(metrics).to_csv(out / "closed_loop_trials.csv", index=False)
    write_json(out / "evaluation_registry.json", registry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "real", "tune", "train", "evaluate", "all"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    freeze(args.out)
    stages = {"real": infer_gains, "tune": tune, "train": train, "evaluate": evaluate}
    for stage, run in stages.items():
        if args.command in (stage, "all"):
            start = time.perf_counter()
            run(args.out)
            print(stage, "elapsed seconds", round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main()
