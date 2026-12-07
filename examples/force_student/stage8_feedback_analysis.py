"""Independent trace scoring, result tables, and diagnostic plots for the fixed contact experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/b601_stage8_algorithm/closed_loop"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def summary(g):
    disturbed = g[g.pulse.ne(0)]
    eligible = disturbed[disturbed.eligible_departure]
    settling = g.settling_s.dropna()
    recovering = disturbed.recovery_after_end_s.dropna()
    return {
        "policy_trials": len(g),
        "unique_paired_conditions": g.trial_index.nunique(),
        "perturbed_trials": len(disturbed),
        "stops": int(g.early_stop.sum()),
        "unsettled": int((~g.settled_before_pulse).sum()),
        "unrecovered": int((~disturbed.recovered.astype(bool)).sum()),
        "observed_departures": len(eligible),
        "unrecovered_among_departures": int((~eligible.recovered.astype(bool)).sum()),
        "mae_planned_N": g.mae_planned_N.mean(),
        "mae_on_executed_segment_N": g.mae_observed_N.mean(),
        "peak_overshoot_mean_N": g.overshoot_N.mean(),
        "max_single_finger_N": g.peak_one_finger_N.max(),
        "band_fraction": g.band_fraction_planned.mean(),
        "settling_mean_s": settling.mean(),
        "settling_median_s": settling.median() if len(settling) else np.nan,
        "recovery_mean_s": recovering.mean(),
        "recovery_median_s": recovering.median() if len(recovering) else np.nan,
        "cumulative_abs_delta_deg": g.cumulative_abs_delta_deg.mean(),
        "sign_reversals_per_trial": g.sign_reversals.mean(),
        "saturated_action_fraction": g.saturated_actions.sum() / g.ticks_executed.sum(),
    }


def windows(mask, width):
    windows = np.lib.stride_tricks.sliding_window_view(mask, width, axis=0)
    success = windows.all(axis=-1)
    return np.where(success.any(axis=0), success.argmax(axis=0), -1)


def check_trace(trace, g, cfg, onset, end):
    assert len(g) == trace["force"].shape[1]
    v = trace["active"]
    f = trace["force"].astype(float)
    delta = trace["delta"].astype(float)
    goal = g.target_N.to_numpy()
    n = v.shape[0]
    peak = trace["raw_peak_mean"]
    stop = trace["stop_tick"] >= 0
    assert not np.any(v[1:] & ~v[:-1])
    np.testing.assert_array_equal(stop, g.early_stop)
    np.testing.assert_array_equal(v.sum(0), g.ticks_executed)
    np.testing.assert_array_equal(v.sum(0), np.where(stop, trace["stop_tick"] + 1, n))
    error = np.abs(f - goal[None, :])
    band = (error <= cfg["band_n"]) & v
    on = round(onset * 50) - 1
    off = round(end * 50) - 1
    pre = windows(band[:on], cfg["sustain_ticks"])
    recovered = windows(band[off:], cfg["sustain_ticks"])
    depart = (~band[on:off] & v[on:off]).any(0)
    pulse = g.pulse.to_numpy() != 0
    ok = pulse & (pre >= 0) & (recovered >= 0) & ~stop
    vals = {
        "mae_planned_N": (np.where(v, error, cfg["finger_limit_n"])).mean(0),
        "mae_observed_N": np.where(v, error, 0).sum(0) / v.sum(0),
        "band_fraction_planned": band.mean(0),
        "overshoot_N": np.maximum(0, np.where(v, peak, -np.inf).max(0) - goal),
        "peak_one_finger_N": np.where(v, trace["raw_peak_finger"], -np.inf).max(0),
        "cumulative_abs_delta_deg": np.where(v, abs(delta), 0).sum(0),
        "saturated_actions": np.sum(v & trace["clipped"], axis=0),
        "settling_s": np.where(pre >= 0, (pre + 1) * 0.02, np.nan),
        "recovery_after_end_s": np.where(ok, recovered * 0.02, np.nan),
    }
    maxima = {}
    for key, data in vals.items():
        stored = g[key].to_numpy()
        np.testing.assert_array_equal(np.isnan(data), np.isnan(stored))
        diff = abs(data - stored)
        maxima[key] = float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0
        if not np.allclose(data, stored, atol=2e-4, rtol=1e-7, equal_nan=True):
            raise ValueError(f"Mismatch in {key}")
    np.testing.assert_array_equal(g.eligible_departure, pulse & (pre >= 0) & depart)
    np.testing.assert_array_equal(g.recovered[pulse].astype(bool), ok[pulse])
    np.testing.assert_array_equal(g.settled_before_pulse, pre >= 0)
    np.testing.assert_array_equal(g.departed_during_pulse, pulse & depart)
    for i in range(len(g)):
        active = delta[:, i][v[:, i] & (abs(delta[:, i]) > 0.02)]
        assert np.count_nonzero(active[1:] * active[:-1] < 0) == g.sign_reversals.iat[i]
    # Extra sensitivity after the initial analysis: was the force already stable immediately
    # before the injected event, and did it remain in band for the last 0.2 s of the run?
    at_onset = band[on - cfg["sustain_ticks"] : on].all(0)
    strict = pulse & at_onset & depart
    return maxima, pd.DataFrame(
        {
            "trial_index": g.trial_index.to_numpy(),
            "stable_immediately_before_pulse": at_onset,
            "confirmed_departure_from_stable": strict,
            "subsequent_return": ok & strict,
            "stable_last_200ms": band[-cfg["sustain_ticks"] :].all(0),
        }
    )


def verify(out):
    cfg = json.loads((out / "protocol.json").read_bytes())["plant"]
    profiles = out / "profile_reference"
    all_trials = pd.read_csv(out / "closed_loop_trials.csv")
    registry = json.loads((out / "evaluation_registry.json").read_bytes())
    raw_rows = []
    largest = {}
    checks = 0
    for model in registry:
        r, v, s = model["regime"], model["variant"], model["fit_seed"]
        t = all_trials[
            (all_trials.regime == r) & (all_trials.variant == v) & (all_trials.fit_seed == s)
        ].sort_values("trial_index")
        assert len(t) == 216 and list(t.trial_index) == list(range(216))
        path = out / model["trace"]
        assert digest(path) == model["trace_sha256"]
        if model["checkpoint"]:
            assert digest(Path(model["checkpoint"])) == model["checkpoint_sha256"]
        with np.load(path, allow_pickle=False) as trace:
            local, supp = check_trace(trace, t, cfg, cfg["pulse_start_s"], cfg["pulse_end_s"])
        raw_rows.append(supp.assign(regime=r, variant=v, fit_seed=s))
        checks += len(t)
        for key, val in local.items():
            largest[key] = max(largest.get(key, 0.0), val)
    extra = pd.read_csv(profiles / "original_grid_trials.csv")
    with np.load(profiles / "IP_profile_original_grid.npz", allow_pickle=False) as tr:
        local, supp = check_trace(tr, extra, cfg, cfg["pulse_start_s"], cfg["pulse_end_s"])
    checks += len(extra)
    raw_rows.append(supp.assign(regime="reference", variant="IP_profile", fit_seed=-1))
    known = pd.read_csv(profiles / "new_known_profile_trials.csv")
    for (variant, amplitude), g in known.groupby(["variant", "amplitude_deg"]):
        g = g.sort_values("trial_index")
        with np.load(profiles / f"{variant}_shift{int(amplitude)}.npz", allow_pickle=False) as tr:
            local, _ = check_trace(tr, g, cfg, g.onset_s.iat[0], g.end_s.iat[0])
        checks += len(g)
    pd.concat(raw_rows).to_csv(out / "strict_recovery_sensitivity.csv", index=False)
    # Read saved synthetic train inputs, independently check active feature permissions and label hashes.
    demo = []
    for regime in ("mixed_AB", "family_selected"):
        ledger = pd.read_csv(out / f"demonstrations_{regime}.csv")
        assert set(ledger.target_N) == {3.0, 5.0} and ledger.profile.str.startswith("train_").all()
        with np.load(out / f"synthetic_{regime}.npz", allow_pickle=False) as archive:
            a, b, c, d = [archive[v] for v in ("S0", "S1", "S2", "S4")]
            y = archive["labels"]
            n = len(y)
            assert np.all(a[:, 10:] == 0) and np.all(b[:, 12:] == 0) and np.all(c[:, 15:] == 0)
            np.testing.assert_array_equal(a[:, :10], d[:, :10])
            np.testing.assert_array_equal(c[:, :12], d[:, :12])
            np.testing.assert_array_equal(c[:, 12:15], d[:, 68:71])
            assert len(np.unique(np.stack((archive["trial"], archive["tick"]), axis=1), axis=0)) == n
            demo.append(
                {
                    "regime": regime,
                    "source": "simulated",
                    "trials": len(ledger),
                    "actions": n,
                    "target_values_N": [3, 5],
                    "known_training_profiles": sorted(ledger.profile.unique()),
                    "actual_measurement_teacher_mae_N": float(abs(b[:, 10:12].mean(1) - b[:, 0]).mean()),
                    "mean_abs_teacher_delta_deg": float(abs(y).mean()),
                    "dataset_sha256": digest(out / f"synthetic_{regime}.npz"),
                }
            )
    pred = pd.read_parquet(out / "real_feedback_predictions.parquet")
    old = pd.read_csv(
        Path("C:/Users/BEAR/work/force-vla/runs/b601-algorithm-round2-20261201/gru/windows.csv")
    )
    pred["short_uid"] = pred.run_uid.str[:8]
    joined = pred.merge(
        old.loc[old.source.eq("dev"), ["run", "tick", "trend", "dt", "error"]],
        left_on=["short_uid", "tick_id"],
        right_on=["run", "tick"],
        validate="one_to_one",
    )
    basis = np.column_stack((-joined.trend, joined.dt * joined.error * np.asarray(joined.error.abs() > 0.03)))
    train = joined.split == "train"
    beta = np.linalg.lstsq(basis[train], joined.loc[train, "truth"], rcond=None)[0]
    receipt = json.loads((out / "real_gain_fit.json").read_bytes())
    np.testing.assert_allclose(beta, [receipt["kp"], receipt["ki"]], atol=1e-12, rtol=0)
    assert len(joined) == 2735
    file = out / "validation.json"
    file.write_text(
        json.dumps(
            {
                "validated_model_instances_main": len(registry),
                "paired_main_cases": 216,
                "verified_physical_trajectories_with_reference_addendum": checks,
                "main_trace_metrics_max_abs_difference": largest,
                "paired_cpu_common_noise": "fixed clock and seed-indexed independent sensor innovations, same potential noise stream for every controller",
                "real_raw_formula_kp_ki": beta.tolist(),
                "real_train_rows": int(train.sum()),
                "real_development_rows": int((~train).sum()),
                "all_recorded_source_prediction_max_difference_deg": float(
                    abs(basis @ beta - joined.train_fitted_IP).max()
                ),
                "synthetic_demonstrations": demo,
                "engineering_boundary": "No real device, transfer or holding test.",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    print(file, checks)


def tables(out):
    d = pd.read_csv(out / "closed_loop_trials.csv")
    e = pd.read_csv(out / "profile_reference/original_grid_trials.csv").assign(
        regime="reference", fit_seed=-1
    )
    d = pd.concat((d, e), ignore_index=True)
    rows = []
    for level, keys in (
        ("overall", []),
        ("joint_holdout", ["contact_set", "force_set"]),
        ("profile_goal", ["profile", "target_N"]),
        ("family_pulse", ["contact_set", "force_set", "family", "pulse"]),
    ):
        by = ["regime", "variant", *keys]
        for _, g in d.groupby(by, sort=False):
            rows.append({"level": level, **g[by].iloc[0].to_dict(), **summary(g)})
    pd.DataFrame(rows).to_csv(out / "closed_loop_summary.csv", index=False)
    hold = d[(d.contact_set == "novel") & (d.force_set == "novel")]
    per_seed = []
    for _, g in hold.groupby(["regime", "variant", "fit_seed"]):
        per_seed.append({**g[["regime", "variant", "fit_seed"]].iloc[0].to_dict(), **summary(g)})
    pd.DataFrame(per_seed).to_csv(out / "simultaneous_holdout_by_seed.csv", index=False)
    pairs = []
    a = hold[hold.regime.eq("mixed_AB")].set_index(["variant", "fit_seed", "trial_index"])
    b = hold[hold.regime.eq("family_selected")].set_index(a.index.names)
    for model in ("S0", "S1", "S2", "S4"):
        better = (a.loc[model].mae_planned_N - b.loc[model].mae_planned_N).sort_index()
        pairs.append(
            {
                "variant": model,
                "policy_trial_pairs": len(better),
                "independent_case_indices": better.index.get_level_values("trial_index").nunique(),
                "preferred_lower_MAE": int((better > 0).sum()),
                "preferred_higher_MAE": int((better < 0).sum()),
                "mean_decrease_N": better.mean(),
                "median_decrease_N": better.median(),
                "min_seed_mean_decrease_N": better.groupby(level="fit_seed").mean().min(),
                "max_seed_mean_decrease_N": better.groupby(level="fit_seed").mean().max(),
            }
        )
    pd.DataFrame(pairs).to_csv(out / "supervision_paired.csv", index=False)
    known = pd.read_csv(out / "profile_reference/new_known_profile_trials.csv")
    known.groupby(["variant", "profile"])[
        [
            "mae_planned_N",
            "overshoot_N",
            "band_fraction_planned",
            "settling_s",
            "recovery_after_end_s",
            "early_stop",
            "sign_reversals",
            "cumulative_abs_delta_deg",
        ]
    ].mean().to_csv(out / "profile_reference/known_profile_scores.csv")


def plot(out):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    registry = pd.DataFrame(json.loads((out / "evaluation_registry.json").read_bytes()))
    cases = pd.read_csv(out / "evaluation_trials.csv")
    t = np.arange(1, 251) / 50
    lineups = [
        ("reference", "IP_unified", -1, "Tuned uniform I-P", "#131e2b"),
        ("reference", "IP_family", -1, "Family I-P", "#467184"),
        ("family_selected", "S0", 42, "Selected teacher, no tactile", "#a3a6ac"),
        ("mixed_AB", "S2", 42, "Mixed teacher, 20 ms", "#bd6f48"),
        ("family_selected", "S2", 42, "Selected teacher, 20 ms", "#14665a"),
        ("family_selected", "S4", 42, "Selected teacher, two scales", "#5a42a0"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.7), sharex=True, sharey=True, constrained_layout=True)
    for ax, (profile, goal, pulse) in zip(
        axes.flat,
        [("test_soft1", 3.5, 1), ("test_firm1", 3.5, 1), ("test_soft1", 6.0, -1), ("test_firm1", 6.0, -1)],
        strict=True,
    ):
        ix = cases[
            (cases.profile == profile)
            & (cases.target_N == goal)
            & (cases.seed == 1103)
            & (cases.pulse == pulse)
        ].trial_index.iat[0]
        ax.axvspan(2, 2.8, color="#d7e1ed", alpha=0.7)
        ax.axhspan(goal - 0.35, goal + 0.35, color="#bbcbbb", alpha=0.28)
        ax.axhline(goal, lw=0.8, ls="--", color="#536350")
        for reg, v, s, label, color in lineups:
            row = registry[
                (registry.regime == reg) & (registry.variant == v) & (registry.fit_seed == s)
            ].iloc[0]
            with np.load(out / row.trace, allow_pickle=False) as z:
                active = z["active"][:, ix]
                ax.plot(t[active], z["force"][:, ix][active], lw=1.5, color=color, label=label)
        ax.set_title(
            f"{profile.replace('test_', '')}  |  {goal:g} N  |  "
            + ("unloading pulse" if pulse > 0 else "compression pulse"),
            fontsize=10,
        )
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Simulated time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("True mean finger force (N)")
    axes[0, 0].legend(fontsize=7, ncol=2, loc="upper right", frameon=False)
    fig.savefig(out / "closed_loop_examples.png", dpi=180)
    fig.savefig(out / "closed_loop_examples.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True, constrained_layout=True)
    for ax, profile in zip(axes, ["test_soft1", "test_firm1"], strict=True):
        ix = cases[
            (cases.profile == profile) & (cases.target_N == 6.0) & (cases.seed == 1103) & (cases.pulse == -1)
        ].trial_index.iat[0]
        ax.axvspan(2, 2.8, color="#d7e1ed", alpha=0.7)
        ax.axhspan(5.65, 6.35, color="#bbcbbb", alpha=0.28)
        ax.axhline(6.0, lw=0.8, ls="--", color="#536350")
        for v, label, color in [
            ("S1", "Current force", "#28796c"),
            ("S2", "20 ms trend", "#bc6a41"),
            ("S4", "Two scales", "#7353a4"),
            ("S5", "100 ms B2", "#4a7eab"),
            ("GRU_frozen", "Nov 17 GRU", "#172533"),
        ]:
            row = registry[(registry.regime == "real_frozen") & (registry.variant == v)].iloc[0]
            with np.load(out / row.trace, allow_pickle=False) as z:
                active = z["active"][:, ix]
                ax.plot(t[active], z["force"][:, ix][active], label=label, color=color, lw=1.45)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set(
            xlabel="Simulated time (s)", title=f"Frozen real-data policies | {profile.replace('test_', '')}"
        )
    axes[0].set_ylabel("True mean finger force (N)")
    axes[0].legend(fontsize=7, ncol=2, frameon=False)
    fig.savefig(out / "real_frozen_examples.png", dpi=180)
    plt.close(fig)
    curves = pd.read_csv(out / "training_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, constrained_layout=True)
    for ax, (reg, g) in zip(axes, curves.groupby("regime"), strict=True):
        for v, b in g.groupby("variant"):
            cells = b.groupby("step").loss.agg(["median", "min", "max"])
            ax.plot(cells.index, cells["median"], label=v)
            ax.fill_between(cells.index, cells["min"], cells["max"], alpha=0.13)
        ax.set(title=reg.replace("_", " "), xlabel="Optimizer updates", yscale="log")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Training batch Smooth L1")
    fig.savefig(out / "synthetic_training_curves.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "tables", "plot"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    {"verify": verify, "tables": tables, "plot": plot}[args.action](args.out)
