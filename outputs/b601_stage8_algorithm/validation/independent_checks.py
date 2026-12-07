"""Recompute stage-eight claims from submitted actions, simulated force traces and source-text spans."""

import hashlib
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]


def digest(path):
    """Hash an artifact without loading it in memory."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def multiscale():
    """Compare per-recording action scores with the original stage-seven targets."""
    p = OUT / "multiscale"
    d = pd.read_parquet(p / "predictions.parquet")
    old = pd.read_parquet(ROOT / "outputs/b601_algorithm_stage7/small_brain/predictions.parquet")
    source = d.merge(
        old[["run_uid", "tick_id", "delta_close_deg"]], on=["run_uid", "tick_id"], validate="one_to_one"
    )
    assert len(source) == 2735 and np.array_equal(source.delta_close_deg_x, source.delta_close_deg_y)
    recorded = pd.read_csv(p / "run_scores.csv").set_index(["run_uid", "model", "seed"])
    max_diff, cases = 0.0, 0
    for uid, s in d.groupby("run_uid"):
        truth = s.delta_close_deg.to_numpy()
        truth_d = np.where(abs(truth) > 0.02, np.sign(truth), 0)
        for v in ("S0", "S1", "S2", "S3", "SLOW", "S4", "S5"):
            for seed in (42, 43, 44):
                pred = s[f"{v}_s{seed}"].to_numpy()
                sign = np.where(abs(pred) > 0.02, np.sign(pred), 0)
                error = abs(pred.astype(float) - truth)
                phase = [
                    np.mean(error[s.stage.eq(k)]) for k in ("loading", "stable_hold") if s.stage.eq(k).any()
                ]
                ref = recorded.loc[(uid, v, seed)]
                diff = np.max(
                    abs(
                        np.array(
                            [
                                error.mean(),
                                np.mean(phase),
                                (sign == truth_d).mean(),
                                (sign * truth_d < 0).sum(),
                            ]
                        )
                        - ref[
                            ["mae_deg", "equal_phase_mae_deg", "direction_accuracy", "opposite_active"]
                        ].to_numpy(float)
                    )
                )
                max_diff = max(max_diff, float(diff))
                cases += 1
    assert max_diff < 1e-6
    return {"source_labels": len(d), "independent_run_models": cases, "max_metric_difference": max_diff}


def trial_metrics(path, ledger, reported, cfg):
    """Recompute tracking, overshoot and disturbance recovery from a plant trace."""
    with np.load(path, allow_pickle=False) as t:
        truth = t["force"].astype(float)
        active = t["active"]
        target = ledger.target_N.to_numpy()
        err = abs(truth - target)
        hdr = cfg["plant"]
        horizon = hdr["ticks"]
        stop = t["stop_tick"] >= 0
        mae = (np.where(active, err, hdr["finger_limit_n"])).mean(0)
        band = active & (err <= hdr["band_n"])
        peak = np.maximum(0, np.where(active, t["raw_peak_mean"], -np.inf).max(0) - target)
        assert np.array_equal(reported.early_stop.to_numpy(), stop)
        measured = [mae, band.mean(0), peak]
        stored = [reported.mae_planned_N, reported.band_fraction_planned, reported.overshoot_N]
        maxdiff = max(float(np.max(abs(a - np.asarray(b)))) for a, b in zip(measured, stored, strict=True))
        assert truth.shape == (horizon, len(ledger)) and maxdiff < 2e-5
        sample = np.arange(1, horizon + 1)
        begin, end = (round(hdr[k] * cfg["control_hz"]) for k in ("pulse_start_s", "pulse_end_s"))
        sustain = hdr["sustain_ticks"]
        pre = np.lib.stride_tricks.sliding_window_view(band[sample < begin], sustain, axis=0).all(-1).any(0)
        post = np.lib.stride_tricks.sliding_window_view(band[sample >= end], sustain, axis=0).all(-1)
        disturbed = ledger.pulse.to_numpy() != 0
        returns = disturbed & pre & post.any(0) & ~stop
        assert np.array_equal(reported.loc[disturbed, "recovered"].astype(bool), returns[disturbed])
        if returns.any():
            np.testing.assert_allclose(
                reported.loc[returns, "recovery_after_end_s"], post[:, returns].argmax(0) / cfg["control_hz"]
            )
        return maxdiff


def closed_loop():
    """Audit held-out identities, controller selection and per-trial plant metrics."""
    p = OUT / "closed_loop"
    controls = pd.read_csv(p / "tuning_trials.csv")
    ledger = pd.read_csv(p / "evaluation_trials.csv").sort_values("trial_index")
    final = pd.read_csv(p / "closed_loop_trials.csv")
    cfg = json.loads((p / "protocol.json").read_bytes())
    registry = json.loads((p / "evaluation_registry.json").read_bytes())
    gains = json.loads((p / "tuned_gains.json").read_bytes())["selected"]
    profiles = json.loads((p / "profile_reference/selected.json").read_bytes())["selected"]
    synthetic = pd.read_csv(p / "demonstrations_family_selected.csv")
    held = ledger[ledger.profile_split.eq("test")]
    assert not (set(controls.profile) & set(held.profile)) and not (
        set(synthetic.profile) & set(held.profile)
    )
    assert set(synthetic.target_N) == {3.0, 5.0} and not ({3.5, 6.0} & set(controls.target_N))
    assert set(controls.trial_seed).isdisjoint(ledger.seed) and set(synthetic.seed).isdisjoint(ledger.seed)
    pairs = controls.groupby(["kp", "ki"]).size()
    assert len(pairs) == 64 and set(pairs) == {60}
    for name, winner in {**gains, **profiles}.items():
        c = controls if name == "all" else controls[controls.family.eq(name) | controls.profile.eq(name)]
        ranking = []
        for (kp, ki), g in c.groupby(["kp", "ki"]):
            penalized = (
                g.mae_planned_N.mean()
                + 0.002 * g.cumulative_abs_delta_deg.mean()
                + 0.035 * g.overshoot_N.mean()
            )
            ranking.append(
                (
                    int(g.early_stop.sum()),
                    int((~g.settled_before_pulse).sum()),
                    int((~g.loc[g.pulse.ne(0), "recovered"].astype(bool)).sum()),
                    penalized,
                    kp,
                    ki,
                )
            )
        assert min(ranking)[-2:] == (winner["kp"], winner["ki"])
    maxima = []
    for src in registry:
        path = p / src["trace"]
        assert digest(path) == src["trace_sha256"]
        subset = final[
            (final.regime == src["regime"])
            & (final.variant == src["variant"])
            & (final.fit_seed == src["fit_seed"])
        ].sort_values("trial_index")
        assert np.array_equal(subset.trial_index, ledger.trial_index)
        maxima.append(trial_metrics(path, ledger, subset, cfg))
    pr = p / "profile_reference"
    added = pd.read_csv(pr / "original_grid_trials.csv").sort_values("trial_index")
    maxima.append(trial_metrics(pr / "IP_profile_original_grid.npz", ledger, added, cfg))
    selected = final[(final.contact_set == "novel") & (final.force_set == "novel")]
    comps = (
        selected.groupby(["regime", "variant"])
        .agg(
            n_rows=("trial_index", "size"),
            distinct_setups=("trial_index", "nunique"),
            mae_N=("mae_planned_N", "mean"),
            in_band=("band_fraction_planned", "mean"),
            action_travel_deg=("cumulative_abs_delta_deg", "mean"),
            reversals=("sign_reversals", "mean"),
        )
        .reset_index()
    )
    return {
        "original_policy_instances": len(registry),
        "original_paired_trials": len(final),
        "extra_profile_reference_original_grid": len(added),
        "max_score_diff_N": max(maxima),
        "gain_calibration_rows": len(controls),
        "independently_matched_gain_winners": len(gains) + len(profiles),
        "primary_holdout_distinct_setups": selected.trial_index.nunique(),
        "holdout_results": comps.to_dict("records"),
    }


UNIT_FACTORS = {
    "n": Decimal(1),
    "newton": Decimal(1),
    "newtons": Decimal(1),
    "mn": Decimal(".001"),
    "millinewton": Decimal(".001"),
    "millinewtons": Decimal(".001"),
    "cn": Decimal(".01"),
    "centinewton": Decimal(".01"),
    "centinewtons": Decimal(".01"),
    "kn": Decimal("1000"),
}


def semantic():
    """Recover selected numerals from raw instructions and audit the blinded questions."""
    folder = OUT / "semantics"
    cases = json.loads((folder / "frozen_cases.json").read_bytes())
    all_cases = {r["case_id"]: r for pages in cases.values() for r in pages}
    rows = pd.read_parquet(folder / "language_predictions.parquet")
    result = {}
    for method, g in rows[rows.split.eq("novel") & rows.context.eq("ready")].groupby("method"):
        known = g.gold_slot.notna() & g.gold_force_N.notna()
        correct = (g.slot == g.gold_slot) & known
        item = {
            "queries": len(g),
            "known": int(known.sum()),
            "correct_spans": int(correct.sum()),
            "exact_value": int((known & np.isclose(g.gold_force_N, g.pred_force_N, rtol=0, atol=1e-6)).sum()),
        }
        if method in ("L0", "L2"):
            checked = 0
            for r in g[g.raw_span_text.notna()].itertuples(index=False):
                text = all_cases[r.case_id]["text"]
                assert text[int(r.span_start) : int(r.span_end)] == r.raw_span_text
                raw = Decimal(text[int(r.span_start) : int(r.number_end)].strip())
                unit = text[int(r.number_end) : int(r.span_end)].strip().lower()
                assert raw * UNIT_FACTORS[unit] == Decimal(r.normalized_decimal_N)
                checked += 1
            item["independently_exact_copies"] = checked
        result[method] = item
    blind_path = OUT / "validation/blind_language_prompts.json"
    blind = json.loads(blind_path.read_bytes())["prompts"]
    if digest(blind_path) != "3196f68459b8b6d284a39a7472b8c2f765117a2f41c09b0a8fa6f5c7355c1127":
        raise ValueError("The independently authored probes changed after freeze")
    for trial in blind:
        for slot in trial["slots"]:
            lo, hi = slot["number_span"]
            assert trial["instruction"][lo:hi] == slot["number_text"]
            assert Decimal(slot["number_text"]) * UNIT_FACTORS[slot["unit_text"].lower()] == Decimal(
                str(slot["force_N"])
            )
    predictions = pd.read_csv(folder / "independent/bindings.csv")
    summary = pd.read_csv(folder / "independent/summary.csv").set_index("method")
    raw_blind = {}
    for method, g in predictions.groupby("method"):
        known = g.gold_force_N.notna()
        correct = (g.gold_number_span == g.predicted_number_span) & known
        abstain = g.predicted_N.isna() & ~known
        vals = {
            "known": int(known.sum()),
            "absent_or_ambiguous": int((~known).sum()),
            "right_span": int(correct.sum()) if method != "L1" else None,
            "no_value_returned_on_absent": int(abstain.sum()),
        }
        if method != "L1":
            assert vals["right_span"] == summary.loc[method, "exact_source_spans"]
        assert (
            vals["known"] == summary.loc[method, "known_bindings"]
            and vals["no_value_returned_on_absent"] == summary.loc[method, "no_target_abstentions"]
        )
        raw_blind[method] = vals
    return {
        "split_sizes": {k: len(v) for k, v in cases.items()},
        "novel_symbolic": result,
        "blind": raw_blind,
    }


def slow_brain():
    """Recount release predictions against the independently annotated video intervals."""
    folder = OUT / "fusion"
    annotations = pd.read_csv(
        Path.home() / "work/force-vla/runs/pi0-b601-history-learning-20261201/annotations.csv"
    )
    p = pd.read_parquet(folder / "predictions.parquet").query("split=='dev'")
    events = pd.read_csv(folder / "events.csv")
    checks = []
    for uid, g in p.groupby("run_uid"):
        a = annotations[annotations.run_uid.eq(uid)].iloc[0]
        air = g.frame_index.between(a.air_start, a.air_stop_exclusive - 1)
        supported = g.frame_index.between(a.stable_start, a.stable_stop_exclusive - 1)
        for v in ("H0", "H1", "H2", "H3"):
            for seed in (42, 43, 44):
                prob = g[f"{v}_{seed}_support_release"]
                ref = events[(events.run_uid == uid) & (events.variant == v) & (events.seed == seed)].iloc[0]
                assert (
                    air.sum(),
                    supported.sum(),
                    (prob[air] >= 0.5).sum(),
                    (prob[supported] >= 0.5).sum(),
                ) == (ref.air_n, ref.support_n, ref.air_false_release, ref.support_correct_release)
                checks.append((int(air.sum()), int(supported.sum()), int((prob[supported] >= 0.5).sum())))
    return {
        "dev_run_variant_seed_comparisons": len(checks),
        "distinct_dev_source_frames": len(p),
        "verified_support_frame_counts_per_grasp": sorted({s for _, s, _ in checks}),
        "max_correct_support_frames_per_model_and_grasp": max(correct for _, _, correct in checks),
    }


if __name__ == "__main__":
    result = {"A1": multiscale(), "A2": closed_loop(), "A3": semantic(), "A5": slow_brain()}
    (OUT / "validation/independent_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Independent raw-data checks passed:", ", ".join(result))
