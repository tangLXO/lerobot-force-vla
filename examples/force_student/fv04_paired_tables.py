"""Checked trial ledgers, paired contact contrasts and phase budgets for the FV04 supplement."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_bench import revision, save_json
from fv04_panel import ARMS, CLASSIC, MLPS, check, emit, read

from lerobot.force_student.pilot_data import sha256_file

METHODS = [*CLASSIC, *MLPS]
LOSS = [
    "build_low_ms",
    "build_high_ms",
    "reload_low_ms",
    "reload_high_ms",
    "recover_low_ms",
    "recover_high_ms",
    "hold_out_ms",
    "missing_ms",
]
PAIRS = (
    [(m, "T") for m in METHODS[1:]]
    + [
        ("DS", "SimS"),
        ("DH", "SimH"),
        ("DH", "DS"),
        ("SimH", "SimS"),
        ("DD", "DS"),
        ("DD", "SimS"),
        ("DD", "SimH"),
        ("DD", "DH"),
    ]
    + [(m, b) for m in MLPS for b in ("F", "A")]
)
COUNTS = [
    "complete",
    "passed",
    "window_pass",
    "stops",
    "low_pair",
    "above_six",
    "built",
    "any_settled",
    "steady_end",
    "triggered",
    "event_scored",
    "pre_stable",
    "reload",
    "post_pre_stable",
    "post_not_stable",
    "no_exit",
    "exit_censored",
    "eligible",
    "reconfirmed",
    "relapsed",
    "recovered",
    "clips",
    "decisions",
    "changed",
]
MEANS = [
    "band",
    "band_ms",
    "coverage",
    "mae_N",
    "observed_N",
    "overshoot_N",
    "peak_over_N",
    "terminal_mae_N",
    "terminal_plan_N",
    "terminal_bias_N",
    "initial_N",
    "pre_plan_N",
    "after_plan_N",
    "travel_deg",
    "plant_travel_deg",
    "reversals",
    "variation_deg",
    "max_drop20_N",
    *LOSS,
]
TIMES = ["first_entry_s", "confirm_ms", "trigger_ms", "reload_ms", "recovery_ms"]


def summary(data, keys):
    g = data.groupby(keys, observed=True, sort=True)
    z = pd.concat(
        [
            g.size().rename("n"),
            g.id.nunique().rename("scenarios"),
            g.contact.nunique().rename("profiles"),
            g[COUNTS].sum(),
            g[MEANS].mean(),
            g[TIMES].median(),
            g[["peak_N", "left_peak_N", "right_peak_N"]].max(),
            g[["terminal_mae_N", "observed_N", "confirm_ms", "reload_ms", "recovery_ms"]]
            .count()
            .add_suffix("_n"),
        ],
        axis=1,
    )
    z["fail"] = z.n - z.window_pass
    z["pass_rate"] = z.window_pass / z.n
    z["recovery_rate"] = z.recovered / z.eligible.replace(0, np.nan)
    z["reload_rate"] = z.reload / z.triggered.replace(0, np.nan)
    return z.reset_index()


def five_summary(old):
    g = old.groupby(["arm", "fit", "pulse"])
    counts = [
        "completed",
        "protection",
        "build_ok",
        "pre_stable",
        "departed",
        "eligible_departure",
        "confirmed_return",
        "recovered",
        "relapsed_after_return",
        "end_stable",
    ]
    means = [
        "mae_planned_penalized_N",
        "mae_observed_N",
        "in_band_fraction_planned",
        "hold_planned_N",
        "max_overshoot_N",
        "command_travel_deg",
        "command_reversals",
    ]
    return pd.concat(
        [
            g.size().rename("n"),
            g[counts].sum(),
            g[means].mean(),
            g[["build_confirm_s", "return_confirm_after_end_s"]].median(),
            g[["peak_left_N", "peak_right_N"]].max(),
        ],
        axis=1,
    ).reset_index()


def load(root):
    path = root / "expanded"
    index = read(path / "index.json")
    protocol = read(path / "protocol.json")
    check(
        index["protocol"] == sha256_file(path / "protocol.json")
        and index["code"] == protocol["code"]
        and sha256_file(path / "layout.parquet") == protocol["layout"],
        "changed protocol",
    )
    layout = pd.read_parquet(path / "layout.parquet")
    frames = []
    for rec in index["receipts"]:
        file = path / (rec["file"] + ".parquet")
        check(sha256_file(file) == rec["parquet"], rec["file"])
        frames.append(pd.read_parquet(file))
    panels = {}
    for batch, n in (("main", 23040), ("anchor", 1296), ("age", 96), ("original", 96), ("legacy", 720)):
        data = pd.concat([df for df in frames if df.batch.iat[0] == batch], ignore_index=True)
        g = data.groupby(["arm", "fit"])
        check(set(g.groups) == set(ARMS) and g.size().eq(n).all() and g.id.nunique().eq(n).all(), batch)
        if batch in ("main", "anchor"):
            meta = layout[layout.batch == batch].drop(
                columns=["batch", "name", "goal_N", "pulse", "shard", "gap", "surface"]
            )
            data = data.merge(meta, on=["id", "noise_seed"], validate="many_to_one", how="left")
            check(data.stage.notna().all(), "missing conditions")
            data["speed"] = np.where(data.servo_s < 0.125, "fast", "slow")
            data["delay"] = np.where(data.delay_samples >= 6, "long", "short")
            data["relax"] = np.where(data.relaxation_fraction >= 0.125, "large", "small")
            data["force_set"] = np.select(
                [data.goal_N == 3, data.goal_N == 2], ["both", "D_only"], "interpolation"
            )
        if batch != "legacy":
            # The CSV archive has two renderings of 50 microseconds, separated by 1e-16 ms.
            # Pair in the integer nanoseconds of the controller clock, without coarsening a single tick.
            ns = data.position_age_ms * 1_000_000
            check((ns - ns.round()).abs().max() < 1e-6, "non-integral age")
            data["position_age_ns"] = ns.round().astype("int64")
            paired = data.groupby("id")
            for key in (
                "contact",
                "noise_seed",
                "goal_N",
                "gap",
                "surface",
                "position_age_ns",
                "first_decision_ms",
            ):
                check(paired[key].nunique().eq(1).all(), key)
            for key in ("first_feedback_N", "reset_force_N", "reset_delta"):
                check((paired[key].max() - paired[key].min()).abs().max() < 1e-9, key)
            check((data.window_pass == data.field_band_pass).all(), "pass mismatch")
            post = data.stage == "post"
            check(
                data.loc[post, ["post_not_stable", "no_exit", "exit_censored", "eligible"]]
                .sum(axis=1)
                .eq(1)
                .all(),
                "post denominator",
            )
            data["clean"] = data.complete & data.steady_end
        panels[batch] = data
    return panels


def by_contact(main):
    keys = ["stage", "arm", "fit", "contact"]
    measures = [
        "window_pass",
        "band",
        "mae_N",
        "complete",
        "observed_N",
        "terminal_plan_N",
        "overshoot_N",
        "recovered",
        "steady_end",
        "travel_deg",
        "low_pair",
        "reversals",
        *LOSS,
    ]
    return main.groupby(keys, observed=True)[measures].mean().reset_index()


def contrasts(main):
    # The independent draw is the contact. Pool correlated starts first; use the same resample on both arms.
    per = by_contact(main)
    metrics = [
        "window_pass",
        "band",
        "mae_N",
        "complete",
        "terminal_plan_N",
        "overshoot_N",
        "steady_end",
        "travel_deg",
        "low_pair",
        "reversals",
        *LOSS,
    ]
    weights = np.random.default_rng(2026121605).multinomial(48, np.ones(48) / 48, size=5000) / 48
    answer = []
    for version in ("s42", "mean5"):
        chosen = per if version == "mean5" else per[per.fit.isin([0, 42])]
        contacts = chosen.groupby(["stage", "arm", "contact"])[metrics].mean().reset_index()
        balanced = contacts.groupby(["arm", "contact"])[metrics].mean().reset_index().assign(stage="balanced")
        for stage, d in pd.concat([contacts, balanced]).groupby("stage"):
            values = {k: v.sort_values("contact")[metrics].to_numpy() for k, v in d.groupby("arm")}
            for m, b in PAIRS:
                diff = values[m] - values[b]
                ci = np.quantile(weights @ diff, [0.025, 0.975], axis=0)
                for j, metric in enumerate(metrics):
                    answer.append(
                        [
                            version,
                            stage,
                            m,
                            b,
                            metric,
                            diff[:, j].mean(),
                            *ci[:, j],
                            (diff[:, j] > 1e-12).sum(),
                            (diff[:, j] < -1e-12).sum(),
                        ]
                    )
    return pd.DataFrame(
        answer,
        columns=[
            "version",
            "stage",
            "arm",
            "reference",
            "measure",
            "difference",
            "p025",
            "p975",
            "positive_profiles",
            "negative_profiles",
        ],
    )


def common_recovery(main):
    data = main[main.stage == "post"]
    good = data.groupby("id").eligible.all()
    shared = data[data.id.isin(good[good].index)]
    check(len(shared) > 0, "no shared disturbed cases")
    out = summary(shared, ["arm", "fit"])
    out["event"] = "all"
    return pd.concat([out, summary(shared, ["arm", "fit", "event"])], ignore_index=True)


def granular(data):
    groups = []
    for keys in (
        ["event"],
        ["stage", "goal_N"],
        ["stage", "force_set"],
        ["stage", "family"],
        ["stage", "speed"],
        ["stage", "delay"],
        ["stage", "damping"],
        ["stage", "relax"],
        ["stage", "position_age_ms"],
        ["stage", "family", "speed"],
        ["event", "family", "speed"],
        ["stage", "family", "position_age_ms"],
    ):
        table = summary(data, [*keys, "arm"])
        table["grouping"] = "+".join(keys)
        groups.append(table)
    return pd.concat(groups, ignore_index=True)


def balanced_scores(data):
    z = data.groupby(["arm", "fit", "stage"])[
        [
            "window_pass",
            "complete",
            "band",
            "mae_N",
            "observed_N",
            "terminal_plan_N",
            "overshoot_N",
            "travel_deg",
            "steady_end",
            "low_pair",
            *LOSS,
        ]
    ].mean()
    return z.groupby(level=[0, 1]).mean().reset_index()


def thresholds(data):
    # A description of contact-family regions, never best-per-case selection.
    keys = ["event", "family", "speed"]
    g = data.groupby(keys + ["arm", "fit"])
    result = g[["window_pass", "band", "mae_N", "steady_end", "low_pair"]].mean().reset_index()
    teach = result[result.arm == "T"].drop(columns=["arm", "fit"])
    result = result.merge(teach, on=keys, suffixes=("", "_T"), validate="many_to_one")
    for col in ("window_pass", "band", "mae_N", "steady_end", "low_pair"):
        result["d_" + col] = result[col] - result[col + "_T"]
    return result


def tidy(frame, cols):
    compact = frame[cols].copy()
    for name in compact.select_dtypes("float64").columns:
        compact[name] = compact[name].astype("float32")
    return compact


def tables(root, out):
    data = load(root)
    out.mkdir(parents=True, exist_ok=True)
    check(not any(out.iterdir()), "non-empty results")
    main = data["main"]
    ref = main[main.fit.isin([0, 42])]
    for name, frame in data.items():
        frame.to_parquet(root / (name + ".parquet"), index=False, compression="zstd")
    main["lag"] = np.where(main.position_age_ms > 1, "old", "fresh")
    emit(summary(main, ["stage", "arm", "fit", "lag"]), out / "age_seeds.csv")
    emit(
        summary(
            main[(main.family == "soft") & (main.speed == "slow") & (main.lag == "fresh")],
            ["stage", "arm", "goal_N"],
        ),
        out / "slower_soft.csv",
    )
    emit(summary(main, ["event", "arm", "lag"]), out / "event_age.csv")
    emit(summary(ref, ["stage", "arm"]), out / "primary.csv")
    emit(summary(main, ["stage", "arm", "fit"]), out / "training_seeds.csv")
    emit(summary(main, ["stage", "arm"]), out / "pooled.csv")
    build = main[main.stage == "build"].copy()
    build["timing"] = np.select(
        [~build.triggered, ~build.event_scored, build.pre_stable],
        ["not_triggered", "cut_before_event", "already_stable"],
        "before_stability",
    )
    emit(summary(build, ["timing", "arm"]), out / "loading_timing.csv")
    emit(summary(main[main.complete], ["stage", "arm"]), out / "complete_only.csv")
    emit(balanced_scores(main), out / "balanced.csv")
    emit(granular(main), out / "conditions.csv")
    emit(summary(data["anchor"], ["anchor", "arm", "event"]), out / "anchors.csv")
    emit(summary(data["anchor"], ["anchor", "arm", "fit"]), out / "anchor_seeds.csv")
    emit(summary(pd.concat([data["age"], data["original"]]), ["batch", "arm", "fit"]), out / "original96.csv")
    emit(
        summary(data["anchor"][data["anchor"].triggered], ["anchor", "arm", "event"]),
        out / "anchor_triggered.csv",
    )
    emit(five_summary(data["legacy"]), out / "legacy5.csv")
    emit(contrasts(main), out / "contrasts.csv")
    emit(common_recovery(main), out / "common_recovery.csv")
    emit(thresholds(main), out / "vs_teacher.csv")
    emit(by_contact(main), out / "contact_means.csv")
    compact = [
        "id",
        "arm",
        "fit",
        "contact",
        "noise_seed",
        "goal_N",
        "position_age_ms",
        "event",
        "stage",
        "complete",
        "stops",
        "low_pair",
        "passed",
        "window_pass",
        "band_ms",
        "mae_N",
        "observed_N",
        "confirm_ms",
        "overshoot_N",
        "trigger_ms",
        "pre_stable",
        "eligible",
        "recovered",
        "recovery_ms",
        "reload_ms",
        "terminal_mae_N",
        "steady_end",
        "reversals",
        "travel_deg",
        "peak_N",
        *LOSS,
    ]
    tidy(main, compact).to_parquet(
        out / "trials.parquet", index=False, compression="zstd", compression_level=10
    )
    tidy(
        pd.concat([data[k] for k in ("age", "original", "anchor")]), ["batch", "anchor", *compact]
    ).to_parquet(out / "checks.parquet", index=False, compression="zstd")
    save_json(
        out / "local.json",
        {"code": revision(), "files": {k: sha256_file(root / (k + ".parquet")) for k in data}},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    tables(**vars(cli.parse_args()))
