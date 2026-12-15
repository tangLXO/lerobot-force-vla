"""Secondary checks using the complete saved trajectories, including censored and failed attempts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_bench import TASK
from fv04_disturbances import OFF
from fv04_fast import LIMIT
from fv04_paired_tables import METHODS, summary
from fv04_panel import ARMS, ASSETS, CLASSIC, TEACHER, check, emit, read

from lerobot.force_student.pilot_data import sha256_file

EXAMPLES = [
    ("main", 5360),
    ("main", 1474),
    ("main", 18602),
    ("main", 2150),
    ("main", 204),
    ("main", 4),
    ("anchor", 221),
]
KEYS = [
    "window_pass",
    "band",
    "mae_N",
    "observed_N",
    "complete",
    "overshoot_N",
    "steady_end",
    "terminal_mae_N",
    "travel_deg",
    "reversals",
    "reload_ms",
    "recovery_ms",
    "low_pair",
]


def paired(main, out):
    rows = []
    for arm, seed in ARMS[1:]:
        x = main[(main.arm == arm) & (main.fit == seed)].set_index("id").sort_index()
        for base in ["T", "SimS"] if arm in ("SimH", "DS") else ["T", "DS"] if arm in ("DH", "DD") else ["T"]:
            y = (
                main[(main.arm == base) & (main.fit == (0 if base in CLASSIC else seed))]
                .set_index("id")
                .sort_index()
            )
            check(x.index.equals(y.index), "unpaired observations")
            gap = x.band - y.band
            joint = x.complete & y.complete
            z = pd.DataFrame(
                {
                    "stage": x.stage,
                    "age": x.lag,
                    "both_complete": joint,
                    "new_complete": x.complete & ~y.complete,
                    "lost_complete": ~x.complete & y.complete,
                    "gain": x.window_pass & ~y.window_pass,
                    "harm": ~x.window_pass & y.window_pass,
                    "plus5": gap >= 0.05 - 1e-9,
                    "minus5": gap <= -0.05 + 1e-9,
                    "plus5_both": (gap >= 0.05 - 1e-9) & joint,
                    "minus5_both": (gap <= -0.05 + 1e-9) & joint,
                    "eligible": x.eligible & y.eligible,
                    "success_x": x.recovered & y.eligible,
                    "success_y": y.recovered & x.eligible,
                    "both_recovered": x.recovered & y.recovered,
                    "both_reload": x.reload & y.reload,
                }
            )
            z["d_penalty_N"] = (x.missing_ms - y.missing_ms) * LIMIT / 2997.5
            z["d_valid_contribution_N"] = x.mae_N - y.mae_N - z.d_penalty_N
            for k in ("observed_N", "overshoot_N", "terminal_mae_N", "band", "window_pass"):
                z["d_joint_" + k] = (x[k].astype(float) - y[k].astype(float)).where(joint)
            for k in ("recovery_ms", "reload_ms"):
                z["d_" + k] = x[k] - y[k]
            for group in (["stage"], ["stage", "age"]):
                g = z.groupby(group)
                sums = g[list(z.select_dtypes("bool"))].sum()
                means = g[[k for k in z if k.startswith("d_")]].mean()
                t = pd.concat([g.size().rename("n"), sums, means], axis=1).reset_index()
                rows.append(t.assign(arm=arm, reference=base, fit=seed))
    emit(pd.concat(rows, ignore_index=True).fillna({"age": "all"}), out / "pairs.csv")


def timing(main, out):
    t = main.copy()
    cut = t.low_pair
    # First low reported by fast.run is elapsed at arrival, while trigger_ms is elapsed at measurement.
    # Convert to the raw clock relative to the start of the 50 Hz decision stream.
    origin = (t.trigger_ms + 0.2) / 2.5
    t["low_raw"] = np.rint(400 * t.first_low_s - origin + t.trigger_raw)
    pulse = t.event.isin(["in", "out"])
    withdrawal = pulse & (t.low_raw >= OFF)
    edge = np.where(withdrawal, OFF, t.trigger_raw)
    earliest = np.ceil((edge + (~pulse).astype(int)) / 8) * 8 + t.delay_samples + 1
    before = cut & (t.event != "none") & ((t.low_raw < t.trigger_raw) | ~t.triggered)
    t["cut_class"] = np.select(
        [~cut, t.event == "none", before, t.low_raw < earliest],
        ["no_low", "no_shock", "pre_event", "before_new_action"],
        default="after_possible_action",
    )
    t["withdrawal"] = withdrawal
    t["trigger_before_write"] = t.triggered & (t.trigger_raw * 2500000 <= t.phase_ns + t.write_ns)
    t["older_pass_disagreement"] = t.passed != t.window_pass
    t["penalty_N"] = (t.missing_ms - 2.5) * LIMIT / 2997.5
    t["valid_contribution_N"] = t.mae_N - t.penalty_N
    outcols = ["stage", "event", "arm", "fit", "cut_class", "withdrawal"]
    g = t.groupby(outcols)
    emit(
        pd.concat(
            [
                g.size().rename("n"),
                g.trigger_before_write.sum(),
                g.older_pass_disagreement.sum(),
                g.window_pass.sum(),
                g.penalty_N.mean(),
                g.valid_contribution_N.mean(),
                g.trigger_ms.median(),
                g.first_low_s.median(),
            ],
            axis=1,
        ).reset_index(),
        out / "latency.csv",
    )
    t["floor_ratio"] = np.round(t.low_n / t.goal_N, 4)
    emit(summary(t[t.floor_ratio > 0.025], ["arm", "fit", "stage"]), out / "exclude_deepest.csv")
    block = summary(t, ["event", "goal_N", "family", "speed", "arm", "fit"])
    emit(
        block[
            [
                "event",
                "goal_N",
                "family",
                "speed",
                "arm",
                "fit",
                "n",
                "window_pass",
                "band",
                "mae_N",
                "low_pair",
                "complete",
                "overshoot_N",
                "terminal_mae_N",
                "steady_end",
            ]
        ],
        out / "fine_grid.csv",
    )
    g = t.groupby(["stage", "arm", "fit"])
    emit(
        g[["penalty_N", "valid_contribution_N", "mae_N", "observed_N"]].mean().reset_index(),
        out / "penalty.csv",
    )


def real(out):
    v = pd.read_csv(TASK / "pair/fixed_position_attempts.csv")
    d = pd.read_csv(TASK / "teacher/field/teacher_windows.csv")
    check(len(v) == 48 and len(d) == 22 and d.accepted.gt(0).sum() == 21, "field attempts")
    frames = []
    for key, z in (("V", v), ("D", d)):
        t = z.loc[z.accepted > 0].copy()
        check(np.allclose(t.band + t.below + t.above + t.missing, 1, atol=1e-8), "field scoring")
        t["batch"] = key
        t["big_drop"] = t.impulse_drop20_N >= 1
        for name in ("below", "above", "missing"):
            t[name + "_ms"] = 3000 * t[name]
        frames.append(t)
    f = pd.concat(frames, ignore_index=True)
    cols = [
        "batch",
        "station",
        "slot",
        "target_N",
        "group",
        "complete",
        "passed",
        "accepted",
        "band",
        "mae_N",
        "settled_ms",
        "below_ms",
        "above_ms",
        "missing_ms",
        "last_N",
        "post_settle_departures",
        "impulse_drop20_N",
        "big_drop",
    ]
    emit(f[cols], out / "stationary.csv")
    stats = []
    for keys in (["batch", "group"], ["batch", "group", "big_drop"]):
        g = f.groupby(keys)
        stats.append(
            pd.concat(
                [
                    g.size().rename("controlled"),
                    g[["complete", "passed", "post_settle_departures"]].sum(),
                    g[["below_ms", "above_ms", "missing_ms", "band", "mae_N", "last_N"]].mean(),
                    g.settled_ms.median(),
                ],
                axis=1,
            ).reset_index()
        )
    emit(pd.concat(stats, ignore_index=True), out / "stationary_totals.csv")
    age = []
    for path in ("aligned_clock/data/open_b", f"teacher-through-D20/data/{TEACHER}"):
        p = ASSETS / path
        x = np.load(p / "x.npy")
        table = pd.read_csv(p / "labels.csv")
        for split in ("train", "dev"):
            ids = table.split == split
            ms = x[ids, 6].astype(float) * 1e3
            age.append(
                [
                    p.name,
                    split,
                    len(ms),
                    *np.quantile(ms, [0, 0.05, 0.5, 0.95, 1]),
                    int((ms > 14).sum()),
                    int(table.loc[ids, "phase"].isin(["underforce_recovery", "overforce_correction"]).sum()),
                ]
            )
    emit(
        pd.DataFrame(
            age,
            columns=[
                "source",
                "split",
                "ticks",
                "min_ms",
                "p05_ms",
                "p50_ms",
                "p95_ms",
                "max_ms",
                "above_14ms",
                "recovery_labels",
            ],
        ),
        out / "training_support.csv",
    )


def servo(root, out):
    path = root / "servo"
    ledger = read(path / "index.json")
    dfs = []
    for rec in ledger["receipts"]:
        f = path / rec["file"]
        check(sha256_file(f) == rec["table"], "servo receipt")
        dfs.append(pd.read_parquet(f))
    df = pd.concat(dfs, ignore_index=True)
    g = df.groupby(["arm", "fit"])
    check(g.id.nunique().eq(5760).all() and len(g) == 28 and len(df) == 161280, "servo denominator")
    df["stage"] = df.event.str.split("_").str[0].replace("none", "normal")
    emit(summary(df, ["event", "speed", "arm", "lag"]), out / "servo_clocks.csv")
    emit(summary(df, ["event", "goal_N", "speed", "arm"]), out / "servo_force.csv")
    emit(summary(df, ["event", "speed", "arm", "fit"]), out / "servo_fits.csv")
    rows = []
    bootstrap = np.random.default_rng(2026121628).multinomial(24, np.full(24, 1 / 24), size=5000) / 24
    keys = ["event", "goal_N", "speed", "arm", "contact", "fit", "lag"]
    z = df.groupby(keys)[["window_pass", "band", "mae_N", "low_pair", "overshoot_N"]].mean().reset_index()
    for topic in ("all", "2.75", "D_clock", "old", "3.0"):
        sub = (
            z
            if topic == "all"
            else z[z.lag == topic]
            if "_" in topic or topic == "old"
            else z[z.goal_N == float(topic)]
        )
        unit = sub.groupby(["event", "speed", "arm", "contact"])[
            ["window_pass", "band", "mae_N", "low_pair", "overshoot_N"]
        ].mean()
        for m, b in [(m, "T") for m in METHODS[1:]] + [("SimH", "SimS"), ("DH", "DS"), ("DD", "DS")]:
            diff = unit.xs(m, level="arm") - unit.xs(b, level="arm")
            for event, cut in diff.groupby(level="event"):
                fast = cut.xs("fast", level="speed")
                slow = cut.xs("slow", level="speed")
                for speed, t in (("fast", fast), ("slow", slow), ("fast_minus_slow", fast - slow)):
                    val = t.window_pass.to_numpy()
                    ci = np.quantile(bootstrap @ val, [0.025, 0.975])
                    rows.append(
                        [
                            topic,
                            event,
                            m,
                            b,
                            speed,
                            val.mean(),
                            *ci,
                            (val > 0).sum(),
                            (val < 0).sum(),
                            t.band.mean(),
                            t.mae_N.mean(),
                            t.low_pair.mean(),
                            t.overshoot_N.mean(),
                        ]
                    )
    emit(
        pd.DataFrame(
            rows,
            columns=[
                "stratum",
                "event",
                "arm",
                "reference",
                "speed",
                "d_pass",
                "p025",
                "p975",
                "won",
                "lost",
                "d_band",
                "d_mae_N",
                "d_low",
                "d_overshoot",
            ],
        ),
        out / "servo_pairs.csv",
    )
    df.to_parquet(root / "servo.parquet", index=False, compression="zstd")


def main(root, out):
    out.mkdir(exist_ok=False, parents=True)
    main = pd.read_parquet(root / "main.parquet")
    main["lag"] = np.where(main.position_age_ms > 1, "old", "fresh")
    real(out)
    paired(main, out)
    timing(main, out)
    servo(root, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
