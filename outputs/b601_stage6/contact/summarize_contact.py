"""Aggregate contact windows by their actual source recording, preserving missing experimental support."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
CONTACT = ["contact_to_air", "confirmed_air", "air_to_release"]
PILOT = ["7816e7b8", "2c68f8bd", "33e8a650", "9d6d8602"]


def build():
    runs = pd.read_csv(OUT / "runs.csv")
    slopes = pd.read_csv(OUT / "slopes.csv")
    coverage = pd.read_csv(OUT / "slope_coverage.csv")
    relaxation = pd.read_csv(OUT / "relaxation.csv")
    lags = pd.read_csv(OUT / "lag_sweep.csv")
    points = pd.read_csv(OUT / "force_landmarks.csv")
    active = slopes[slopes.phase.isin(CONTACT)]
    pooled = active[(active.scheme == "phase") & (active.eligible_primary == 1)]
    per = runs.copy().set_index("run")
    per["gain"] = np.select(
        [(per.kp == 2.5) & (per.ki == 12), (per.kp == 2) & (per.ki == 25)], ["A", "B"], default="other"
    )
    per["primary_4combo"] = per.index.isin(PILOT)
    observed = points.pivot(index="run", columns="threshold_N", values="closure_at_onset_deg")
    observed_force = points.pivot(index="run", columns="threshold_N", values="observed_force_at_onset_N")
    onset = points.pivot(index="run", columns="threshold_N", values="observed_onset_s")
    for low, high in ((0.5, 2), (0.5, 4), (2, 4)):
        label = f"{low:g}_to_{high:g}"
        span = (observed[high] - observed[low]).reindex(per.index)
        per[label + "_measured_travel_deg"] = span
        duration = (onset[high] - onset[low]).reindex(per.index)
        per[label + "_elapsed_s"] = duration
        per[label + "_mean_angular_speed_deg_per_s"] = span / duration
        per[label + "_secant_N_per_deg"] = np.where(
            span >= 0.5, (observed_force[high] - observed_force[low]).reindex(per.index) / span, np.nan
        )
    primary = relaxation[(relaxation.duration_min_s == 0.5) & (relaxation.tol_deg == 0.25)]
    for criterion in ("measured", "measured_and_command", "measured_command_arm"):
        keep = primary[primary.criterion == criterion]
        per[criterion + "_dwell_n"] = keep.groupby("run").size().reindex(per.index, fill_value=0)
    for ph in CONTACT:
        sub = pooled[pooled.phase == ph]
        per[ph + "_n"] = sub.groupby("run").size().reindex(per.index, fill_value=0)
        per[ph + "_slope_median"] = sub.groupby("run").slope_N_per_deg.median()
    per["slope_negatives"] = (
        pooled[pooled.slope_N_per_deg < 0].groupby("run").size().reindex(per.index, fill_value=0)
    )
    per["slope_feature_pct"] = 100 * per.slope_feature_valid / per.feature_frames
    per.to_csv(OUT / "run_summary.csv")
    per.loc[PILOT].to_csv(OUT / "matched_5N_same_gains.csv")
    keys = ["run", "phase", "force_band_N", "scheme"]
    s = (
        slopes[slopes.eligible_primary == 1]
        .groupby(keys)
        .agg(
            median_N_per_deg=("slope_N_per_deg", "median"),
            q25_N_per_deg=("slope_N_per_deg", lambda x: x.quantile(0.25)),
            q75_N_per_deg=("slope_N_per_deg", lambda x: x.quantile(0.75)),
            negative_slopes=("slope_N_per_deg", lambda x: (x < 0).sum()),
            median_r2=("r2", "median"),
        )
        .reset_index()
    )
    coverage.merge(s, how="left", on=keys, validate="one_to_one").to_csv(
        OUT / "slope_by_run_phase_band.csv", index=False
    )
    peaks = []
    for (run, scope, pair, diff), g in lags.groupby(["run", "scope", "pair", "diff_ms"]):
        g = g.dropna(subset=["correlation"])
        rec = {
            "run": run,
            "scope": scope,
            "pair": pair,
            "diff_ms": diff,
            "lag_peak_ms": None,
            "r_peak": None,
            "r_zero": None,
            "near_peak_min_ms": None,
            "near_peak_max_ms": None,
            "near_peak_bins": 0,
            "peak_at_edge": None,
            "n_matched": 0,
        }
        if len(g):
            best = g.loc[g.correlation.idxmax()]
            near = g[g.correlation >= best.correlation - 0.05]
            assert g.n_pairs.nunique() == 1
            rec.update(
                lag_peak_ms=best.lag_ms,
                r_peak=best.correlation,
                r_zero=g.loc[g.lag_ms == 0, "correlation"].iat[0],
                near_peak_min_ms=near.lag_ms.min(),
                near_peak_max_ms=near.lag_ms.max(),
                near_peak_bins=len(near),
                peak_at_edge=abs(best.lag_ms) == 160,
                n_matched=best.n_pairs,
            )
        peaks.append(rec)
    pd.DataFrame(peaks).to_csv(OUT / "lag_peaks.csv", index=False)
    # Cross-file control: pre/post differences in native streams never add extra independent runs.
    assert len(per) == 10 and len(coverage) == 10 * 7 * (5 + 1)
    assert per[["contact_to_air_n", "confirmed_air_n", "air_to_release_n"]].sum().sum() == len(pooled)
    assert (
        set(per.loc[PILOT].target_N) == {5.0}
        and per.loc[PILOT].groupby(["gain", "object"]).size().eq(1).all()
    )
    return per


if __name__ == "__main__":
    print(
        build()[
            ["gain", "object", "target_N", "0.5_to_4_measured_travel_deg", "measured_command_arm_dwell_n"]
        ].to_string()
    )
