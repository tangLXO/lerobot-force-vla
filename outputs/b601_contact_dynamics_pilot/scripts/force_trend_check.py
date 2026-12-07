"""Compare a fixed one-tick force extrapolation with saved receipt-time predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
HORIZONS_MS = (20, 40, 100, 200)
LAG_MS = 20
NS_PER_MS = 1_000_000
MAX_FORCE_AGE_MS = 50
MODELS = ("P0", "P1", "P2", "P3", "force_trend_20ms")


def compare_recording(samples, ticks, raw):
    """Recover the two available forces and verify the saved origins, labels and submission counts."""
    current = samples[samples.horizon_ms == LAG_MS].sort_values("tick_id").set_index("tick_id")
    ticks = ticks.sort_values("tick_id")
    tick_index = pd.Index(ticks.tick_id)
    idx = tick_index.get_indexer(current.index)
    assert tick_index.is_unique and (idx >= 0).all()
    origin = ticks.grip_send_end_ns.to_numpy()[idx]
    np.testing.assert_array_equal(origin, current.grip_send_end_ns)

    raw = raw[raw.is_valid & raw.status.eq("ok") & raw.force_mean_N.notna()].sort_values("sequence")
    measured = raw.timestamp_ns.to_numpy()
    available = np.maximum(measured, raw.arrival_timestamp_ns.to_numpy())
    force = raw.force_mean_N.to_numpy()
    seq = raw.sequence.to_numpy()
    assert (np.diff(measured) >= 0).all() and (np.diff(available) >= 0).all()
    assert pd.Index(seq).is_unique
    queries = np.column_stack((origin, origin - LAG_MS * NS_PER_MS))
    positions = available.searchsorted(queries, side="right") - 1
    assert (positions >= 0).all() and (available[positions] <= queries).all()
    assert ((queries - measured[positions]) <= MAX_FORCE_AGE_MS * NS_PER_MS).all()
    now, past = force[positions].T
    submissions = ticks.grip_send_end_ns.to_numpy()
    rows = []
    for h in HORIZONS_MS:
        s = samples[samples.horizon_ms == h].sort_values("tick_id").set_index("tick_id").copy()
        np.testing.assert_array_equal(s.index, current.index)
        np.testing.assert_array_equal(s.grip_send_end_ns, origin)
        np.testing.assert_array_equal(s.stage, ticks.stage.to_numpy()[idx])
        np.testing.assert_array_equal(s.contact_group.eq("contact"), s.stage.ne("no_contact"))
        np.testing.assert_array_equal(s.force_input_seq, seq[positions[:, 0]])
        np.testing.assert_array_equal(s.force_input_N, now)
        np.testing.assert_array_equal(s.force_input_measured_ns, measured[positions[:, 0]])
        np.testing.assert_array_equal(s.force_input_available_ns, available[positions[:, 0]])
        target_idx = pd.Index(seq).get_indexer(s.target_seq)
        assert (target_idx >= 0).all() and (measured[target_idx] > origin).all()
        np.testing.assert_array_equal(s.target_force_N, force[target_idx])
        np.testing.assert_array_equal(s.target_measured_ns, measured[target_idx])
        intervening = submissions.searchsorted(measured[target_idx], side="right") - 1 - idx
        np.testing.assert_array_equal(intervening, s.intervening_submissions_for_interpretation_only)
        s["force_trend_20ms_delta_N"] = (h / LAG_MS) * (now - past)
        rows.append(s.reset_index())
    return pd.concat(rows, ignore_index=True)


def main():
    """Score the fixed trend and cross-check the saved baselines on exactly the same rows."""
    samples = pd.read_parquet(OUT / "force_prediction_samples_wide_ridge.parquet")
    ticks = pd.read_parquet(
        OUT / "aligned_ticks.parquet", columns=["run_uid", "split", "tick_id", "stage", "grip_send_end_ns"]
    )
    raw = pd.read_parquet(
        OUT / "native_force.parquet",
        columns=[
            "run_uid",
            "sequence",
            "timestamp_ns",
            "arrival_timestamp_ns",
            "force_mean_N",
            "is_valid",
            "status",
        ],
    )
    cfg = json.loads((OUT / "prediction_config_wide_ridge.json").read_text(encoding="utf-8"))
    assert samples.split.eq("dev").all() and set(samples.horizon_ms) == set(HORIZONS_MS)
    assert not samples.duplicated(["run_uid", "tick_id", "horizon_ms"]).any()
    assert set(samples.run_uid) == set(ticks[ticks.split == "dev"].run_uid)
    checked = pd.concat(
        [
            compare_recording(g, ticks[ticks.run_uid == uid], raw[raw.run_uid == uid])
            for uid, g in samples.groupby("run_uid")
        ],
        ignore_index=True,
    )
    origins = checked[checked.horizon_ms == LAG_MS]
    assert len(checked) == len(samples) == len(origins) * len(HORIZONS_MS)
    assert len(origins) == cfg["dev_origins"] == 2494
    assert origins.groupby("run_uid").size().to_dict() == cfg["dev_origins_by_recording"]
    rows = []
    for horizon, group in checked.groupby("horizon_ms"):
        contact = group[group.contact_group == "contact"]
        groups = [("overall", "all", group), ("contact_group", "contact", contact)]
        groups.extend(
            ("object_contact_group", obj + "/contact", g) for obj, g in contact.groupby("object_id")
        )
        if horizon == LAG_MS:
            groups.append(
                (
                    "contact_no_later_submission",
                    "contact",
                    contact[contact.intervening_submissions_for_interpretation_only == 0],
                )
            )
        for grouping, name, data in groups:
            target = (data.target_force_N - data.force_input_N).to_numpy()
            for model in MODELS:
                err = data[model + "_delta_N"].to_numpy() - target
                rows.append(
                    {
                        "horizon_ms": horizon,
                        "grouping": grouping,
                        "group": name,
                        "model": model,
                        "n_origins": len(data),
                        "n_recordings": data.run_uid.nunique(),
                        "mae_N": np.abs(err).mean(),
                        "rmse_N": np.sqrt(np.mean(err**2)),
                    }
                )
    metrics = pd.DataFrame(rows)
    keys = ["horizon_ms", "grouping", "group", "model"]
    saved = pd.read_csv(OUT / "force_prediction_metrics_wide_ridge.csv").set_index(keys)
    shared = metrics[
        (metrics.model != "force_trend_20ms") & (metrics.grouping != "contact_no_later_submission")
    ].set_index(keys)
    previous = saved.loc[shared.index]
    np.testing.assert_array_equal(shared.n_origins, previous.n)
    np.testing.assert_array_equal(shared.n_recordings, previous.n_recordings)
    np.testing.assert_allclose(
        shared[["mae_N", "rmse_N"]], previous[["mae_N", "rmse_N"]], rtol=1e-11, atol=1e-13
    )
    metrics.to_csv(OUT / "force_trend_check.csv", index=False)
    audit = {
        "diagnostic": "Fixed one-control-tick force trend, evaluated after inspecting the development comparison.",
        "origin": "gripper successful submission completion in host monotonic ns",
        "force_formula": "F(t+h) = F(t) + (h/20 ms) * (F(t) - F(t-20 ms))",
        "input_time_rule": "latest valid force with both measurement and arrival <= query, age <= 50 ms",
        "development_origins": len(origins),
        "by_recording": origins.groupby("run_uid").size().to_dict(),
        "source_label_rows_checked": len(checked),
        "reference_metric_rows_checked": len(shared),
        "contact_origins": int(origins.contact_group.eq("contact").sum()),
        "contact_origins_20ms_without_intervening_submission": int(
            (
                origins.contact_group.eq("contact")
                & origins.intervening_submissions_for_interpretation_only.eq(0)
            ).sum()
        ),
        "fitted_parameters": 0,
    }
    (OUT / "force_trend_crosscheck.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
