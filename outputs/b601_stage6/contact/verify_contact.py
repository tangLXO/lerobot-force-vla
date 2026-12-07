"""Independent numerical readback of the exported raw, timing, fits and dwell endpoints."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def check():
    """Check source selection from raw clocks and recompute the primary statistics."""
    raw = pd.read_csv(HERE / "native_force.csv.gz")
    aligned = pd.read_csv(HERE / "synchronized_gripper.csv.gz")
    summary = pd.read_csv(HERE / "run_summary.csv").set_index("run")
    slopes = pd.read_csv(HERE / "slopes.csv").query("eligible_primary == 1")
    dwell = pd.read_csv(HERE / "relaxation.csv")
    errors = []
    drift_errors = []
    raw_links = 0
    for run, tables in aligned.groupby("run"):
        j = tables.reset_index(drop=True)
        f = raw[raw.run == run].reset_index(drop=True)
        assert len(f) == summary.loc[run, "native_pairs"] and len(j) == summary.loc[run, "frames"]
        q = j.q_measured_deg.to_numpy() * summary.loc[run, "close_sign"]
        tm = f.measurement_host_ns.to_numpy()
        ta = f.arrival_host_ns.to_numpy()
        force = (f.left_N + f.right_N).to_numpy() / 2
        ix = np.searchsorted(f.sequence, j.linked_tactile_sequence)
        assert np.all(tm[ix] <= j.decision_anchor_ns) and np.all(ta[ix] <= j.decision_anchor_ns)
        tq = j.feedback_receive_ns.to_numpy()
        asof = np.minimum(np.searchsorted(tm, tq, "right"), np.searchsorted(ta, tq, "right")) - 1
        good = (asof >= 0) & ((tq - tm[asof.clip(0)]) <= 10_000_000)
        np.testing.assert_array_equal(j.force_sequence_used_at_feedback.notna(), good)
        np.testing.assert_array_equal(
            j.force_sequence_used_at_feedback[good], f.sequence.to_numpy()[asof[good]]
        )
        np.testing.assert_allclose(j.force_N_at_feedback[good], force[asof[good]], rtol=0, atol=1e-9)
        raw_links += int(good.sum())
        for row in slopes[slopes.run == run].itertuples():
            si = slice(row.start, row.stop)
            assert good[si].all()
            x = q[si]
            design = np.stack((np.ones_like(x), x - x.mean()), axis=1)
            actual = np.linalg.lstsq(design, force[asof[si]], rcond=None)[0][1]
            errors.append(abs(actual - row.slope_N_per_deg))
        for row in dwell[dwell.run == run].itertuples():
            t0, t1 = tq[[row.start, row.stop - 1]]
            f0 = force[(tm >= t0) & (tm < t0 + 100_000_000)]
            f1 = force[(tm >= t1 - 100_000_000) & (tm < t1)]
            drift_errors.append(abs((np.median(f1) - np.median(f0)) - row.force_change_N))
    assert max(errors) < 1e-9 and max(drift_errors) < 1e-9
    assert len(raw) == 112917 and len(aligned) == 14117 and len(summary) == 10
    feature = pd.read_csv(HERE / "causal_features.csv.gz")
    assert not ({"object", "object_id", "gain", "phase", "material", "future_force"} & set(feature.columns))
    assert np.array_equal(feature.slope_N_per_deg.notna(), feature.valid_slope.astype(bool))
    assert (feature.native_samples >= 0).all()
    sensitivity = pd.read_csv(HERE / "landmark_sensitivity.csv")
    for _, g in sensitivity.groupby(["gain", "low_N", "high_N", "dwell_ms"]):
        pair = g.set_index("object")
        for col in ["measured_asof_travel_deg", "measured_interpolated_travel_deg"]:
            assert pair.loc["plush", col] > pair.loc["bottle", col]
    report = (HERE / "REPORT.md").read_text(encoding="utf-8")
    assert "\ufffd" not in report
    for item in re.findall(r"\[[^\]]+\]\(([^)]+)\)", report):
        assert (HERE / item).exists(), item
    figures = {}
    for name in ("loading_and_coverage", "dynamics_identifiability"):
        path = HERE / (name + ".pdf")
        assert path.read_bytes().startswith(b"%PDF-")
        figures[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "verified": True,
        "run_count": len(summary),
        "native_force_pairs": len(raw),
        "control_frames": len(aligned),
        "asof_feedback_and_force_links": raw_links,
        "window_refits": len(errors),
        "max_slope_difference_N_per_deg": max(errors),
        "recomputed_dwell_deltas": len(drift_errors),
        "max_endpoint_difference_N": max(drift_errors),
        "landmark_sensitivity_matched_comparisons": len(sensitivity) // 2,
        "candidate_feature_rows": len(feature),
        "valid_slope_feature_rows": int(feature.valid_slope.sum()),
        "figures_sha256": figures,
    }


if __name__ == "__main__":
    result = check()
    (HERE / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
