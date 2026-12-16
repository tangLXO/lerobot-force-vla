"""Summarize repeated physical comparisons without treating samples or stages as extra trials."""

from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
raw = pd.read_csv(here / "grasps.csv")
methods = pd.read_csv(here / "methods.csv").set_index("version")
slices = pd.read_csv(here / "plateaus.csv")
acts = pd.read_csv(here / "submissions.csv")
pairs = pd.read_csv(here / "contrasts.csv")
assert len(raw) == 24 and raw.uid.nunique() == 24 and len(slices) == 72
assert raw.complete.all() and raw.unloaded.all() and raw.disabled.all()
assert raw.groupby("version").size().eq(4).all()
assert raw.groupby(["version", "initial_N"]).size().eq(2).all()
assert raw.groupby(["block", "version"]).size().eq(1).all()
assert pairs.groupby(["policy", "control"]).size().eq(4).all()
assert len(acts) == raw.accepted.sum() and acts.probe_deg.dropna().eq(0).all()
assert acts.groupby("n").size().to_dict() == raw.set_index("number").accepted.to_dict()
# Equal weight by plateau; every controller has exactly 12 steady windows.
out = []
for method, g in raw.groupby("version", sort=False):
    parts = slices[slices.version == method]
    assert len(parts) == 12 and parts.groupby("target_N").size().eq(6).all()
    assert np.isclose(g.late_mae_N.mean(), parts.late_mae_N.mean(), rtol=0, atol=1e-10)
    assert np.isclose(g.late_band03.mean(), parts.late_band03.mean(), rtol=0, atol=1e-10)
    assert g.pass_all.sum() == (g.pass_segments == 3).sum()
    for target in (2, 3):
        selected = parts[parts.target_N == target]
        assert len(selected) == 6
        assert np.isclose(
            methods.loc[method, f"mae_{target}_N"], selected.late_mae_N.mean(), rtol=0, atol=1e-12
        )
    assert np.isclose(
        np.mean([methods.loc[method, "mae_2_N"], methods.loc[method, "mae_3_N"]]),
        g.late_mae_N.mean(),
        rtol=0,
        atol=1e-12,
    )
    for signal in ("all", "2N", "3N", "接触", "升力", "降力"):
        sel = parts
        if signal.endswith("N"):
            sel = parts[parts.target_N == float(signal[0])]
        elif signal != "all":
            sel = parts[parts.kind == signal]
        offset2 = float(np.mean(sel.late_bias_N**2))
        noise2 = float(np.mean(sel.late_sd_N**2))
        out.append(
            {
                "policy": method,
                "condition": signal,
                "grasps": sel.number.nunique(),
                "windows": len(sel),
                "mae_N": sel.late_mae_N.mean(),
                "in_band": sel.late_band03.mean(),
                "mean_signed_N": sel.late_bias_N.mean(),
                "mean_abs_bias_N": sel.late_bias_N.abs().mean(),
                "rms_bias_N": np.sqrt(offset2),
                "rms_sd_N": np.sqrt(noise2),
                "rms_error_N": np.sqrt(noise2 + offset2),
                "bias_mse_share": offset2 / (noise2 + offset2),
                "peak_mean_N": sel.peak_over_first_s_N.mean(),
                "confirmed": sel.confirmed_ms.notna().sum(),
                "precise_confirmed": sel.tight_confirmed_ms.notna().sum(),
                "confirmed_avg_ms": sel.confirmed_ms.mean() if sel.confirmed_ms.notna().all() else None,
                "first5_submitted_deg": sel.first5_submitted_deg.mean(),
                "after5_measured_deg": sel.measured_after5_deg.mean(),
                "force_at_step_N": sel.first_force_N.mean(),
                "force_after5_N": sel.after5_force_N.mean(),
            }
        )
t = pd.DataFrame(out)
t.to_csv(here / "error_breakdown.csv", index=False, encoding="utf-8-sig")
print(
    t[t.condition == "all"][
        ["policy", "rms_bias_N", "rms_sd_N", "bias_mse_share", "confirmed", "precise_confirmed"]
    ]
    .round(5)
    .to_string(index=False)
)
leave = []
for (treatment, reference), g in pairs.groupby(["policy", "control"]):
    for omitted in g.block:
        remaining = g[g.block != omitted]
        assert len(remaining) == 3
        leave.append(
            {
                "policy": treatment,
                "control": reference,
                "omitted": omitted,
                "delta_mae_N": remaining.late_mae_N.mean(),
                "delta_band": remaining.late_band03.mean(),
                "delta_ms": remaining.first3_ms.mean(),
                "delta_peak_N": remaining.peak_over_first_s_N.mean(),
            }
        )
robust = pd.DataFrame(leave)
robust.to_csv(here / "leave_one_block.csv", index=False, encoding="utf-8-sig")
print(robust.groupby(["policy", "control"]).delta_mae_N.agg(["min", "max"]).round(5).to_string())
