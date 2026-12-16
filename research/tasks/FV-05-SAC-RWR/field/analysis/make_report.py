"""Generate an offline viewer, paired summaries and falsification checks from observations."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
site = here.parent / "B23-04"


def read(p):
    """Read one existing JSON receipt."""
    return json.loads(p.read_bytes())


def save(df, name):
    """Save a table with UTF-8 column names."""
    df.to_csv(here / name, index=False, encoding="utf-8-sig")


def rms(x):
    """Return root mean squared action difference in degrees."""
    return float(np.sqrt(np.mean(x**2)))


def data():
    """Check the fitting and omission splits and summarize action differences."""
    output = []
    for r, mode in [("A", "shuffle"), ("R", "equal")]:
        df = pd.read_csv(here / f"anchors_{r}.csv")
        assert len(df) == df.key.nunique() == (20 if r == "A" else 24)
        assert df.original_delta.max() <= 1e-5
        for k in (0, 20, 200, 2000):
            records = df[(df.mult == k) & (df["mode"] == "real")]
            cv = records[records.fold != "all"]
            assert cv.train.eq(4).all() and set(cv.fold) == {"C1", "C2", "C3"}
            assert cv.probe_n.sum() == 30 and cv.steady_n.sum() == 3104 and cv.low_n.sum() == 108

            def load(kind, r=r, k=k):
                return np.load(here / "research_only" / f"{r}_{kind}_{k}_all.npz", allow_pickle=False)

            fit = load("real")
            ctrl = load(mode)
            np.testing.assert_array_equal(fit["initial"], ctrl["initial"])
            p = fit["probe"]
            j = fit["steady"]
            assert p.sum() == 30 and j.sum() == 3104
            alt = rms((fit["prediction"] - load("reverse")["prediction"])[p]) if r == "R" else None
            output.append(
                {
                    "route": r,
                    "mult": k,
                    "coefficient": float(cv.coefficient.iloc[0]),
                    "cv_steady": float(cv.steady_rms.mean()),
                    "cv_probe": float(cv.probe_rms.mean()),
                    "low_open": int(cv.low_open.sum()),
                    "low_n": int(cv.low_n.sum()),
                    "high_close": int(cv.high_close.sum()),
                    "high_n": int(cv.high_n.sum()),
                    "cv_probe_changed": int(cv.probe_changed.sum()),
                    "full_steady": rms((fit["prediction"] - fit["initial"])[j]),
                    "full_probe": rms((fit["prediction"] - fit["initial"])[p]),
                    "control_mode": mode,
                    "control_gap": rms((fit["prediction"] - ctrl["prediction"])[p]),
                    "control_steady": rms((ctrl["prediction"] - fit["initial"])[j]),
                    "reverse_gap": alt,
                }
            )
    save(pd.DataFrame(output), "anchors_summary.csv")
    print(
        pd.DataFrame(output)[
            [
                "route",
                "coefficient",
                "cv_steady",
                "cv_probe",
                "low_open",
                "high_close",
                "cv_probe_changed",
                "control_gap",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
    return output


d = read(here / "visible.json")
d["diagnostic"] = data()
sh = pd.read_csv(here / "output_shift.csv")
d["shift"] = sh[(sh.zone == "tight") & (sh.pool == "initial")].to_dict(orient="records")
d["features"] = read(here / "features.json")
d["candidates"] = read(here / "candidates.json")
assert all(c["research_only"] and not c["real_rollouts"] for c in d["candidates"].values())
assert d["features"]["count"] == d["features"]["matched"] == 24678
assert d["features"]["submitted"] == 28272
d["response"] = []
bands = pd.read_csv(here / "response_bands.csv")
for n in range(17, 25):
    r = read(site / f"F{n:03}" / "audit.json")
    assert r["action_response"]["kind"] == "action_probe" and not r["external_recovery"]
    tight = bands[(bands.n == n) & (bands.tol_N == 0.03)].iloc[0]
    d["response"].append(
        dict(
            n=n,
            version=r["version"],
            sign=r["sign"],
            goal=r["target_N"],
            tight_before=bool(tight.pre_400ms_steady),
            tight_delay=None if pd.isna(tight.delay_ms) else float(tight.delay_ms),
            tight_after=float(tight.post3_band),
            **r["action_response"],
        )
    )
save(pd.DataFrame(d["response"]), "action_response.csv")
assert [x["n"] for x in d["curves"]] == list(range(1, 33))
for v, r in zip(d["curves"], d["rows"], strict=True):
    assert v["uid"] == r["uid"] and v["version"] == r["version"]
    assert len(v["force"]) == len(v["t"]) == len(v["target"]) == len(v["a"]) == r["accepted"]
    assert r["unloaded"] and r["disabled"] and not r["lost_contact"] and not r["intervention"]
    assert r["formula_error"] == 0 if r["method"] == "T" else r["formula_error"] is None
f = pd.DataFrame(d["rows"])
p = pd.DataFrame(d["parts"])
z = f[f.block.str.startswith("E")].copy()
assert len(z) == 16 and z.complete.all() and all(x == "" for x in z.visible)
z["round"] = z.block.str.split("-").str[0]
cols = [
    "late_mae_N",
    "late_band03",
    "late_sd_N",
    "late_bias_N",
    "first3_ms",
    "submitted_protocol_ms",
    "peak_over_first_s_N",
    "approach_area_first_s_Ns",
    "B",
    "C",
    "S",
    "utility",
    "primary_mae_N",
    "max_left_N",
    "max_right_N",
]
rows = []
for (b, v), x in z.groupby(["round", "version"], sort=False):
    parts = p[p.number.isin(x.number)]
    assert len(parts) == 6 and len(x) == 2 and set(x.initial_N) == {2.0, 3.0}
    rows.append(
        dict(
            block=b,
            version=v,
            n=len(x),
            ids=",".join(map(str, x.number)),
            passed=x.pass_all.sum(),
            uninterrupted03=int((parts.late_max_error_N <= 0.03).sum()),
            confirmed=int(parts.confirmed_ms.notna().sum()),
            mean_confirmation_all_ms=parts.confirmed_ms.mean() if parts.confirmed_ms.notna().all() else None,
            **x[cols].mean().to_dict(),
        )
    )
save(pd.DataFrame(rows), "frozen.csv")
for h in ["E6", "E10"]:
    group = z[z["round"] == h]
    assert len(group) == 8
    for suffix in ["X", "Y"]:
        ids = group[group.block.str.contains("-" + suffix)]
        assert ids.initial_N.nunique() == 1 and set(ids.method) == {"A", "R", "S", "T"}
assert len(d["contrasts"]) == 20
act = pd.read_csv(here / "submissions.csv")
d["max_min_actions"] = [float(act.net_deg.min()), float(act.net_deg.max())]
assert len(act) == 28272 and (abs(act.written_deg - act.proposed_deg) < 1e-4).all()
assert int(((act.probe_deg.fillna(0)).abs() > 1e-4).sum()) == 70
assert f.pass_all.sum() == 25 and f.complete.sum() == 31
raw = json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
template = (here / "report.template.html").read_text(encoding="utf8")
assert template.count("__DATA__") == 1
(here / "Force-VLA_32抓真机结果.html").write_text(template.replace("__DATA__", raw), encoding="utf8")
