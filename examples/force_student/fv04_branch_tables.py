"""Compare whole-trajectory outcomes of symmetric action changes within identical simulation prefixes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fv04_branches import ARMS_CF, VARIANTS
from fv04_panel import check, emit, read

from lerobot.force_student.pilot_data import sha256_file

OUTCOMES = [
    "window_pass",
    "band",
    "mae_N",
    "overshoot_N",
    "travel_deg",
    "complete",
    "low_pair",
    "stops",
    "recovered",
    "steady_end",
    "terminal_plan_N",
    "reversals",
    "triggered",
    "peak_N",
    "missing_ms",
]
COUNTS = [
    "offered",
    "reached",
    "changed",
    "gain",
    "harm",
    "better",
    "worse",
    "new_stop",
    "new_cut",
    "saved_cut",
    "recovery_pair",
    "rescued",
    "broken",
    "quiet_false",
    "scored",
]
DIFF = ["d_" + m for m in OUTCOMES]


def changes(z):
    z = z[z.rule != "baseline"].copy()
    z["offered"] = True
    z["gain"] = z.window_pass & ~z.b_window_pass
    z["harm"] = ~z.window_pass & z.b_window_pass
    z["better"] = (z.band - z.b_band) > 1e-8
    z["worse"] = (z.b_band - z.band) > 1e-8
    z["new_stop"] = z.stops & ~z.b_stops
    z["new_cut"] = z.low_pair & ~z.b_low_pair
    z["saved_cut"] = ~z.low_pair & z.b_low_pair
    z["recovery_pair"] = z.eligible & z.b_eligible
    z["rescued"] = z.recovery_pair & z.recovered & ~z.b_recovered
    z["broken"] = z.recovery_pair & ~z.recovered & z.b_recovered
    z["quiet_false"] = z.reached & (z.event == "none")
    z["scored"] = z.reached & z.at_ms.ge(z.b_trigger_ms)
    for col in OUTCOMES:
        z["d_" + col] = z[col].astype(float) - z["b_" + col].astype(float)
    # A post-cut diagnostic action cannot improve the primary score. Do not count it as an opportunity.
    check(not ((z.gain | z.harm | z.better | z.worse) & ~z.reached).any(), "post-cut credit")
    z.loc[~z.reached, DIFF] = 0
    z.loc[~z.reached, ["new_stop", "new_cut", "saved_cut", "rescued", "broken", "recovery_pair"]] = False
    z["stage"] = z.event.str.split("_").str[0].replace({"none": "normal", "out": "post", "in": "post"})
    z["lead_bin"] = pd.cut(
        z.lead, [-np.inf, 0, 1.5, 4, np.inf], labels=["nonpositive", "0_to_1.5", "1.5_to_4", "over_4"]
    )
    z["error_bin"] = pd.cut(
        z.error,
        [-np.inf, -0.25, 0.25, 0.75, 1.5, np.inf],
        labels=["over", "inside", "small", "medium", "large"],
    )
    z["trend"] = pd.cut(
        z["diff"], [-np.inf, -0.45, 0.04, 0.25, np.inf], labels=["drop", "flat", "rise", "fast_rise"]
    )
    return z


def totals(z, extra):
    keys = ["split", "arm", "rule", "step", *extra]
    g = z.groupby(keys, observed=True)
    t = pd.concat(
        [
            g[COUNTS].sum(),
            g[DIFF].sum(),
            g.contact.nunique().rename("profiles"),
            g.at_ms.median().rename("at_ms"),
        ],
        axis=1,
    )
    t["net"] = t.gain - t.harm
    t["net_pp"] = 100 * t.net / t.offered
    t["paired_net_pp"] = 100 * t.net / t.reached.replace(0, np.nan)
    t["ms_per_start"] = t.d_band * 3000 / t.offered
    t[DIFF] = t[DIFF].div(t.reached.replace(0, np.nan), axis=0)
    t["ms_per_hit"] = t.d_band * 3000
    return t.reset_index()


def report(root, out):
    out.mkdir(parents=True, exist_ok=False)
    index = read(root / "index.json")
    check(index["protocol"] == sha256_file(root / "protocol.json"), "branch protocol")
    checks = {(r["arm"], r["fit"], r["contact"]) for r in index["records"]}
    check(
        len(checks) == len(index["records"]) and checks == {(m, s, i) for m, s in ARMS_CF for i in range(48)},
        "branch ledger",
    )
    tables = {
        "all": [],
        "seeds": [],
        "profiles": [],
        "conditions": [],
        "events": [],
        "stage": [],
        "state": [],
    }
    for m in sorted({v[0] for v in ARMS_CF}):
        frames = []
        for r in index["records"]:
            if r["arm"] == m:
                p = root / r["file"]
                check(sha256_file(p) == r["sha256"] and r["rows"] == 96 * len(VARIANTS), str(p))
                frames.append(pd.read_parquet(p))
        z = changes(pd.concat(frames, ignore_index=True))
        tables["all"].append(totals(z, []))
        tables["seeds"].append(totals(z, ["fit"]))
        tables["profiles"].append(totals(z, ["contact"]))
        tables["stage"].append(totals(z, ["stage"]))
        tables["conditions"].append(totals(z, ["family", "speed"]))
        tables["events"].append(totals(z, ["event"]))
        for key in ("lead_bin", "error_bin", "trend", "age_ms"):
            rows = totals(z[z.reached], [key]).rename(columns={key: "value"})
            tables["state"].append(rows.assign(variable=key))
        print(m, len(z), flush=True)
    for key, frames in tables.items():
        emit(pd.concat(frames, ignore_index=True), out / f"{key}.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    report(**vars(p.parse_args()))
