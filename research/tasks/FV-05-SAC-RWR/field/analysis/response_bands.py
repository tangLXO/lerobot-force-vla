"""Action template recovery using measured write timestamps and native observations only."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
site = here.parent / "B23-04"
writes = pd.read_csv(here / "submissions.csv")
ms = 1_000_000
results = []


def digest(p):
    """Hash a source file without editing it."""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def score(goal, t, f, on, off, tol):
    """Time the first persistent re-entry and measure the signed pre-probe bias."""
    e = abs(f - goal)
    width = np.diff(t)
    assert width.max() <= 10 * ms and width.min() > 0
    pre = (t >= on - 400 * ms) & (t < on)
    assert pre.any()
    was_steady = bool((e[pre] <= tol).all())
    prior = np.maximum(0, np.minimum(t[1:], on) - np.maximum(t[:-1], on - 400 * ms))
    assert prior.sum() == 400 * ms
    post = np.maximum(0, np.minimum(t[1:], off + 3000 * ms) - np.maximum(t[:-1], off))
    assert post.sum() == 3000 * ms
    after = (t >= off) & (t <= off + 3400 * ms)
    impact = (t > on) & (t <= off + 3400 * ms)
    was_steady = was_steady and bool((e[:-1][prior > 0] <= tol).all())
    began = None
    delay = None
    for time, err in zip(t[after], e[after], strict=True):
        if err > tol:
            began = None
        elif began is None:
            began = time
        elif time - began >= 400 * ms:
            if began - off <= 3000 * ms:
                delay = (began - off) / ms
            break
    if (e[impact] <= tol).all():
        delay = 0.0
    return {
        "pre_400ms_steady": was_steady,
        "pre_band": float(prior @ (e[:-1] <= tol) / (400 * ms)),
        "pre_bias_N": float(prior @ (f[:-1] - goal) / (400 * ms)),
        "post3_mae_N": float(post @ e[:-1] / (3000 * ms)),
        "post3_band": float(post @ (e[:-1] <= tol) / (3000 * ms)),
        "peak_error_N": float(e[impact].max()),
        "settled": delay is not None,
        "delay_ms": delay,
        "recovery_if_pre_steady": bool(delay is not None) if was_steady else None,
    }


for n in range(17, 25):
    base = site / f"F{n:03}"
    audit = base / "audit.json"
    assert digest(audit) == json.loads((base / "record.json").read_bytes())["audit"]
    r = json.loads(audit.read_bytes())
    raw = base / "physical-01/trace/raw_force.jsonl"
    assert digest(raw) == r["raw_sha256"] and r["probe"] == "hold" and not r["external_recovery"]
    a = writes[(writes.n == n) & (writes.probe_deg.abs() > 0.0001)]
    assert len(a) == 5 and set(a.stage) == {2}
    on = int(a.write_ns.iloc[0])
    off = int(a.write_ns.iloc[-1]) + 20 * ms
    rawdata = [json.loads(s) for s in raw.read_bytes().splitlines()]
    observations = [
        v
        for v in rawdata
        if v["arrival_timestamp_ns"] <= off + 3400 * ms and v["timestamp_ns"] >= on - 500 * ms
    ]
    assert all(v["is_valid"] and v["timestamp_ns"] <= v["arrival_timestamp_ns"] for v in observations)
    t = np.array([v["timestamp_ns"] for v in observations], dtype=np.int64)
    f = np.array(
        [0.5 * (v["values"]["left.normal_force"] + v["values"]["right.normal_force"]) for v in observations]
    )
    for tol in [0.25, 0.1, 0.03]:
        res = score(r["target_N"], t, f, on, off, tol)
        if tol == 0.25:
            ref = r["action_response"]
            assert res["settled"] == ref["recovered"] and res["delay_ms"] == ref["delay_ms"]
            assert abs(res["peak_error_N"] - ref["peak_error_N"]) < 1e-8
        results.append(
            dict(
                n=n,
                version=r["version"],
                sign=r["sign"],
                goal=r["target_N"],
                tol_N=tol,
                on_ns=on,
                off_ns=off,
                **res,
            )
        )
df = pd.DataFrame(results)
df.to_csv(here / "response_bands.csv", encoding="utf-8-sig", index=False)
print(df.groupby(["tol_N", "version"])[["pre_400ms_steady", "settled"]].sum().to_string())
print(
    df[df.tol_N == 0.03][
        ["n", "version", "pre_400ms_steady", "pre_band", "pre_bias_N", "post3_band", "delay_ms"]
    ]
    .round(4)
    .to_string(index=False)
)
