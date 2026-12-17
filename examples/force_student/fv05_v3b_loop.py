"""Small development check: the existing FV04 simulated contact and servo, new actions every tick."""

from __future__ import annotations

import numpy as np
from fv04_fast import first_dwell, run
from fv05_sim import scenario

from lerobot.force_rl.fv05_v3b.common import save, table
from lerobot.force_student.fv04 import features


def paired_loop(actor, *, seed: int):
    """Use 24 paired hypothetical contacts, never logged actions' realized future forces."""
    cases = tuple(
        scenario(key, seed + j, split="development", target=goal)
        for j in range(6)
        for key in ("X", "Y")
        for goal in (2.0, 3.0)
    )
    stats, trace = run(cases, lambda b: actor.predict(features(b)), trace=True)
    force = trace["raw"].astype(float)
    error = force.mean(2) - stats.goal_N.to_numpy()[:, None]
    valid = trace["valid"]
    t = first_dwell((abs(error) <= 0.10) & valid)
    result = []
    for i, c in enumerate(cases):
        row = stats.iloc[i]
        late = valid[i, -800:].all()
        result.append(
            {
                "contact": row.contact,
                "scenario": i,
                "seed": c.trial.seed,
                "target_N": c.trial.target_n,
                "T10_ms": (int(t[i]) + 1) * 2.5 if t[i] >= 0 else None,
                "cap_ms": (int(t[i]) + 1) * 2.5 if t[i] >= 0 else 3000.0,
                "lost": bool(row.low_pair),
                "stop": bool(row.stops),
                "overshoot_N": max(0.0, float(error[i, valid[i]].max())) if valid[i].any() else None,
                "late_mae_N": float(abs(error[i, -800:]).mean()) if late else None,
                "late_band03": float((abs(error[i, -800:]) <= 0.03).mean()) if late else None,
            }
        )
    keys = ("cap_ms", "late_mae_N", "overshoot_N", "late_band03")
    summary = {
        k: float(np.mean(vals)) if (vals := [v[k] for v in result if v[k] is not None]) else None
        for k in keys
    }
    summary.update(
        n=len(cases),
        missing=sum(r["T10_ms"] is None for r in result),
        incomplete=sum(r["late_mae_N"] is None for r in result),
        failed=sum(r["lost"] or r["stop"] for r in result),
    )
    return summary, result


def screen(out, policies, *, seed=17340, name="development"):
    cases, summary = [], {}
    for key, policy in policies.items():
        summary[key], detail = paired_loop(policy, seed=seed)
        cases.extend(dict(policy=key, **row) for row in detail)
    table(out / f"sim_{name}.csv", cases)
    save(out / f"sim_{name}.json", summary)
    return summary
