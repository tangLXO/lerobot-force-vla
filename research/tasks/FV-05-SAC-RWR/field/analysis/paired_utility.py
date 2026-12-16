"""Attribution diagnostics on measured training pairs. Never fit a reward to frozen grasp results."""

import json
from pathlib import Path

import pandas as pd
import torch

from lerobot.force_rl.fv05_data import Episode, matched
from lerobot.force_rl.fv05_release import bound

here = Path(__file__).resolve().parent
site = here.parent / "B23-04"


def episode(n):
    """Load only a training episode bound to a physical grasp."""
    base = site / f"F{n:03}"
    rec = json.loads((base / "record.json").read_bytes())
    assert rec["slot"]["learn"] and rec["evidence"] == "physical"
    return Episode.restore(
        torch.load(bound(base / "episode.pt", rec["episode"]), map_location="cpu", weights_only=True)
    )


def sign(delta):
    """Translate the signed score gap using the registered tie width."""
    return "tie" if abs(delta) < 0.003 else ("+" if delta > 0 else "-")


rows = []
for i in (3, 5, 7, 17, 19, 21, 23):
    pair = sorted([(n, episode(n)) for n in (i, i + 1)], key=lambda z: z[1].sign, reverse=True)
    (pi, p), (mi, m) = pair
    assert p.sign == 1 and m.sign == -1
    rel, returns = matched(p, m)
    k = p.utility.probe
    until = min(int(e.utility.samples(k)[0][-1] - e.utility.edges[k]) for e in (p, m))
    v = []
    for e in (p, m):
        a = e.utility
        record = a.component(k, after=rel, until=until)[0]
        assert abs(record["utility"] - returns[len(v)]) < 1e-9
        # Leave the registered B/C/S definitions untouched. Change the scoring endpoint only.
        short = a.component(k, after=rel, until=int(max(1e9, rel) + 1e9))[0]
        v.append((record, short))
    positive, negative = v[0][0], v[1][0]
    transient = None
    if k < 2:
        transient = (positive["build"] + positive["quality"] - negative["build"] - negative["quality"]) / 2
    start_diff = float(p.x[p.attributed][0, 9] - m.x[m.attributed][0, 9])
    sdelta = v[0][1]["utility"] - v[1][1]["utility"]
    diff = returns[0] - returns[1]
    rows.append(
        {
            "plus": pi,
            "minus": mi,
            "pair": p.pair,
            "route": p.visible,
            "stage": k,
            "parent": p.parent,
            "goal": p.x[p.attributed][0, 8],
            "initial_error_plus_minus_N": start_diff,
            "common_ms": rel / 1e6,
            "until_ms": until / 1e6,
            "build_delta": positive.get("build", 0) - negative.get("build", 0) if k < 2 else None,
            "quality_delta": positive.get("quality", 0) - negative.get("quality", 0) if k < 2 else None,
            "steady_delta": positive["steady"] - negative["steady"],
            "transient_only": transient,
            "signed_original": diff,
            "selected": sign(diff),
            "short_signed": sdelta,
            "short_selected": sign(sdelta),
            "transient_selected": sign(transient) if transient is not None else None,
        }
    )
df = pd.DataFrame(rows)
df.to_csv(here / "paired_utility.csv", index=False, encoding="utf-8-sig")
print(
    df[
        [
            "plus",
            "minus",
            "goal",
            "initial_error_plus_minus_N",
            "build_delta",
            "quality_delta",
            "steady_delta",
            "signed_original",
            "short_signed",
            "selected",
            "short_selected",
            "transient_selected",
        ]
    ]
    .round(4)
    .to_string(index=False)
)
