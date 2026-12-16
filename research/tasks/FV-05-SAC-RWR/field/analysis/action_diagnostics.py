"""Read only previously collected observations. No plant model, no Owner, no device session."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv05_smoke import probe

from lerobot.force_rl.fv05_data import Episode
from lerobot.force_rl.fv05_release import bound, read_json
from lerobot.force_student.fv04 import CONTRACT
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file

torch.set_num_threads(1)
out = Path(__file__).resolve().parent
site = out.parent / "B23-04"
nets = {}
for label in ["S0", "A6", "R6", "A10", "R10"]:
    weight = site / "inputs/S0.pt" if label == "S0" else site / "releases" / label / "policy.pt"
    if not weight.is_file():
        continue
    net = load_inference(weight, history_contract=CONTRACT)
    assert net.identity["sha256"] == sha256_file(weight)
    if label != "S0":
        assert net.origin["evidence"] == "physical"
    nets[label] = net.net
acc = []
for n in [3, 4, 5, 6, 7, 8, 17, 18, 19, 20, 21, 22, 23, 24]:
    d = site / f"F{n:03}"
    if not (d / "episode.pt").exists():
        continue
    r = read_json(d / "record.json")
    a = read_json(bound(d / "audit.json", r["audit"]))
    e = Episode.restore(
        torch.load(bound(d / "episode.pt", r["episode"]), map_location="cpu", weights_only=True)
    )
    assert e.evidence == "physical" and e.visible and e.uid == a["uid"]
    stage = np.searchsorted(e.utility.edges[1:-1], e.anchor, side="right")
    elapsed = (e.anchor - e.utility.edges[stage]) / 1.0e6
    goal = e.x[:, 8]
    err = e.x[:, 9]
    pred = {label: probe(net, e.x) for label, net in nets.items()}
    # A second calculation in raw degrees of this attempt's actual parent, without its added template.
    assert np.max(abs(pred[a["version"]] - e.mean)) < 0.00001
    tbl = pd.DataFrame(
        dict(
            n=n,
            stage=stage,
            elapsed_ms=elapsed,
            goal=goal,
            error_N=err,
            is_probe=e.attributed,
            actual_parent=a["version"],
            raw=e.mean,
            probe=e.perturb,
            submitted=e.sent,
            measured=e.x[:, 2],
            before=e.before,
            **pred,
        )
    )
    acc.append(tbl)
df = pd.concat(acc, ignore_index=True)
df.to_csv(out / "action_readback.csv", index=False, encoding="utf-8-sig")
report = []
for label in nets:
    if label == "S0":
        continue
    for group, sub in [
        ("initial", df[df.n <= 8]),
        ("A6", df[df.actual_parent == "A6"]),
        ("R6", df[df.actual_parent == "R6"]),
    ]:
        for goal in [2, 3]:
            b = sub[(sub.goal == goal) & (sub.elapsed_ms >= 1000) & (~sub.is_probe)]
            for name, view in [
                ("all", b),
                ("tight", b[b.error_N.abs() <= 0.03]),
                ("low", b[b.error_N >= 0.1]),
                ("high", b[b.error_N <= -0.1]),
            ]:
                if len(view) == 0:
                    continue
                diff = view[label] - view.S0
                report.append(
                    {
                        "policy": label,
                        "pool": group,
                        "goal_N": goal,
                        "zone": name,
                        "decisions": len(view),
                        "grasps": view.n.nunique(),
                        "mean_delta_deg": float(diff.mean()),
                        "median_delta_deg": float(diff.median()),
                        "rms_deg": float(np.sqrt((diff**2).mean())),
                        "more_open": float((diff < -0.0001).mean()),
                        "parent_med": float(view.S0.median()),
                        "new_med": float(view[label].median()),
                    }
                )
stats = pd.DataFrame(report)
stats.to_csv(out / "output_shift.csv", index=False, encoding="utf-8-sig")
print(
    stats[(stats.pool == "initial") & (stats.zone == "tight")][
        ["policy", "goal_N", "decisions", "median_delta_deg", "more_open", "parent_med", "new_med"]
    ]
    .round(5)
    .to_string(index=False)
)
print(
    stats[(stats.pool == "A6") & (stats.zone == "low") & (stats.goal_N == 2)].round(5).to_string(index=False)
)
