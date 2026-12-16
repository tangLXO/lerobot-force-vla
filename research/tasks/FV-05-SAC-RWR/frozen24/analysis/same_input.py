"""Same-input readback on this batch's four actual S0 trajectories, without rollout or fitting."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv05_history import recording, student_stream

from lerobot.force_rl.fv05_release import bound, read_json
from lerobot.force_rl.fv05_retest import ACTORS, A, R
from lerobot.force_student.fv04 import CONTRACT
from lerobot.force_student.inference import load_inference

torch.set_num_threads(1)
here = Path(__file__).resolve().parent
site = here.parent / "F24-01"
evidence = read_json(here / "evidence.json")
assert evidence["complete"] and evidence["actors"] == ACTORS
nets = {
    v: load_inference(bound(site / "inputs" / (v + ".pt"), sha), history_contract=CONTRACT)
    for v, sha in ACTORS.items()
}
results = []
for row in evidence["records"]:
    if row["policy"] != ACTORS["S0"]:
        continue
    folder = site / f"F{row['n']:03}" / "physical-01"
    events, raw, guard, info = recording(folder)
    assert info["identity"]["evidence"]["run_uid"] == row["run"]
    x, active, n = student_stream(events, raw, info, nets["S0"])
    assert n == len(active) == len(x) > 0
    preds = {v: np.array([net.net.predict(r[None])[0] for r in x]) for v, net in nets.items()}
    np.testing.assert_allclose(
        preds["S0"], [a["student_prediction"]["fv05"]["mean_deg"] for a in active], rtol=0, atol=1e-7
    )
    edges = info["score"]["primary"]["segments"]
    times = np.array(
        [(a["decision_anchor_ns"] - edges[a["target_version"]]["start_ns"]) / 1e6 for a in active]
    )
    steady = (times >= 1000) & (np.abs(x[:, 9]) <= 0.03)
    for target in (2.0, 3.0):
        take = (x[:, 8] == target) & steady
        assert take.any()
        for label in ("A6", A, "R6", R):
            gap = (preds[label] - preds["S0"])[take]
            results.append(
                {
                    "n": row["n"],
                    "policy": label,
                    "goal_N": target,
                    "count": int(take.sum()),
                    "signed_deg": float(np.mean(gap)),
                    "median_deg": float(np.median(gap)),
                    "rms_deg": float(np.sqrt((gap**2).mean())),
                    "more_open": float((gap < -0.0001).mean()),
                }
            )
frame = pd.DataFrame(results)
assert frame.n.nunique() == 4 and len(frame) == 32
frame.to_csv(here / "same_input.csv", index=False, encoding="utf-8-sig")
print(frame.groupby(["policy", "goal_N"])[["median_deg", "rms_deg", "more_open"]].mean().round(6).to_string())
