"""Independent-process candidate readback and a non-executable comparison design."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from anchors import BASE, SITE
from fv05_publish import verified_batch

from lerobot.force_rl.fv05_learning import clone_s0, layer_report
from lerobot.force_rl.fv05_plan import training_batches
from lerobot.force_rl.fv05_release import bound, read_json
from lerobot.force_student.pilot_data import sha256_file

here = Path(__file__).resolve().parent
s0 = clone_s0(BASE).eval().requires_grad_(False)
torch.set_num_threads(1)
chosen = {}
for route, mult in (("A", 20), ("R", 200)):
    episodes, missing, sources = verified_batch(SITE, training_batches(route)[6], "physical")
    assert not missing and all(e.visible == "AR" for e in episodes)
    key = f"{route}_real_{mult}_all"
    prefix = here / "research_only" / key
    meta = read_json(prefix.with_suffix(".json"))
    path = bound(prefix.with_suffix(".pt"), meta["record"]["checkpoint_sha256"])
    states = torch.load(path, map_location="cpu", weights_only=True)
    assert states["research_only"] and states["train"] == [e.uid for e in episodes]
    assert not states["held_out"] and states["config"] == meta["parameters"]
    actor = clone_s0(BASE).eval().requires_grad_(False)
    actor.load_state_dict(states["actor"], strict=True)
    changes = layer_report(s0, actor)
    assert len(changes) == 6 and all(z["changed"] > 0 for z in changes.values())
    x = np.concatenate([e.x for e in episodes])
    original = np.concatenate([e.mean for e in episodes])
    cal = np.array([actor.predict(r[None])[0] for r in x])
    assert len(cal) == 5391 and np.isfinite(cal).all()
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as saved:
        err = float(abs(saved["prediction"] - cal).max())
        assert err < 1e-5 and saved["probe"].sum() == 30
    seeds = pd.read_csv(here / f"seeds_{route}.csv")
    fit = seeds[seeds["mode"] == "real"]
    assert set(fit.seed) == {42, 43, 44} and len(fit) == 6
    diag = fit[fit.coefficient > 0]
    orig = fit[fit.coefficient == 0]
    assert all(diag.steady_rms.to_numpy() < orig.steady_rms.to_numpy())
    chosen[route] = {
        "key": key,
        "research_only": True,
        "real_rollouts": 0,
        "s0": sha256_file(BASE),
        "sha256": sha256_file(path),
        "sources": sources,
        "changes": changes,
        "coefficient": states["coefficient"],
        "states": len(cal),
        "pred_vs_saved_batch_max_deg": err,
        "original_action_changes": int((abs(cal - original) > 0.0001).sum()),
        "optimizer_seeds": diag.seed.tolist(),
        "low_open": diag.low_open.tolist(),
        "low_open_before": orig.low_open.tolist(),
        "steady_before": orig.steady_rms.tolist(),
        "steady_after": diag.steady_rms.tolist(),
        "relative_reward_contrast": float(diag.probe_gap.mean() / orig.probe_gap.mean()),
    }
    print(key, "batch1_vs_vector", err, "changed", chosen[route]["original_action_changes"])
(here / "candidates.json").write_text(json.dumps(chosen, indent=2, allow_nan=False), encoding="utf8")

# Two reversed blocks per order. Each policy appears once in each block.
runs = []
programs = ["2-3-2", "3-2-3", "2-3-2", "3-2-3"]
seq = ["T", "S0", "A6", "R6", chosen["A"]["key"], chosen["R"]["key"]]
rng = np.random.default_rng(20261216)
left = rng.permutation(seq).tolist()
right = rng.permutation(seq).tolist()
for block, line in enumerate([left, right, left[::-1], right[::-1]]):
    assert sorted(line) == sorted(seq)
    for rank, name in enumerate(line):
        runs.append(
            {
                "status": "DRAFT_ONLY",
                "study": "fixed_compare_only",
                "block": block + 1,
                "order": rank + 1,
                "targets_N": programs[block],
                "seconds": "5-5-8",
                "policy": name,
                "exploration": False,
                "training": False,
                "authorized": False,
            }
        )
schedule = pd.DataFrame(runs)
assert schedule.groupby(["policy", "targets_N"]).order.sum().eq(7).all()
schedule.to_csv(here / "candidate_compare_draft.csv", index=False, encoding="utf-8-sig")
