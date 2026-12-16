"""Repeat the preselected training-only drift diagnostic with new optimizer seeds."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from anchors import BASE, RET, SITE, Steady, data, metrics, predict
from fv05_publish import verified_batch

from lerobot.force_rl.fv05_learning import Config
from lerobot.force_rl.fv05_plan import training_batches
from lerobot.force_rl.fv05_release import bound, read_json
from lerobot.force_student.pilot_data import sha256_file


def run(route):
    """Run this route and save matched train-only diagnostics."""
    here = Path(__file__).resolve().parent
    dest = here / "seed_check"
    dest.mkdir(exist_ok=True)
    assert route in ("A", "R") and torch.cuda.is_available()
    slots = training_batches(route)[6]
    assert [s.number for s in slots] == list(range(3, 9))
    eps, missing, src = verified_batch(SITE, slots, "physical")
    assert len(eps) == 6 and not missing and all(e.visible == "AR" for e in eps)
    pub = SITE / "releases" / (route + "6")
    orig = read_json(bound(pub / "update.json", read_json(pub / "release.json")["update_sha256"]))
    c0 = Config(**orig["config"])
    levels = [0, 20] if route == "A" else [0, 200]
    x, late, probe = data(eps)
    steady = late & (abs(x[:, 9]) <= 0.03)
    assert steady.sum() == 3104 and probe.sum() == 30
    records = []
    for seed in (42, 43, 44):
        for mult in levels:
            y = {}
            rows = []
            for mode in ("real", "shuffle" if route == "A" else "equal"):
                cfg = replace(
                    c0, seed=seed, shuffle=mode == "shuffle", weight="equal" if mode == "equal" else "return"
                )
                key = f"{route}_{mode}_{mult}_{seed}"
                lam = mult * c0.retention
                if seed == 42:
                    f = here / "research_only" / f"{route}_{mode}_{mult}_all"
                    meta = read_json(f.with_suffix(".json"))
                    with np.load(f.with_suffix(".npz"), allow_pickle=False) as saved:
                        y[mode] = saved["prediction"]
                        ref = saved["initial"]
                    path = bound(f.with_suffix(".pt"), meta["record"]["checkpoint_sha256"])
                    assert meta["train"] == [e.uid for e in eps]
                    steps = meta["update"]
                else:
                    model = Steady(BASE, RET, cfg, "physical")
                    model.anchors(eps, lam)
                    steps = model.update(eps)
                    net = model.deployment()
                    ref = predict(model.deployment(previous=True), x)
                    y[mode] = predict(net, x)
                    path = dest / (key + ".pt")
                    torch.save(
                        {
                            "research_only": True,
                            "initial": sha256_file(BASE),
                            "sources": src,
                            "actor": net.state_dict(),
                            "config": vars(cfg),
                            "coefficient": lam,
                        },
                        path,
                    )
                    check = model.deployment(previous=True)
                    check.load_state_dict(torch.load(path, weights_only=True)["actor"])
                    np.testing.assert_array_equal(predict(check, x), y[mode])
                assert steps["new_valid"] == 5391 and steps["actor_steps"] == orig["actor_steps"]
                assert steps["q_steps"] == orig["q_steps"] and all(
                    v["changed"] for v in steps["change"].values()
                )
                rows.append(
                    dict(
                        route=route,
                        mode=mode,
                        coefficient=lam,
                        seed=seed,
                        key=key,
                        actor=steps["actor_steps"],
                        q=steps["q_steps"],
                        sha=sha256_file(path),
                        **metrics(x, late, y[mode], ref, probe),
                    )
                )
                print(key, round(rows[-1]["steady_rms"], 6), rows[-1]["low_open"], flush=True)
            delta = list(y.values())[0] - list(y.values())[1]
            for row in rows:
                row.update(
                    probe_gap=float(np.sqrt((delta[probe] ** 2).mean())),
                    steady_gap=float(np.sqrt((delta[steady] ** 2).mean())),
                )
            records.extend(rows)
            pd.DataFrame(records).to_csv(here / f"seeds_{route}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    run(sys.argv[1])
