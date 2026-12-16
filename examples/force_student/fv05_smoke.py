"""First no-device train -> export -> independent deployment replay -> closed-loop score."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import save_json
from fv05_sim import SIM_TEMPLATE, holdout, opportunities, simulate, specifications

from lerobot.force_rl.fv05_data import WIRE, Episode
from lerobot.force_rl.fv05_learning import Config, Learner
from lerobot.force_rl.fv05_plan import training_batches
from lerobot.force_student.fv04 import CONTRACT
from lerobot.force_student.fv04_ds42 import DS_ID
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file


def wire(x, before, action):
    """Same previous reference, measured angle and static FV04 limits, then float32 radians."""
    target = before + np.clip(action, -3000 * x[:, 4], 3000 * x[:, 4])
    q = np.clip(target, np.maximum(-270.0, x[:, 2] - 100.0), np.minimum(0.0, x[:, 2] + 100.0))
    return np.rad2deg(np.deg2rad(q).astype("<f4").astype(float))


def probe(actor, x):
    """Use the deployment batch size (one decision) to check bitwise equality."""
    return np.array([actor.predict(z[None])[0] for z in x])


def reload_and_score(data, out):
    ref = np.load(out / "probes.npz", allow_pickle=False)
    x, before = ref["x"], ref["before"]
    meta = json.loads((out / "updates.json").read_bytes())
    scores = []
    reloads = {}
    hold = holdout(501000, 12)
    for name in ("S0", "T", "A", "R"):
        net = None
        if name != "T":
            path = data / "S0.pt" if name == "S0" else out / f"{name}.pt"
            loaded = load_inference(path, history_contract=CONTRACT)
            sha = DS_ID["sha256"] if name == "S0" else meta[name]["sha256"]
            net = loaded.net
            y = probe(net, x)
            if loaded.identity["sha256"] != sha or any(p.requires_grad for p in net.parameters()):
                raise ValueError("Changed deployment checkpoint")
            np.testing.assert_array_equal(y, ref[name])
            q = wire(x, before, y)
            np.testing.assert_array_equal(q, ref[name + "_submit"])
            delta = abs(q - ref["S0_submit"])
            reloads[name] = {
                "sha256": sha,
                "n": len(x),
                "reload_max_deg": float(np.max(abs(y - ref[name]))),
                "simulated_submit_reload_max_deg": float(np.max(abs(q - ref[name + "_submit"]))),
                "changed_wire": int((delta > WIRE).sum()),
                "bit_changes": int((delta > 0).sum()),
                "mean_abs_deg": float(abs(y - ref["S0"]).mean()),
                "max_abs_deg": float(abs(y - ref["S0"]).max()),
            }
        df, _, _ = simulate(net, hold)
        df["method"] = name
        scores.append(df)
    table = pd.concat(scores, ignore_index=True)
    table.to_csv(out / "frozen_sim.csv", index=False)
    report = {
        "pid": os.getpid(),
        "reload": reloads,
        "mean_sim_ms": table.groupby("method").score_ms.mean().to_dict(),
    }
    save_json(out / "reload.json", report)
    print(json.dumps(report), flush=True)


def smoke(data, out):
    out.mkdir(parents=True, exist_ok=False)
    index = json.loads((data / "index.json").read_bytes())
    if any(sha256_file(data / k) != v for k, v in index.items()):
        raise ValueError("Input mismatch")
    raw = torch.load(data / "history.pt", weights_only=True, map_location="cpu")
    history = [Episode.restore(v) for v in raw if v["parent"] == DS_ID["sha256"]]
    x = np.concatenate([e.x for e in history])
    before = np.concatenate([e.before for e in history])
    s0 = load_inference(data / "S0.pt", history_contract=CONTRACT).net
    template = SIM_TEMPLATE
    samples = opportunities(training_batches("A")[6], 42)
    df, episodes, raw = simulate(s0, samples, parent=DS_ID["sha256"], capture=True)
    df.to_csv(out / "shared.csv", index=False)
    np.savez_compressed(out / "shared.npz", **raw)
    save_json(out / "cases.json", specifications(samples))
    updates = {}
    probes = {"x": x, "before": before, "S0": probe(s0, x)}
    for route in "AR":
        learner = Learner(
            data / "S0.pt", data / "retention.npz", Config(route, template.half_width), "simulation"
        )
        stats = learner.update(episodes, steps=32)
        if not all(v["changed"] > 0 for v in stats["change"].values()):
            raise ValueError("A trainable layer failed to update")
        probes[route] = probe(learner.actor, x)
        stats["sha256"] = learner.export(out / f"{route}.pt", 6)
        print(route, stats["sha256"], stats["q_steps"], stats["actor_steps"], flush=True)
        updates[route] = stats
    save_json(out / "updates.json", updates)
    for key in ("S0", "A", "R"):
        probes[key + "_submit"] = wire(x, before, probes[key])
    np.savez(out / "probes.npz", **probes)
    subprocess.run([sys.executable, __file__, "--reload", "--data", str(data), "--out", str(out)], check=True)
    if json.loads((out / "reload.json").read_bytes())["pid"] == os.getpid():
        raise ValueError("No independent process")
    save_json(
        out / "complete.json",
        {
            "pid": os.getpid(),
            "command": sys.argv,
            "inputs": index,
            "files": {p.name: sha256_file(p) for p in out.iterdir()},
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    (reload_and_score if args.reload else smoke)(args.data, args.out)
