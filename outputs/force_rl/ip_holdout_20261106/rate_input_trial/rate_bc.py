"""Experiment-only BC trial adding a causal native force rate to the relative state."""

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.data import prepare_data
from lerobot.force_rl.learner import load_policy, save_bc, train_bc

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from evaluate import BASE, FOLDERS, REPO, _predict, digest, load_holdout, relative  # noqa: E402
from native_identifiability import native_features  # noqa: E402

CK = OUT / "OFFLINE_ONLY_rate_bc.pt"
CONTRACT = {
    "schema": "experimental_relative_force_rate_native_v1",
    "source": "offline_representation_trial",
    "input_transform": "In the relative-force representation replace constant state[0] with native_features(obs)[1] in N/s, or zero only if no causal previous force is available.",
}


def write(path, obj):
    """Replace the experiment report only after JSON serialization succeeds."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf8")
    tmp.replace(path)


def rate_input(observation):
    """Replace the relative representation's constant with the current native force rate."""
    if observation is None:
        return None
    value = native_features(observation)
    transformed = relative(observation)
    transformed.state[0] = 0.0 if value is None else value[1]
    return transformed


def train(device):
    """Train from exactly the original episodes, target labels and optimizer configuration."""
    cfg = RLConfig.load(BASE / "config.json")
    source = json.loads((BASE / "data_report.json").read_bytes())
    roots = list(dict.fromkeys(x["root"] for x in source["episodes"]))
    prep = prepare_data(roots, observation_config=cfg.observation, action_scale=cfg.action)
    assert [x["episode_uid"] for x in prep.report["episodes"]] == [
        x["episode_uid"] for x in source["episodes"]
    ]
    counts = Counter()
    transformed = []
    for tick in prep.train:
        if tick.observation is not None:
            counts["observations"] += 1
            missing = native_features(tick.observation) is None
            counts["observations_missing_predecessor"] += int(missing)
            if tick.speed_deg_s is not None:
                counts["labels"] += 1
                counts["labels_missing_predecessor"] += int(missing)
        transformed.append(replace(tick, observation=rate_input(tick.observation)))
    assert counts["labels"] == 9584
    print("BC data prepared", counts, flush=True)
    started = time.monotonic()
    fit = train_bc(
        transformed,
        (),
        action_scale=cfg.action,
        model_config=cfg.model,
        config=cfg.bc,
        device=device,
        progress=lambda r: print(r, flush=True) if r["epoch"] % 10 == 0 else None,
    )
    save_bc(CK, fit, cfg.action, observation_contract=CONTRACT)
    write(
        OUT / "bc_training.json",
        {
            "schema": CONTRACT,
            "original_BC": str((BASE / "best.pt").relative_to(REPO)),
            "source_training_report_sha256": digest(BASE / "data_report.json"),
            "traced_input_function_sha256": digest(OUT.parent / "native_identifiability.py"),
            "original_train_episode_uids": [x["episode_uid"] for x in source["episodes"]],
            "original_train_run_uids": sorted({u for x in source["episodes"] for u in x["run_uids"]}),
            "model_config": asdict(cfg.model),
            "action": asdict(cfg.action),
            "bc": asdict(cfg.bc),
            "device": device,
            "raw_missing": dict(counts),
            "labelled_training_ticks": counts["labels"],
            "epochs": fit.metrics,
            "selected_epoch": fit.best_epoch,
            "elapsed_s": time.monotonic() - started,
            "sha256": digest(CK),
        },
    )


def score(path):
    """Evaluate every switch against the untouched I-P trajectory with no model feedback."""
    actor, norm, scale, contract = load_policy(path)
    assert contract["schema"] == CONTRACT["schema"]
    config = RLConfig.load(BASE / "config.json")
    assert scale == config.action and actor.config == config.model
    training = json.loads((OUT / "bc_training.json").read_bytes())
    assert set(training["original_train_run_uids"]).isdisjoint(
        load_holdout(folder)[0]["run_uid"] for folder in FOLDERS
    )
    main_baseline = json.loads((OUT.parent / "report.json").read_bytes())
    report = {
        "schema": contract,
        "checkpoint": path.name,
        "sha256": digest(path),
        "scope": "New representation trial. Four single real I-P steps are evaluation-only; this BC only saw six older episodes.",
        "states": {
            "force_rate_train_mean": norm.state_mean[0],
            "force_rate_train_scale": norm.state_scale[0],
        },
        "steps": [],
    }
    for folder, change in (
        (FOLDERS[0], (5.0, 3.0)),
        (FOLDERS[1], (3.0, 7.0)),
        (FOLDERS[1], (7.0, 10.0)),
        (FOLDERS[1], (10.0, 1.0)),
    ):
        meta, ticks = load_holdout(folder, change)
        t = np.array([(v.anchor_ns - meta["switch_anchor_ns"]) / 1e9 for v in ticks])
        ip = np.array([v.submitted_speed_deg_s for v in ticks])
        f = np.array([v.measured_force_N for v in ticks])
        features = [native_features(v.observation) for v in ticks]
        predictions = _predict(ticks, (actor, norm, scale, rate_input))
        baseline = next(
            x
            for x in main_baseline["runs"] + main_baseline["rising_steps_same_second_session"]
            if (x["evidence"]["from_target_N"], x["evidence"]["target_N"]) == change
        )
        intervals = {"first_second": t < 1, "last_second": t > t[-1] - 1.0}
        in_band = np.flatnonzero(abs(f - change[1]) <= 0.1)
        if len(in_band):
            intervals["after_first_entry"] = t >= t[in_band[0]]
        step = {
            "from_N": change[0],
            "to_N": change[1],
            "run_uid": meta["run_uid"],
            "switch_tick": meta["switch_tick"],
            "ip_first": float(ip[0]),
            "first_rate_N_s": features[0][1] if features[0] else None,
            "pred_first": float(predictions[0]),
            "missing_predecessor": sum(v is None for v in features),
            "count": len(t),
            "true_first_band_s": float(t[in_band[0]]) if len(in_band) else None,
            "intervals": {},
        }
        for name, idx in intervals.items():
            err = predictions[idx] - ip[idx]
            step["intervals"][name] = {
                "count": int(idx.sum()),
                "ip_mean": float(ip[idx].mean()),
                "pred_mean": float(predictions[idx].mean()),
                "mae": float(abs(err).mean()),
                "bias": float(err.mean()),
                "policy_open_given_ip_positive": int(((predictions[idx] < 0) & (ip[idx] > 0)).sum()),
                "policy_close_given_ip_negative": int(((predictions[idx] > 0) & (ip[idx] < 0)).sum()),
            }
        step["samples"] = []
        for offset in (0, 0.2, 0.3, 0.5, 1.0):
            i = int(np.argmin(abs(t - offset)))
            step["samples"].append(
                {
                    "time": float(t[i]),
                    "force_N": float(f[i]),
                    "ip": float(ip[i]),
                    "prediction": float(predictions[i]),
                }
            )
        if "samples" in baseline:
            step["absolute_bc_ref"] = {
                "first": baseline["samples"]["nearest_0s"]["policy"]["abs_bc"],
                "first_second_mae": baseline["policies"]["abs_bc"]["first_second"]["mae"],
            }
        else:
            b = baseline["policies"]["abs_bc"]
            step["absolute_bc_ref"] = {"first": b["first_deg_s"], "first_second_mae": b["mae"]}
        report["steps"].append(step)
        print(
            change,
            "first",
            step["pred_first"],
            "first_s mae",
            step["intervals"]["first_second"]["mae"],
            "last_s mae",
            step["intervals"]["last_second"]["mae"],
            flush=True,
        )
    write(OUT / ("bc_holdout.json" if path == CK else "sac_holdout.json"), report)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args.add_argument("--evaluate", type=Path)
    opts = args.parse_args()
    torch.set_num_threads(2)
    if opts.evaluate is not None:
        score(opts.evaluate)
    else:
        train(opts.device)
        score(CK)
