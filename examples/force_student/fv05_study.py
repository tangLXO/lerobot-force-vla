"""Parallel FV05 simulations. Each job owns one optimizer, RNG, replay and immutable export directory."""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fv04_bench import save_json
from fv05_sim import SIM_TEMPLATE, holdout, opportunities, simulate, specifications
from fv05_smoke import wire

from lerobot.force_rl.fv05_data import WIRE
from lerobot.force_rl.fv05_learning import Config, Learner
from lerobot.force_rl.fv05_plan import RELEASES, training_batches
from lerobot.force_student.fv04 import CONTRACT
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file


def grid():
    """Equal main tuning opportunities. Do not select a shuffled or inverted control."""
    settings = {}
    for (rate, freq), lr in itertools.product(((0.5, 4), (0.5, 2), (0.5, 1), (1.0, 1)), (3, 10, 30)):
        settings[f"A_q{int(rate * 10)}_f{freq}_lr{lr}"] = Config(
            "A", 0.1, q_per_transition=rate, actor_interval=freq, actor_lr=lr * 1e-6
        )
    for steps, memory, lr in itertools.product((8, 32, 64), (0, 6), (10, 30)):
        settings[f"R_n{steps}_m{memory}_lr{lr}"] = Config(
            "R", 0.1, r_steps=steps, replay_pairs=memory, actor_lr=lr * 1e-6
        )
    for name in ("A_q5_f4_lr10", "A_q10_f1_lr10"):
        settings["control_" + name] = replace(settings[name], shuffle=True)
    for name in ("equal", "reverse"):
        settings["control_R_" + name] = replace(settings["R_n32_m6_lr10"], weight=name)
    return settings


def environment(data):
    inputs = json.loads((data / "index.json").read_bytes())
    if any(sha256_file(data / k) != v for k, v in inputs.items()):
        raise ValueError("Altered study inputs")
    return inputs


def load_actor(path):
    return load_inference(path, history_contract=CONTRACT).net


def measures(algorithm, table, n):
    table = table.copy()
    table["method"] = algorithm
    table["opportunities"] = n
    return table


def flatten(stats):
    return {k: v for k, v in stats.items() if not isinstance(v, (dict, list))}


def one_job(job):
    torch.set_num_threads(1)
    name, c, data, out, upto, eval_seed, n_dev, verbose, independent, template = job
    t0 = time.perf_counter()
    base = out / name / str(c.seed)
    base.mkdir(parents=True, exist_ok=False)
    spec = asdict(c)
    save_json(base / "config.json", spec)
    learner = Learner(data / "S0.pt", data / "retention.npz", c, "simulation")
    batches = training_batches(c.route)
    val = holdout(eval_seed, n_dev)
    old = learner.s0
    training, results, rows = [], [], []
    for n in RELEASES:
        if n > upto:
            break
        path = base / f"{c.route}{n}"
        path.mkdir()
        samples = opportunities(batches[n], c.seed, independent=independent)
        df, eps, trace = simulate(
            old, samples, parent=learner.parent, version=learner.version, template=template, capture=True
        )
        df["actual_parent"] = learner.parent
        df["actual_version"] = learner.version
        df["valid_transitions"] = [next((e.valid_count for e in eps if e.uid == u), 0) for u in df.uid]
        df["attributed"] = [next((int(e.attributed.sum()) for e in eps if e.uid == u), 0) for u in df.uid]
        training.append(measures(c.route, df, n))
        if verbose:
            np.savez_compressed(path / "trace.npz", **trace)
            save_json(path / "cases.json", specifications(samples))
        diag = learner.predict_batch(eps)
        if eps:
            update = learner.update(eps)
        else:
            learner.round += 1
            update = {
                "skipped": "no qualified submission",
                "actor_steps": 0,
                "q_steps": 0,
                "eligible": 0,
                "new_valid": 0,
                "version": learner.version,
                "parent": learner.parent,
            }
        update.update(diag, opportunities=n, offered=len(samples), seed=c.seed, configuration=name)
        if update["actor_steps"]:
            if not all(v["changed"] for v in update["change"].values()):
                raise ValueError("No full-network actor update")
            update["sha256"] = learner.export(path / "policy.pt", n)
            old = load_actor(path / "policy.pt")
            probe = np.concatenate([e.x for e in eps])
            before = np.concatenate([e.before for e in eps])
            pred = old.predict(probe)
            np.testing.assert_array_equal(pred, learner.actor.predict(probe))
            change = abs(wire(probe, before, pred) - wire(probe, before, learner.old.predict(probe)))
            update.update(
                changed_wire=int((change > WIRE).sum()),
                wire_n=len(pred),
                mean_wire_deg=float(change.mean()),
                max_wire_deg=float(change.max()),
                actual_version=n,
            )
        else:
            update.update(sha256=learner.parent, actual_version=learner.version)
        if verbose or n == upto:
            learner.checkpoint(path / "resume.pt")
            update["resume_sha256"] = sha256_file(path / "resume.pt")
        if n in (6, 10, 14, 30, 50, 100) or verbose:
            val_table, _, _ = simulate(old, val)
            val_table["actual_version"] = learner.version
            val_table["sha256"] = learner.parent
            results.append(measures(c.route, val_table, n))
            update.update(
                mean_ms=float(val_table.score_ms.mean()),
                pass_rate=float(val_table.field_band_pass.mean()),
                complete=float(val_table.complete.mean()),
                over_N=float(val_table.peak_over_N.mean()),
                peak_N=float(val_table.peak_N.max()),
                mae_N=float(val_table.observed_N.mean()),
            )
        save_json(path / "update.json", update)
        rows.append(flatten(update))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(base / "updates.csv", index=False)
    pd.concat(training, ignore_index=True).to_csv(base / "train.csv", index=False)
    pd.concat(results, ignore_index=True).to_csv(base / "dev.csv", index=False)
    save_json(
        base / "done.json",
        {
            "seconds": time.perf_counter() - t0,
            "pid": os.getpid(),
            "sha256": learner.parent,
            "cumulative_actor": learner.a_steps,
            "cumulative_q": learner.q_steps,
        },
    )
    return name, c.seed, round(metrics.mean_ms.mean(), 3), round(time.perf_counter() - t0, 2)


def study(
    data,
    out,
    configs,
    *,
    seeds,
    upto,
    eval_seed,
    n_dev,
    workers,
    verbose=False,
    independent=False,
    template=SIM_TEMPLATE,
):
    """Independent workers with one Torch thread each. Baselines see exactly the same scenarios."""
    if upto not in RELEASES or len(set(seeds)) != len(seeds) or set(configs) == set():
        raise ValueError("Invalid opportunities or seeds")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    inputs = environment(data)
    source = Path(__file__).resolve().parents[2]
    code = {
        str(p.relative_to(source)): sha256_file(p)
        for d in ("src/lerobot/force_rl", "examples/force_student", "src/lerobot/force_student")
        for p in (source / d).glob("fv05*.py")
    }
    registry = {
        "configs": {k: asdict(v) for k, v in configs.items()},
        "inputs": inputs,
        "seeds": seeds,
        "upto": upto,
        "eval_seed": eval_seed,
        "n_dev": n_dev,
        "workers": workers,
        "verbose": verbose,
        "independent": independent,
        "template": asdict(template),
        "code": code,
        "torch": str(torch.__version__),
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
        "command": sys.argv,
        "physical": False,
    }
    save_json(out / "study.json", registry)
    val = holdout(eval_seed, n_dev)
    save_json(out / "cases.json", specifications(val))
    base = []
    for name, actor in (("S0", load_actor(data / "S0.pt")), ("T", None)):
        table, _, _ = simulate(actor, val)
        base.append(measures(name, table, 0))
    pd.concat(base, ignore_index=True).to_csv(out / "baselines.csv", index=False)
    jobs = [
        (
            name,
            replace(configs[name], seed=seed),
            data,
            out,
            upto,
            eval_seed,
            n_dev,
            verbose,
            independent,
            template,
        )
        for seed in seeds
        for name in configs
    ]
    problems = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one_job, j): (j[0], j[1].seed) for j in jobs}
        for i, f in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                print(i, len(jobs), *f.result(), flush=True)
            except Exception as exc:
                print("FAILED", futures[f], repr(exc), repr(exc.__cause__), flush=True)
                problems.append([*futures[f], repr(exc)])
    if problems:
        save_json(out / "errors.json", problems)
        raise RuntimeError(f"{len(problems)} failed jobs")
    combined = pd.concat(
        [pd.read_csv(out / name / str(seed) / "updates.csv") for name in configs for seed in seeds],
        ignore_index=True,
    )
    combined.to_csv(out / "updates.csv", index=False)
    summary = combined.groupby("configuration")[
        [
            "mean_ms",
            "pass_rate",
            "complete",
            "over_N",
            "mae_N",
            "seconds",
            "from_s0_rms_deg",
            "actor_steps",
            "q_steps",
            "changed_wire",
            "wire_n",
        ]
    ].mean()
    summary.sort_values("mean_ms", ascending=False).to_csv(out / "summary.csv")
    print(summary.sort_values("mean_ms", ascending=False).to_string(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seeds", type=int, nargs="+", default=[51, 52, 53])
    p.add_argument("--upto", type=int, default=14)
    p.add_argument("--eval-seed", type=int, default=781000)
    p.add_argument("--dev", type=int, default=16)
    p.add_argument("--full", action="store_true")
    p.add_argument("--independent", action="store_true")
    p.add_argument("--configs", nargs="+")
    args = p.parse_args()
    settings = grid()
    if args.configs:
        settings = {k: settings[k] for k in args.configs}
    study(
        args.data,
        args.out,
        settings,
        seeds=args.seeds,
        upto=args.upto,
        eval_seed=args.eval_seed,
        n_dev=args.dev,
        workers=args.workers,
        verbose=args.full,
        independent=args.independent,
    )
