"""Run the independent stage 9R CPU experiment and freeze every declared checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stage9r_env import (
    PLANT,
    REWARD,
    SINGLE,
    SWITCH_TICK,
    TRAIN_CONTACTS,
    Case,
    ContactEnv,
    encode,
    validation_evidence,
)
from stage9r_protocol import (
    ADAPT_CONFIG,
    ADAPT_REFERENCE,
    ADAPT_THRESHOLDS,
    ROOT,
    cases,
    classic,
    development_panels,
    evaluate,
    frozen_panels,
    selection,
    tune,
    tuning_cases,
)
from stage9r_sac import OPTIM, SAC, Actor, Replay
from torch.nn import functional

from lerobot.force_student.pilot_data import sha256_file

SEEDS = (307, 367, 401)
CHECKPOINTS = {"single": (0, 2000, 4000, 6000), "multi": (0, 5000, 10000, 15000)}
DEMONSTRATION_SEEDS = (17203, 17207, 17209)
BC_CHECKPOINTS = (OPTIM.bc_steps // 2, OPTIM.bc_steps)
METHODS = ("R3", "R4")
OUTPUT = ROOT / "outputs/b601_stage9r"
FORMAT = "b601.stage9r.actor/1"


def json_write(path, doc):
    path.write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def csv_write(path, rows):
    keys = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(keys))
        writer.writeheader()
        writer.writerows(rows)


def initial_study(path):
    """Write prospective case manifests once. Frozen suites never select parameters."""
    here = Path(__file__).parent
    dim = encode(ContactEnv([Case(SINGLE[0], 0.22, 3, 5, 0, 91001)]).batch).shape[1]
    phase_inputs = {}
    for phase, profiles in (("single", SINGLE), ("multi", TRAIN_CONTACTS)):
        phase_inputs[phase] = {
            "profiles": [asdict(p) for p in profiles],
            "checkpoint_submissions": CHECKPOINTS[phase],
            "tuning": [asdict(c) for c in tuning_cases(phase)],
            "bc_demonstrations": [asdict(c) for c in cases(profiles, DEMONSTRATION_SEEDS)],
            "development": {k: [asdict(c) for c in v] for k, v in development_panels(phase).items()},
            "frozen": {k: [asdict(c) for c in v] for k, v in frozen_panels(phase).items()},
        }
    source_files = [
        *sorted(here.glob("stage9r_*.py")),
        here / "stage9a_benchmark.py",
        here / "stage8_feedback.py",
        here / "stage8_feedback_protocol.py",
        ROOT / "src/lerobot/force_student/contact_simulation.py",
        ROOT / "src/lerobot/force_student/multiscale_feedback.py",
    ]
    json_write(
        path,
        {
            "scope": "offline simulation of gripper normal force only",
            "runtime": {
                "python": sys.version,
                "torch": str(torch.__version__),
                "numpy": np.__version__,
                "device": "cpu",
                "torch_threads": torch.get_num_threads(),
                "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            },
            "hashes": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in source_files},
            "plant": asdict(PLANT),
            "switch_tick": SWITCH_TICK,
            "control_hz": 50,
            "raw_hz": 400,
            "observation_dim": dim,
            "units": {
                "action": "closed-positive reference degrees per 50 Hz decision",
                "critic": "submitted action divided by 2.4 degrees",
            },
            "optim": asdict(OPTIM),
            "reward": asdict(REWARD),
            "bc_checkpoints": BC_CHECKPOINTS,
            "seeds": SEEDS,
            "bc_data_seeds": DEMONSTRATION_SEEDS,
            "phases": phase_inputs,
            "calibration": {
                "config": ADAPT_CONFIG,
                "reference": ADAPT_REFERENCE,
                "thresholds": ADAPT_THRESHOLDS,
            },
            "selection": {
                "priority": [
                    "protection",
                    "unstable_pre_pulse",
                    "failure_disturbed",
                    "failure_all",
                    "mae_N + 0.002*travel_deg + 0.035*overshoot_N",
                    "earliest checkpoint",
                ],
                "rl_min_practical_avg_mae_gain_N": 0.015,
                "other_promotion_requisites": "win across seeds, no extra failure or higher peak, improve post-pulse MAE without slower durable recovery",
            },
            "roles": {
                "R0": "grid-tuned fixed I-P",
                "R1": "9A causal online adaptive I-P over R0 gains",
                "R2": "frozen BC imitating simulated R0 submissions",
                "R3": "full-action SAC initialized from R2",
                "R4": "frozen R2 plus bounded residual SAC",
            },
        },
    )


def policy(actor):
    actor.eval()

    @torch.no_grad()
    def deterministic(b):
        return (actor(torch.from_numpy(encode(b)))[:, 0] * PLANT.max_increment_deg).numpy()

    return deterministic


def check_existing_study(path):
    recorded = json.loads(path.read_text(encoding="utf-8"))
    if recorded["reward"] != asdict(REWARD) or recorded["optim"] != asdict(OPTIM):
        raise ValueError("The existing output belongs to a different study contract. Use a fresh --output.")
    if any(sha256_file(ROOT / name) != digest for name, digest in recorded["hashes"].items()):
        raise ValueError(
            "The existing study uses different source files. Recover the recorded source snapshot."
        )
    if recorded["calibration"] != {
        "config": ADAPT_CONFIG,
        "reference": ADAPT_REFERENCE,
        "thresholds": ADAPT_THRESHOLDS,
    }:
        raise ValueError("The existing study uses a different adaptive I-P calibration")


def evaluate_actor(actor, panels):
    return [
        dict(row, panel=name)
        for name, panel in panels.items()
        for row in evaluate(panel, lambda _: policy(actor))
    ]


def save_model(path, actor, seed, method, frames, **extra):
    torch.save(
        {
            "format": FORMAT,
            "stage9r_seed": seed,
            "method": method,
            "interactions": frames,
            "reward_version": REWARD.version,
            "actor": actor.state_dict(),
            **extra,
        },
        path,
    )


def load_model(path, dim, bc=None):
    package = torch.load(path, weights_only=True, map_location="cpu")
    if package["format"] != FORMAT or package["reward_version"] != REWARD.version:
        raise ValueError("Unexpected checkpoint architecture or reward version")
    actor = Actor(dim, bc=bc, residual=package["method"] == "R4")
    actor.load_state_dict(package["actor"])
    return actor.eval()


def fit_bc(output, seed, observations, submitted, dev):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 20)
    actor = Actor(observations.shape[1])
    optimizer = torch.optim.Adam(actor.parameters(), lr=OPTIM.bc_lr)
    history = []
    candidates = []
    for update in range(1, OPTIM.bc_steps + 1):
        ix = torch.randint(len(observations), (OPTIM.batch,), generator=generator)
        loss = functional.smooth_l1_loss(actor(observations[ix]), submitted[ix], beta=0.06)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if update in BC_CHECKPOINTS:
            rows = evaluate_actor(actor, dev)
            filename = output / f"bc_{update:04d}.pt"
            save_model(filename, actor, seed, "R2", 0, bc_updates=update)
            for row in rows:
                history.append(dict(row, candidate_bc_updates=update))
            candidates.append((selection(rows), update, filename))
    _, updates, best = min(candidates)
    actor = load_model(best, observations.shape[1])
    with torch.no_grad():
        training_mae = float(torch.abs(actor(observations) - submitted).mean() * PLANT.max_increment_deg)
    save_model(output / "bc_selected.pt", actor, seed, "R2", 0, bc_updates=updates)
    csv_write(output / "bc_dev.csv", history)
    json_write(
        output / "bc_selection.json",
        {
            "bc_updates": updates,
            "training_action_mae_deg": training_mae,
            "candidate_scores": [[u, s] for s, u, _ in candidates],
        },
    )
    return actor


def schedule(phase, seed):
    """Visit each planned combination once per shuffled cycle, paired across both arms."""
    bank = cases(SINGLE if phase == "single" else TRAIN_CONTACTS, (0,))
    rng = np.random.default_rng(seed + 100000)
    while True:
        for index in rng.permutation(len(bank)):
            c = bank[index]
            yield Case(
                c.profile,
                c.initial_force_n,
                c.first_n,
                c.second_n,
                c.pulse,
                int(rng.integers(10_000_000, 100_000_000)),
            )


def train_sac(output, seed, method, phase, bc, dim, dev):
    start = perf_counter()
    torch.manual_seed(seed + 300)
    rng = torch.Generator().manual_seed(seed + 401)
    actor = Actor(dim, bc=bc, residual=method == "R4")
    sac = SAC(actor, dim, seed + 701)
    limit = CHECKPOINTS[phase][-1]
    replay = Replay(limit, dim)
    scripted_cases = schedule(phase, seed)
    evaluations, episodes, losses, choices = [], [], [], []

    def snapshot(interactions):
        file = output / f"step_{interactions:05d}.pt"
        save_model(
            file,
            actor,
            seed,
            method,
            interactions,
            critic=sac.critics.state_dict(),
            target=sac.targets.state_dict(),
            critic_updates=sac.critic_updates,
            actor_updates=sac.actor_updates,
        )
        rows = evaluate_actor(load_model(file, dim, bc), dev)
        evaluations.extend(dict(row, interactions=interactions) for row in rows)
        choices.append((selection(rows), interactions))
        csv_write(output / "dev_trials.csv", evaluations)
        print(
            f"{phase} seed={seed} {method} {interactions}/{limit}"
            f" updates={sac.critic_updates}/{sac.actor_updates}"
            f" dev MAE={np.mean([r['mae_N'] for r in rows]):.4f}",
            flush=True,
        )

    snapshot(0)
    ended = True
    for frame in range(1, limit + 1):
        if ended:
            c = next(scripted_cases)
            episode = len(episodes)
            episodes.append(
                {
                    "episode": episode,
                    "profile": c.profile.name,
                    "preload_N": c.initial_force_n,
                    "first_N": c.first_n,
                    "second_N": c.second_n,
                    "pulse": c.pulse,
                    "plant_seed": c.seed,
                    "start_frame": frame,
                    "end_frame": None,
                    "terminated": False,
                }
            )
            env = ContactEnv([c])
            obs = torch.from_numpy(encode(env.batch))
        with torch.no_grad():
            sampled, _ = actor.sample(obs, rng)
        move = env.step((sampled[:, 0] * PLANT.max_increment_deg).numpy())
        if frame == limit and not move.terminated[0]:
            move = replace(move, truncated=np.ones_like(move.truncated))
        following = torch.from_numpy(encode(move.next_batch))
        replay.append(obs, move, following, episode, env.tick - 1)
        obs = following
        ended = bool(move.terminated[0] or move.truncated[0])
        if ended or frame == limit:
            episodes[-1].update(end_frame=frame, terminated=bool(move.terminated[0]))
        if frame >= OPTIM.critic_after:
            q_loss, act_loss = sac.update(replay, actor_enabled=frame >= OPTIM.actor_after)
            if frame % 100 == 0:
                losses.append({"frame": frame, "critic_loss": q_loss, "actor_loss": act_loss})
        if frame in CHECKPOINTS[phase]:
            snapshot(frame)
    replay.save(output / "replay.npz")
    csv_write(output / "episodes.csv", episodes)
    csv_write(output / "losses.csv", losses)
    choice = min(choices)[1]
    summary = {
        "interactions": limit,
        "critic_updates": sac.critic_updates,
        "actor_updates": sac.actor_updates,
        "dev_selected": choice,
        "dev_scores": [[k, s] for s, k in choices],
        "wall_s": perf_counter() - start,
        "episodes": len(episodes),
        "terminated": int(replay.flags[: replay.size, 0].sum()),
        "truncated": int(replay.flags[: replay.size, 1].sum()),
    }
    json_write(output / "summary.json", summary)
    return summary


def train_phase(root, phase):
    output = root / phase
    output.mkdir()
    dev = development_panels(phase)
    fit, tuning = tune(phase)
    gains = fit["gains"]
    json_write(output / "classic_tuning.json", fit)
    csv_write(output / "classic_tuning_trials.csv", tuning)
    print(f"{phase} tuned I-P Kp={gains[0]}, Ki={gains[1]}", flush=True)
    classic_rows = [
        dict(row, panel=name, method=method)
        for name, panel in dev.items()
        for method in ("R0", "R1")
        for row in evaluate(panel, lambda n, adaptive=method == "R1": classic(n, gains, adaptive))
    ]
    csv_write(output / "classic_dev.csv", classic_rows)
    demo_panel = cases(SINGLE if phase == "single" else TRAIN_CONTACTS, DEMONSTRATION_SEEDS)
    demo, (observations, submitted) = evaluate(demo_panel, lambda n: classic(n, gains), demonstrations=True)
    csv_write(output / "bc_teacher_trials.csv", demo)
    json_write(
        output / "bc_data.json",
        {
            "episodes": len(demo),
            "labels": len(observations),
            "dim": observations.shape[1],
            "unit": "submitted_deg / 2.4",
        },
    )
    data = torch.from_numpy(observations), torch.from_numpy(submitted[:, None])
    summaries = []
    for seed in SEEDS:
        path = output / f"seed_{seed}"
        path.mkdir()
        bc = fit_bc(path, seed, *data, dev)
        for method in METHODS:
            (path / method).mkdir()
            summary = train_sac(path / method, seed, method, phase, bc, observations.shape[1], dev)
            summaries.append(dict(summary, seed=seed, method=method))
    json_write(output / "complete.json", {"gains": gains, "dim": observations.shape[1], "runs": summaries})


def frozen_phase(root, phase):
    output = root / phase
    spec = json.loads((output / "complete.json").read_text(encoding="utf-8"))
    dim, gains = spec["dim"], spec["gains"]
    panels = frozen_panels(phase)
    rows, checkpoints = [], []
    for panel, cases_ in panels.items():
        for method in ("R0", "R1"):
            rows.extend(
                dict(row, panel=panel, method=method, training_seed=None, interactions=0, selected=True)
                for row in evaluate(cases_, lambda n, adaptive=method == "R1": classic(n, gains, adaptive))
            )
    for seed in SEEDS:
        folder = output / f"seed_{seed}"
        bc_file = folder / "bc_selected.pt"
        bc = load_model(bc_file, dim)
        checkpoints.append({"path": bc_file.relative_to(root).as_posix(), "sha256": sha256_file(bc_file)})
        rows.extend(
            dict(row, method="R2", training_seed=seed, interactions=0, selected=True)
            for row in evaluate_actor(bc, panels)
        )
        for method in METHODS:
            selected = next(
                r["dev_selected"] for r in spec["runs"] if r["seed"] == seed and r["method"] == method
            )
            for interactions in CHECKPOINTS[phase]:
                checkpoint = folder / method / f"step_{interactions:05d}.pt"
                model = load_model(checkpoint, dim, bc)
                rows.extend(
                    dict(
                        row,
                        method=method,
                        training_seed=seed,
                        interactions=interactions,
                        selected=interactions == selected,
                    )
                    for row in evaluate_actor(model, panels)
                )
                checkpoints.append(
                    {"path": checkpoint.relative_to(root).as_posix(), "sha256": sha256_file(checkpoint)}
                )
                print(f"{phase} frozen seed={seed} {method} step={interactions}", flush=True)
    csv_write(output / "frozen_trials.csv", rows)
    json_write(
        output / "frozen_receipt.json",
        {
            "checkpoints": checkpoints,
            "panels": {k: len(v) for k, v in panels.items()},
            "rows": len(rows),
            "trials_sha256": sha256_file(output / "frozen_trials.csv"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "frozen"))
    parser.add_argument("phase", choices=("single", "multi"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    opt = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    opt.output.mkdir(parents=True, exist_ok=True)
    validation = validation_evidence()
    if (
        validation["max_pre_effect_difference_N"] != 0
        or min(validation["close_minus_hold_at_100ms_N"]) <= 0
        or max(validation["open_minus_hold_at_100ms_N"]) >= 0
    ):
        raise RuntimeError("Contact action-causality gate failed")
    path = opt.output / "protocol.json"
    if not path.exists():
        initial_study(path)
        json_write(opt.output / "environment_receipt.json", validation)
    else:
        check_existing_study(path)
    if opt.mode == "train":
        if opt.phase == "multi" and not (opt.output / "single/complete.json").is_file():
            raise RuntimeError("Complete and inspect the single-contact phase first")
        train_phase(opt.output, opt.phase)
    else:
        frozen_phase(opt.output, opt.phase)


if __name__ == "__main__":
    main()
