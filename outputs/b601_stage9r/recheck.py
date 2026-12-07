"""Recheck final frozen snapshots with corrected switch diagnostics, without policy updates."""

import copy
import json
import sys
from collections import defaultdict

import numpy as np
import torch
from analyze import METHODS, PHASES, ROOT, STUDY, read, write_csv, write_json

sys.path.insert(0, str(ROOT.parents[1] / "examples/force_student"))

from stage9r_env import PLANT, SINGLE, Case, ContactEnv, encode  # noqa: E402
from stage9r_protocol import classic, evaluate, frozen_panels  # noqa: E402
from stage9r_sac import OPTIM, Actor, make_critic  # noqa: E402
from stage9r_train import policy  # noqa: E402


def actor_from_frozen(path, bc=None):
    """Load the original policy parameters for forward-only evaluation."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["reward_version"] == STUDY["reward"]["version"]
    actor = Actor(STUDY["observation_dim"], bc=bc, residual=saved["method"] == "R4")
    actor.load_state_dict(saved["actor"])
    return actor.eval(), saved


def switch_recheck():
    """Verify primary score equality and add recovery statistics for goal switches."""
    report, summary = [], []
    fields = (
        "mae_N",
        "switch_mae_N",
        "max_overshoot_N",
        "in_band",
        "build_s",
        "switch_s",
        "recovery_s",
        "reversals",
        "travel_deg",
        "protection",
        "failed",
    )
    for phase in PHASES:
        location = ROOT / phase
        final_step = STUDY["phases"][phase]["checkpoint_submissions"][-1]
        baseline = {
            (r["panel"], r["case"], r["method"], r["training_seed"]): r
            for r in read(location / "frozen_trials.csv")
            if int(r["interactions"]) == (final_step if r["method"] in ("R3", "R4") else 0)
        }
        tuning = json.loads((location / "classic_tuning.json").read_text(encoding="utf-8"))
        compare = [
            (m, "", lambda n, adaptive=m == "R1", gains=tuning["gains"]: classic(n, gains, adaptive))
            for m in METHODS[:2]
        ]
        for seed in STUDY["seeds"]:
            folder = location / f"seed_{seed}"
            bc, _ = actor_from_frozen(folder / "bc_selected.pt")
            triple = [bc] + [
                actor_from_frozen(folder / m / f"step_{final_step:05d}.pt", bc)[0] for m in METHODS[-2:]
            ]
            compare.extend(
                (m, str(seed), lambda _, model=a: policy(model))
                for m, a in zip(METHODS[2:], triple, strict=False)
            )
        pooled = defaultdict(list)
        for method, seed, make_policy in compare:
            for panel, cases in frozen_panels(phase).items():
                for current in evaluate(cases, make_policy):
                    reference = baseline.pop((panel, current["case"], method, seed))
                    for key in fields:
                        actual, old = current[key], reference[key]
                        if isinstance(actual, bool) or actual is None:
                            assert old == ("" if actual is None else str(actual)), (method, key, actual, old)
                        else:
                            assert np.isclose(actual, float(old), rtol=0, atol=1e-10), (
                                method,
                                key,
                                actual,
                                old,
                            )
                    line = {
                        "phase": phase,
                        "panel": panel,
                        "method": method,
                        "seed": seed,
                        "case": current["case"],
                        "switch_s": current["switch_s"],
                        "switch_final_confirm_s": current["switch_final_confirm_s"],
                        "switch_relapsed": current["switch_relapsed"],
                        "switch_out_of_band_fraction": current["switch_out_of_band_fraction"],
                        "failed": current["failed"],
                    }
                    pooled[panel, method].append(line)
                    report.append(line)
        assert not baseline, "Some frozen endpoint trials were not replayed"
        for (panel, method), subset in pooled.items():
            confirmed = [
                r["switch_final_confirm_s"] for r in subset if r["switch_final_confirm_s"] is not None
            ]
            summary.append(
                {
                    "phase": phase,
                    "panel": panel,
                    "method": method,
                    "trials": len(subset),
                    "switch_relapses": sum(r["switch_relapsed"] for r in subset),
                    "durable_confirmed": len(confirmed),
                    "median_switch_final_confirm_s": float(np.median(confirmed)) if confirmed else None,
                    "avg_switch_out_of_band_fraction": float(
                        np.mean([r["switch_out_of_band_fraction"] for r in subset])
                    ),
                }
            )
    write_csv("switch_recheck.csv", report)
    write_csv("switch_recheck_summary.csv", summary)
    print(f"Rechecked {len(report)} final/control trials. Original physical-score columns agree.")


def local_probe():
    """Probe a matched build-force state and the learned critic's action ordering."""
    case = Case(SINGLE[0], 0.22, 3, 5, 0, 930701)
    env = ContactEnv([case])
    start = torch.from_numpy(encode(env.batch))
    actions_deg = np.array([-1.2, 0, 1.2])
    actions = torch.from_numpy((actions_deg[:, None] / PLANT.max_increment_deg).astype(np.float32))
    branches = []
    for action in actions_deg:
        branch = copy.deepcopy(env)
        step = branch.step([action])
        for _ in range(4):
            step = branch.step([0.0])
        branches.append(
            {"proposal_deg": float(action), "mean_force_at_100ms_N": float(step.raw_force[0, -1].mean())}
        )
    results = []
    for seed in STUDY["seeds"]:
        folder = ROOT / "single" / f"seed_{seed}"
        bc, _ = actor_from_frozen(folder / "bc_selected.pt")
        batch = start.repeat(len(actions_deg), 1)
        with torch.no_grad():
            bc_command = float(bc(start)[0, 0] * PLANT.max_increment_deg)
            for step in (0, 2000, 6000):
                actor, stored = actor_from_frozen(folder / "R3" / f"step_{step:05d}.pt", bc)
                critics = torch.nn.ModuleList(
                    make_critic(STUDY["observation_dim"], OPTIM.width) for _ in range(2)
                )
                critics.load_state_dict(stored["critic"])
                pairs = [q(torch.cat([batch, actions], dim=1)).view(-1) for q in critics]
                results.append(
                    {
                        "seed": seed,
                        "checkpoint": step,
                        "bc_action_deg": bc_command,
                        "full_sac_action_deg": float(actor(start)[0, 0] * PLANT.max_increment_deg),
                        "min_Qs_by_proposal": torch.minimum(*pairs).tolist(),
                    }
                )
            exploration = []
            for method in ("R3", "R4"):
                actor, _ = actor_from_frozen(folder / method / "step_00000.pt", bc)
                generator = torch.Generator().manual_seed(934401)
                vals, _ = actor.sample(start.repeat(4096, 1), generator)
                exploration.append(float(vals.std(unbiased=False) * PLANT.max_increment_deg))
            results[-1]["initial_action_sd_deg_order_R3_R4"] = exploration
    write_json(
        "single_contact_critic_probe.json",
        {
            "role": "one deliberately fixed simple development diagnostic",
            "case": {
                "profile": case.profile.name,
                "initial_force_N": case.initial_force_n,
                "target_N": case.first_n,
                "seed": case.seed,
            },
            "initial_proposal_then_hold_100ms": branches,
            "checkpoints": results,
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    local_probe()
    switch_recheck()
