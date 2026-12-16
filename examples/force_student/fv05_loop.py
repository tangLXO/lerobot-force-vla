"""Real-time fake Owner demonstration with an actual parent switch and resume. No physical mode."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
from fv04_bench import save_json
from fv05_clock import clock_rehearsal
from fv05_contrast import candidates
from fv05_owner import assemble, rehearsal, verify
from fv05_publish import gradient_check, install_inputs, publish
from fv05_sim import SIM_TEMPLATE

from lerobot.force_rl.fv05_plan import plan
from lerobot.force_rl.fv05_release import release_at, resolve
from lerobot.force_student.pilot_data import sha256_file


def record(folder, slot, evidence, result, episode, *, opening=None, placement=None, minutes=None):
    """Close a single row without allowing an incomplete mock to look like a physical receipt."""
    if evidence not in ("mock", "physical") or (evidence == "mock") != (result["backend"] == "fake"):
        raise ValueError("Mismatched grasp evidence")
    if evidence == "physical" and (not opening or not placement):
        raise ValueError("Physical record needs the return and actual placement")
    if (folder / "record.json").exists():
        raise ValueError("A prior row must never be replaced")
    save_json(folder / "audit.json", result)
    sha = None
    if episode is not None and slot.learn:
        with (folder / "episode.pt").open("xb") as f:
            torch.save(episode.state(), f)
        sha = sha256_file(folder / "episode.pt")
    save_json(
        folder / "record.json",
        {
            "slot": asdict(slot),
            "evidence": evidence,
            "audit": sha256_file(folder / "audit.json"),
            "episode": sha,
            "reason": result["actual_end"],
            "placement": placement,
            "minutes": minutes,
            "opening": opening,
        },
    )


def train_after(site, number, configs, evidence):
    if number == 4:
        gradient_check(site, configs, evidence)
    milestone = release_at(number)
    if milestone:
        for route in "AR":
            entry = publish(site, configs[route], evidence, milestone)
            print(entry["requested"], entry["sha256"], entry["actor_steps"], entry["q_steps"], flush=True)


def run_mock(desktop, root, data, site, through, *, controlled=False):
    torch.set_num_threads(1)
    settings = candidates()
    configs = {"A": settings["A_pair50_s20_r5"], "R": settings["R_m0_s50_t10"]}
    site.mkdir(parents=True, exist_ok=False)
    install_inputs(data, site)
    save_json(
        site / "mock.json",
        {
            "through": through,
            "clock": "controlled_substeps" if controlled else "wall_time",
            "configs": {k: asdict(c) for k, c in configs.items()},
            "template": asdict(SIM_TEMPLATE),
            "physical": False,
        },
    )
    rows = []
    for slot in plan()[:through]:
        started = time.perf_counter()
        folder = site / f"F{slot.number:03}"
        if (site / "STOP").exists():
            raise ValueError("Stopped before next mock slot")
        weight, version = resolve(site, slot.version, "mock")
        bottle = {"X": "A", "Y": "B"}[slot.condition]
        parts = assemble(
            desktop,
            root,
            folder / "mock",
            slot,
            bottle=bottle,
            target=2.0,
            actor_path=weight,
            version=version,
            template=SIM_TEMPLATE if slot.learn else None,
            evidence="mock",
        )
        (clock_rehearsal if controlled else rehearsal)(folder / "mock", parts)
        result, ep = verify(folder / "mock", parts, physical=False)
        record(folder, slot, "mock", result, ep, minutes=(time.perf_counter() - started) / 60)
        rows.append(result)
        print(slot.number, slot.method, version, result["score_ms"], result.get("attributed"), flush=True)
        if not result["complete"] or result["actual_end"] != "timed":
            raise ValueError("Mock interrupted, preserve this first attempt")
        train_after(site, slot.number, configs, "mock")
        if slot.number in (16, 32, 48, 88, 144, 244, 268):
            pd.DataFrame(rows).to_csv(site / f"through-{slot.number}.csv", index=False)
    pd.DataFrame(rows).to_csv(site / "attempts.csv", index=False)
    save_json(
        site / "done.json",
        {
            "through": through,
            "physical": False,
            "records": [sha256_file(site / f"F{i:03}" / "record.json") for i in range(1, through + 1)],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("desktop", "root", "data", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--through", type=int, default=48, choices=range(1, 281))
    p.add_argument("--controlled-clock", action="store_true")
    args = p.parse_args()
    run_mock(args.desktop, args.root, args.data, args.out, args.through, controlled=args.controlled_clock)
