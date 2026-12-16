"""Replay an entire continuous run with simulated clocks, fake plant and real trainer. No device path."""

from __future__ import annotations

import argparse
import json
import threading
from dataclasses import asdict, replace
from pathlib import Path

import torch
from fv05_between import ContinuousTraining
from fv05_clock import clock_rehearsal
from fv05_loop import record
from fv05_owner import assemble, verify
from fv05_publish import install_inputs
from fv05_train_v3 import SOURCE, pinned_inputs, receipt

from lerobot.force_rl.fv05_continuous import CONTINUOUS, GROUP, PROBES, Program, resolve_actor
from lerobot.force_rl.fv05_data import Exposure
from lerobot.force_rl.fv05_learning_v3 import Options
from lerobot.force_rl.fv05_release import read_json
from lerobot.force_student.fv04_ds42 import DS_ID
from lerobot.force_student.fv05_cycle import cycle_for


def exercise(desktop, root, site, program):
    site.mkdir(parents=True, exist_ok=False)
    pins = pinned_inputs(SOURCE)
    install_inputs(SOURCE / "inputs", site)
    route = program.route
    opts = Options(route, steady=0.1 if route == "A" else 10.0)
    template = program.exposure() if program.bursts else Exposure(0.4, 5, 650, 0.04, 0.85)
    lock = {
        "study": CONTINUOUS,
        "program": asdict(program),
        "s0": DS_ID["sha256"],
        "retention": pins["inputs/retention.npz"],
        "configs": {route: asdict(opts)},
        "template": asdict(template),
        "mock_only": True,
    }
    receipt(site / "lock.json", lock)
    session = ContinuousTraining(site, lock, threading.Event(), evidence="mock")
    results = []
    for slot in program.slots():
        dest = site / f"F{slot.number:03}"
        path, version = resolve_actor(site, lock, slot, evidence="mock")
        cycle = (
            program.cycle(slot.number)
            if program.random
            else cycle_for(slot, 2.0 if slot.condition == "X" else 3.0)
        )
        goal = cycle.initial
        parts = assemble(
            desktop,
            root,
            dest / "mock",
            slot,
            bottle="B",
            target=goal,
            actor_path=path,
            version=version,
            template=template,
            evidence="mock",
            cycle=asdict(cycle),
            program=lock["program"],
        )
        clock_rehearsal(dest / "mock", parts)
        audit, episode = verify(dest / "mock", parts, physical=False)
        if not audit["complete"] or episode is None or episode.evidence != "mock":
            raise ValueError("Incomplete fake attempt")
        if program.starts_deg is not None:
            audit["plan_condition"] = audit["condition"]
            audit["condition"] += f"-open{float(program.start_at(slot.number))}deg"
            episode = replace(episode, condition=audit["condition"])
        record(dest, slot, "mock", audit, episode)
        session.accept(slot, read_json(dest / "record.json"))
        results.append(
            {
                "n": slot.number,
                "actor": version,
                "start_deg": program.start_at(slot.number),
                "return_deg": program.return_at(slot.number),
                "cycle": asdict(cycle),
                "sha256": episode.parent,
                "writes": len(episode.x),
                "probe": int(episode.attributed.sum()),
                "bursts": audit.get("bursts", []),
                "probe_coverage": audit.get("probe_coverage"),
            }
        )
        print({k: v for k, v in results[-1].items() if k != "bursts"}, flush=True)
        if slot.number % GROUP == 0:
            session.update()
    receipt(site / "summary.json", {**session.summary(), "trials": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--desktop", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--route", choices=["A", "R"], default="A")
    p.add_argument("--total", type=int, default=9)
    p.add_argument("--probe1", choices=PROBES, default="build")
    p.add_argument("--probe2", choices=PROBES, default="build")
    p.add_argument("--random", type=json.loads)
    p.add_argument("--bursts", type=json.loads)
    p.add_argument("--starts-deg", type=json.loads)
    args = p.parse_args()
    torch.set_num_threads(1)
    exercise(
        args.desktop,
        args.root,
        args.out,
        Program(
            args.total,
            args.route,
            probe1=args.probe1,
            probe2=args.probe2,
            random=args.random,
            bursts=args.bursts,
            starts_deg=args.starts_deg,
        ),
    )
