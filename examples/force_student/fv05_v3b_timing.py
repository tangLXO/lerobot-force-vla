"""Repeat the exact full grasps that had an offline timing outlier, never a device command."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from lerobot.force_rl.fv05_v3b.common import paths, read, save
from lerobot.force_rl.fv05_v3b.continual import verified_parent
from lerobot.force_rl.fv05_v3b.deployment import wire_replay
from lerobot.force_rl.fv05_v3b.learning import Corpus, restore


def repeat(cfg):
    root = paths(cfg)[-1]
    chosen = read(root / "FINAL.json")
    if chosen["candidate"] not in ("release/candidate.pt", "selected/candidate.pt"):
        raise ValueError("Unexpected research directory")
    out = (root / chosen["candidate"]).parent
    evidence = read(out / "all_ticks.json")
    rec, state, actor = verified_parent(cfg, out)
    if evidence["sha256"] != rec["sha256"] or rec["sha256"] != chosen["sha256"]:
        raise ValueError("Replay identity changed")
    c = Corpus.load(cfg)
    net = restore(c, state["config"], state)[0].eval()
    indices = sorted({m["grasp"] for m in evidence["misses"]})
    review = {"indices": indices, "sha256": rec["sha256"], "original": []}
    if indices:
        times = []
        rerun = wire_replay(
            net,
            actor,
            rec["origin"]["q"],
            c.top,
            cfg["float_tolerance_deg"],
            indices=indices,
            trace_times=times,
        )
        stamp = np.asarray(times)
        for miss in evidence["misses"]:
            expected = (stamp[:, 0] == miss["grasp"]) & (stamp[:, 1] == miss["tick"])
            if expected.sum() != 1:
                raise ValueError("Unmatched tick")
            review["original"].append(
                {
                    "first": miss,
                    "second": dict(zip(evidence["timing_columns"], stamp[expected][0].tolist(), strict=True)),
                }
            )
        review["repeated"] = rerun
    save(out / "repeat_slow.json", review)
    print(
        len(indices), "grasps", [(m["first"]["wall_ns"], m["second"]["wall_ns"]) for m in review["original"]]
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = Path(__file__).resolve().parents[2] / "configs/fv05_v3b"
    repeat({**read(folder / "checked.json"), **read(folder / "aligned.json")})
