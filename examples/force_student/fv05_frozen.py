"""Materialize and compare immutable deployment weights from recorded input and update bytes only."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from fv04_regrasp import exclusive
from fv05_publish import verified_batch

from lerobot.force_rl.fv05_plan import training_batches
from lerobot.force_rl.fv05_release import bound, read_json, resolve
from lerobot.force_rl.fv05_retest import (
    DESIGN,
    PRIOR_LOCK,
    RETEST,
    SOURCE,
    STANDARD,
    STRENGTH,
    A,
    R,
    prior_opening,
    retest_plan,
)
from lerobot.force_student.fv04 import CONTRACT, RELATIVE, specification
from lerobot.force_student.fv04_ds42 import DS_ID
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file


def prepare(site):
    """Pack a copy without optimizing, preserving the exact training actor and every frozen buffer."""
    old = site.parent / "B23-04"
    results = site.parent / "step_results_20261216"
    inputs = site / "inputs"
    inputs.mkdir(parents=True, exist_ok=False)
    design = bound(results / "candidate_compare_draft.csv", DESIGN)
    prior = read_json(bound(old / "lock.json", PRIOR_LOCK))
    previous = prior_opening(site)
    with design.open(encoding="utf-8-sig") as f:
        for slot, row in zip(retest_plan(), csv.DictReader(f), strict=True):
            assert (slot.version, slot.number, slot.condition) == (
                row["policy"],
                (int(row["block"]) - 1) * 6 + int(row["order"]),
                {"2-3-2": "X", "3-2-3": "Y"}[row["targets_N"]],
            )
            assert (
                not slot.learn
                and not slot.sign
                and row["seconds"] == "5-5-8"
                and row["exploration"] == row["training"] == "False"
            )
    for label in STANDARD:
        path, v = resolve(old, label, "physical")
        assert v == label and sha256_file(path) == STANDARD[label]
        (inputs / (label + ".pt")).write_bytes(path.read_bytes())
    (inputs / "retention.npz").write_bytes(
        bound(old / "inputs/retention.npz", prior["retention"]).read_bytes()
    )
    raw = read_json(
        bound(results / "candidates.json", "74fc5543ed641034261e7a91db130cce00416d840204c33f9f3477491a395f59")
    )
    actors = STANDARD.copy()
    for label in [A, R]:
        route = label[0]
        evidence = raw[route]
        eps, missing, sources = verified_batch(old, training_batches(route)[6], "physical")
        assert not missing and len(eps) == 6 and sources == evidence["sources"] and evidence["key"] == label
        src = bound(results / "research_only" / (label + ".pt"), SOURCE[label])
        obj = torch.load(src, map_location="cpu", weights_only=True)
        assert obj["train"] == [e.uid for e in eps] and not obj["held_out"] and obj["research_only"]
        assert obj["coefficient"] == STRENGTH[label] and obj["config"] == prior["configs"][route]
        parent = load_inference(inputs / "S0.pt", history_contract=CONTRACT)
        frozen = dict(parent.net.named_buffers())
        assert set(frozen) - set(obj["actor"]) == {"gate", "support", "has_support"}
        assert all(torch.equal(obj["actor"][k], v) for k, v in frozen.items() if k in obj["actor"])
        updated = read_json(old / "releases" / (route + "6") / "update.json")
        assert updated["config"] == obj["config"]
        origin = {
            "source": f"fv05_physical_{route}",
            "epoch": 6,
            "seed": 42,
            "updates": updated["actor_steps"],
            "s0": DS_ID["sha256"],
            "parent": DS_ID["sha256"],
            "config": obj["config"],
            "retention": prior["retention"],
            "evidence": "physical",
            "study": RETEST,
            "candidate": label,
            "candidate_sha256": SOURCE[label],
            "steady_coefficient": STRENGTH[label],
            "train": obj["train"],
            "frozen_only": True,
        }
        dest = inputs / (label + ".pt")
        with dest.open("xb") as f:
            torch.save(
                {
                    "model": obj["actor"],
                    "specification": specification("MLP-Summary", RELATIVE),
                    "provenance": origin,
                },
                f,
            )
        actors[label] = sha256_file(dest)
        print(label, actors[label], flush=True)
    exclusive(
        site / "weights.json",
        {"actors": actors, "source": SOURCE, "opening": previous, "study": RETEST, "design": DESIGN},
    )


def reload_actors(site):
    """Independent process, single-decision comparison on all 5,391 original shared decisions."""
    evidence = read_json(site / "weights.json")
    old = site.parent / "B23-04"
    results = site.parent / "step_results_20261216"
    eps, missing, _ = verified_batch(old, training_batches("A")[6], "physical")
    assert not missing
    x = np.concatenate([e.x for e in eps])
    assert x.shape == (5391, 79)
    checks = {}
    for label, sha in evidence["actors"].items():
        path = bound(site / "inputs" / (label + ".pt"), sha)
        actor = load_inference(path, history_contract=CONTRACT)
        assert actor.identity["sha256"] == sha and not actor.net.training
        if label in SOURCE:
            state = torch.load(
                bound(results / "research_only" / (label + ".pt"), SOURCE[label]),
                map_location="cpu",
                weights_only=True,
            )
            ref = load_inference(site / "inputs/S0.pt", history_contract=CONTRACT).net
            ref.load_state_dict(state["actor"], strict=True)
            assert int(ref.gate.sum()) == 22
            assert all(torch.equal(v, dict(actor.net.named_buffers())[k]) for k, v in ref.named_buffers())
            assert all(torch.equal(p, state["actor"][k]) for k, p in actor.net.state_dict().items())
            assert actor.origin["candidate_sha256"] == SOURCE[label]
        else:
            ref = load_inference(resolve(old, label, "physical")[0], history_contract=CONTRACT).net
        ref_y = ref.predict(x)
        y = actor.net.predict(x)
        np.testing.assert_array_equal(ref_y, y)
        assert np.isfinite(y).all()
        if label in SOURCE:
            y = np.array([actor.net.predict(z[None])[0] for z in x])
            np.testing.assert_array_equal(y, np.array([ref.predict(z[None])[0] for z in x]))
        checks[label] = {
            "sha256": sha,
            "n": len(x),
            "max_delta_deg": 0.0,
            "min_deg": float(y.min()),
            "max_deg": float(y.max()),
        }
    exclusive(site / "reload.json", checks)
    print(json.dumps(checks, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    {"prepare": prepare, "reload": reload_actors}[sys.argv[1]](Path(sys.argv[2]).resolve())
