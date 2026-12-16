"""Between-grasp updates, independent process reloads and immutable route-specific publications."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from fv04_bench import save_json
from fv05_smoke import probe, wire

from lerobot.force_rl.fv05_data import WIRE, Episode
from lerobot.force_rl.fv05_learning import Learner, layer_report
from lerobot.force_rl.fv05_plan import RELEASES, training_batches
from lerobot.force_rl.fv05_release import bound, publication, read_json
from lerobot.force_student.fv04 import CONTRACT
from lerobot.force_student.fv04_ds42 import DS_ID
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file


def install_inputs(data, site):
    """Carry only the unchanged S0 and train-only retention anchors into a fresh study."""
    target = site / "inputs"
    target.mkdir(parents=True, exist_ok=False)
    identity = read_json(data / "S0.json")
    for name, sha in (("S0.pt", DS_ID["sha256"]), ("retention.npz", identity["retention"])):
        shutil.copyfile(bound(data / name, sha), target / name)
        bound(target / name, sha)
    save_json(target / "S0.json", identity)


def trainer(site, cfg, evidence, n):
    inputs = site / "inputs"
    s0 = bound(inputs / "S0.pt", DS_ID["sha256"])
    retention = bound(inputs / "retention.npz", read_json(inputs / "S0.json")["retention"])
    if n == 6:
        return Learner(s0, retention, cfg, evidence), None, s0
    label = f"{cfg.route}{RELEASES[RELEASES.index(n) - 1]}"
    path, doc = publication(site, label, evidence)
    prev = site / "releases" / label
    learner = Learner.resume(
        prev / "resume.pt", s0=s0, retention=retention, policy=path, expected_sha=doc["resume_sha256"]
    )
    if learner.cfg != cfg or learner.evidence != evidence:
        raise ValueError("Fork a new lineage before changing training configuration")
    return learner, sha256_file(prev / "release.json"), path


def verified_batch(site, slots, evidence):
    """Open only designated training opportunities, preserving absent partners."""
    results = []
    missing = {}
    sources = {}
    for slot in slots:
        folder = site / f"F{slot.number:03}"
        entry = read_json(folder / "record.json")
        if entry["slot"] != asdict(slot) or entry["evidence"] != evidence or not slot.learn:
            raise ValueError("Evaluation, different schedule or foreign evidence")
        sources[folder.name] = sha256_file(folder / "record.json")
        if not entry.get("episode"):
            missing[folder.name] = entry["reason"]
            continue
        if evidence == "physical":
            from lerobot.force_student.fv04_station import opening_manifest

            if opening_manifest(folder) != entry["opening"]:
                raise ValueError("Missing independent unload")
        audit = read_json(bound(folder / "audit.json", entry["audit"]))
        run = folder / ("physical-01" if evidence == "physical" else "mock")
        bound(run / "execution.json", audit["sha256"])
        for f, key in (("control.jsonl", "control_sha256"), ("raw_force.jsonl", "raw_sha256")):
            bound(run / "trace" / f, audit[key])
        e = Episode.restore(
            torch.load(bound(folder / "episode.pt", entry["episode"]), map_location="cpu", weights_only=True)
        )
        expected_version = "S0" if e.version == 0 else f"{slot.method}{e.version}"
        if (
            e.evidence != evidence
            or e.uid != audit["uid"]
            or audit["number"] != slot.number
            or audit["version"] != expected_version
            or audit["parent"] != e.parent
            or audit["intervention"]
            or audit["backend"] != ("b601" if evidence == "physical" else "fake")
            or e.sign != {"+": 1, "-": -1}[slot.sign]
            or e.condition != audit["condition"]
            or audit.get("plan_condition", audit["condition"]) != slot.condition
            or e.pair != slot.block
            or e.visible != slot.learn
            or not np.isclose(e.score_ms, audit["score_ms"], atol=1e-7, rtol=0)
        ):
            raise ValueError("Experience detached from the recorded grasp")
        results.append(e)
    return results, missing, sources


def reload_check(folder):
    expected = read_json(folder / "expected.json")
    path = bound(folder / "policy.pt", expected["sha256"])
    net = load_inference(path, history_contract=CONTRACT)
    with np.load(folder / "probe.npz", allow_pickle=False) as data:
        values = probe(net.net, data["x"])
        sent = wire(data["x"], data["before"], values)
        np.testing.assert_array_equal(values, data["prediction"])
        np.testing.assert_array_equal(sent, data["sent"])
    if (
        net.origin["parent"] != expected["parent"]
        or net.origin["evidence"] != expected["evidence"]
        or net.origin["config"]["route"] != expected["route"]
        or net.origin["epoch"] != expected["n"]
        or net.identity["sha256"] != expected["sha256"]
        or net.net.training
        or any(p.requires_grad for p in net.net.parameters())
    ):
        raise ValueError("Reloaded deployment contract differs")
    save_json(
        folder / "reload.json",
        dict(**expected, pid=os.getpid(), n_inputs=len(values), reload_max_deg=0.0, submit_max_deg=0.0),
    )


def verify_export(folder, model, eps, n):
    x = np.concatenate([e.x for e in eps])
    before = np.concatenate([e.before for e in eps])
    prediction = probe(model.deployment(), x)
    sent = wire(x, before, prediction)
    parent = wire(x, before, probe(model.deployment(previous=True), x))
    np.savez(folder / "probe.npz", x=x, before=before, prediction=prediction, sent=sent)
    sha = model.export(folder / "policy.pt", n)
    expected = {
        "sha256": sha,
        "parent": eps[0].parent,
        "route": model.cfg.route,
        "n": n,
        "evidence": model.evidence,
    }
    save_json(folder / "expected.json", expected)
    subprocess.run([sys.executable, __file__, "--verify", str(folder)], check=True)
    result = read_json(folder / "reload.json")
    if result["pid"] == os.getpid() or any(result[k] != v for k, v in expected.items()):
        raise ValueError("No independent deployment reload")
    return {
        "changed_wire": int((abs(sent - parent) > WIRE).sum()),
        "wire_n": len(x),
        "max_wire_deg": float(abs(sent - parent).max()),
        "reload_max_deg": result["reload_max_deg"],
        "reload_sha256": sha256_file(folder / "reload.json"),
    }


def publish(site, cfg, evidence, n):
    """Commit a release only after verification. Or explicitly carry forward a missed update."""
    route = cfg.route
    label = f"{route}{n}"
    pending = site / "releases" / f".{label}.incomplete"
    final = site / "releases" / label
    if final.exists():
        raise ValueError("Release opportunity already consumed")
    learner, previous, last = trainer(site, cfg, evidence, n)
    slots = training_batches(route)[n]
    eps, missing, sources = verified_batch(site, slots, evidence)
    pending.mkdir(exist_ok=False, parents=True)
    diag = learner.predict_batch(eps)
    old = learner.parent
    if eps:
        result = learner.update(eps)
    else:
        learner.round += 1
        result = {"actor_steps": 0, "q_steps": 0, "new_valid": 0, "skipped": "no usable grab", "eligible": 0}
    updated = result["actor_steps"] > 0
    if updated:
        if not all(change["changed"] for change in result["change"].values()):
            raise ValueError("Missing actor layer update")
        result.update(verify_export(pending, learner, eps, n))
    else:
        bound(last, learner.parent)
    save_json(pending / "update.json", {**result, **diag, "config": asdict(cfg), "missing": missing})
    learner.checkpoint(pending / "resume.pt")
    record = {
        "requested": label,
        "actual": f"{route}{learner.version}" if learner.version else "S0",
        "route": route,
        "evidence": evidence,
        "offered": [s.number for s in slots],
        "sources": sources,
        "parent": old,
        "s0": DS_ID["sha256"],
        "sha256": learner.parent,
        "previous_release": previous,
        "published": updated,
        "actor_steps": result["actor_steps"],
        "q_steps": result["q_steps"],
        "reload_max_deg": result.get("reload_max_deg"),
        "resume_sha256": sha256_file(pending / "resume.pt"),
        "update_sha256": sha256_file(pending / "update.json"),
    }
    save_json(pending / "release.json", record)
    pending.rename(final)
    publication(site, label, evidence)
    return record


def gradient_check(site, configs, evidence):
    """Disposable replicas with the same seed, replay and initialization. Never publish their weights."""
    eps, missing, _ = verified_batch(site, training_batches("A")[6][:2], evidence)
    result = {"missing": missing, "models": {}}
    if len(eps) == 2:
        for route, base in configs.items():
            control = replace(base, shuffle=True) if route == "A" else replace(base, weight="equal")
            models = []
            for c in (base, control):
                learner, _, _ = trainer(site, c, evidence, 6)
                update = learner.update(eps, steps=32)
                models.append((learner, update))
            diff = layer_report(models[0][0].actor, models[1][0].actor)
            x = np.concatenate([e.x for e in eps])
            action = abs(models[0][0].deployment().predict(x) - models[1][0].deployment().predict(x))
            result["models"][route] = {
                "real": models[0][1],
                "control": models[1][1],
                "reward_difference": diff,
                "max_reward_effect_deg": float(action.max()),
            }
    save_json(site / "first_pair.json", result)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, required=True)
    reload_check(parser.parse_args().verify)
