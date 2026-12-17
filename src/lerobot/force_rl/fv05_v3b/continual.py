"""Between-grasp update of the same joint actor. Never sends a command or edits a station record."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from lerobot.force_student.fv04 import features, load_policy
from lerobot.force_student.fv04_online import digest, successful_write
from lerobot.force_student.fv04_station import digest as contract_digest, opening_manifest
from lerobot.force_student.fv05_online_v3b import JointWindow

from ..fv05_continuous import RandomCycle
from ..fv05_data import WIRE
from .advantage import crossfit, export_scores
from .common import (
    S0,
    STUDY,
    archive,
    bound,
    fingerprint,
    load_arrays,
    paths,
    read,
    save,
    sha,
    table,
)
from .data import annotate, histories, read_force
from .deployment import export
from .learning import Corpus, atomic_checkpoint, gradients, load_state, losses, restore, validate


def check_role(contract: dict, identity: str, *, physical: bool):
    """Both the grant-time role and the recorded Owner context must name learning."""
    window = JointWindow(**contract["supported"])
    plan = contract["plan"]
    if not (
        contract["profile"] == STUDY
        and window.role == plan["role"] == "learning"
        and window.model == plan["model"] == "v3b"
        and window.parent_sha256 == identity == plan["sha256"]
        and window.evidence == ("physical" if physical else "mock")
        and plan["allow_replay"] is True
        and plan["design_only"] is (not physical)
        and plan["seconds"] == 5
        and plan["update"] is True
        and plan["exploration"] is False
        and window.goal == plan["goal"] == contract["target_N"]
        and window.slot == plan["slot"]
        and window.number == plan["number"]
        and contract["policy"]["sha256"] == identity
    ):
        raise ValueError("Evaluation, unauthorized, perturbed or foreign episodes cannot train v3b")
    return window


def verified_episode(folder: Path, identity, actor, *, physical: bool):
    """Admit real, unloaded grasps independently from the isolated CPU link test."""
    result = read(folder / "execution.json")
    score = result["score"]
    info = result["controller"]
    if (
        result["physical"] is not physical
        or result["identity"]["sha256"] != identity
        or read(folder / "preflight.json") != info
        or not result["window_pass"]
        or not score["complete"]
        or score["intervention"]
        or score["within_window_fault"]
        or not result["validation"]["valid"]
        or score["evidence_errors"]
        or result.get("failure")
    ):
        raise ValueError("Not an independently completed feedback window")
    w = check_role(info, identity, physical=physical)
    uid = result["identity"]["evidence"]["run_uid"]
    trace = folder / "trace"
    for name in ("control.jsonl", "raw_force.jsonl", "manifest.json"):
        bound(trace / name, result["stream_sha256"][name])
    meta = read(trace / "manifest.json")["metadata"]
    if (
        meta["backend"] != ("b601" if physical else "fake")
        or meta["fv04_supported"]["contract"] != info["supported"]
        or meta["student_checkpoint"]["sha256"] != identity
    ):
        raise ValueError("Owner did not consume the approved learning snapshot")
    if physical:
        site = folder.parent
        latest = read(site / "closed.json")
        permit = read(site / "approval.json")
        token = read(site / "physical-consumed.json")
        claim = read(site / "owner-claimed.json")
        item = latest["item"]
        stamp = meta["student_grasp_permission"]["stamp"]
        observed = meta["student_observation_context"]
        if (
            folder.name != "physical-01"
            or permit.get("purpose") != "fv05_v3b_attended"
            or permit["purpose"] != token["purpose"]
            or token["authority_id"] != permit["authority_id"]
            or token["session"] != folder.name
            or permit["station_path"] != site.resolve().as_posix()
            or not permit["authorization_source"].strip()
            or permit["station"] != site.name
            or item["station"] != site.name
            or not (permit["slot"] == item["slot"] == w.slot == info["slot"])
            or not (permit["number"] == item["number"] == w.number)
            or not (permit["target_N"] == item["target_N"] == w.goal == token["target"])
            or not (permit["profile"] == info["profile"] == STUDY)
            or not (permit["method"] == info["method"] == item["method"] == "v3b")
            or permit["code"] != info["revision"]
            or latest["version"] != info["revision"]
            or item["plan"] != info["plan"]
            or permit["contract_sha256"] != contract_digest(info)
            or token["contract"] != sha(folder / "preflight.json")
            or latest["post"] != sha(site / "post-stop.json")
            or not (claim["attempt"] == stamp["attempt"] == observed["stamp"]["attempt"])
            or stamp["producer"] != "station_operator"
            or claim["attempt"]["object_id"] != "development_bottle_" + w.slot
            or observed["target"]["target_force_N"] != w.goal
            or permit.get("role") != "learning"
            or claim["authority_id"] != permit["authority_id"]
            or sha(site / "approval.json") != token["approval"]
            or claim["approval"] != token["approval"]
            or latest["receipt"] != sha(folder / "execution.json")
            or not latest["reviewed"]
            or not latest["closed"]
            or not latest["disabled"]
            or not latest["resources_released"]
            or latest["operator_stop"]
            or (site / "STOP").exists()
            or (site.parent / "STOP").exists()
        ):
            raise ValueError("Unfinished or unauthorized physical update")
        opening_manifest(site)
    raw = read_force(trace, uid)
    seq, ts, arrivals, left, right = map(np.asarray, zip(*raw, strict=True))
    anchors = []
    for row, batch in histories(trace, uid, raw):
        p = row["student_prediction"]
        write = successful_write(row)
        x = features(batch)
        if (
            write is None
            or row["safety_override"]
            or row["clip_flags"]
            or row["close_sign"] != 1
            or row["gripper_action_source"] != "student"
            or row["teacher_active"]
            or row["force_target_effective_N"] != w.goal
            or p["target_N"] != w.goal
            or p["sha256"] != identity
            or p["feature_sha256"] != digest(x)
            or abs(float(actor.predict(x)[0]) - p["delta_close_deg"]) > 1e-6
        ):
            raise ValueError("Invalid learning submission")
        before = row["q_prev_sent_deg"]
        sent = row["q_sent_deg"] - before
        if abs(sent - p["delta_close_deg"]) > WIRE:
            raise ValueError("Unattributed change in a learning command")
        anchors.append(
            {
                "x": x[0],
                "tick": row["tick_id"],
                "anchor": row["decision_anchor_ns"],
                "write": write,
                "before": before,
                "sent": sent,
                "safe": row["q_after_safety_deg"] - before,
                "measured": row["q_measured_deg"],
                "proposal": p["delta_close_deg"],
                "mean": p["delta_close_deg"],
                "perturb": 0.0,
                "event": -1,
                "clean": True,
                "left": row["force_left_N"],
                "right": row["force_right_N"],
                "force_ns": row["force_timestamp_ns"],
                "arrival_ns": row["force_arrival_timestamp_ns"],
                "position_ns": row["joint_receive_timestamp_ns"],
            }
        )
    if not anchors or len(anchors) != score["accepted"] or len(anchors) != result["replay_equal"]:
        raise ValueError("No complete set of learning submissions")
    data = {k: np.array([r[k] for r in anchors]) for k in anchors[0]}
    edges = np.array([score["primary"][k] for k in ("start_ns", "end_ns")])
    data["remaining"] = ((edges[1] - data["anchor"]) / (edges[1] - edges[0])).astype("f4")
    program = RandomCycle([w.goal], [5.0], "build")
    metrics = annotate(
        data, seq, ts, arrivals, np.column_stack((left, right)), edges, program, score["window"]["max_gap_ns"]
    )
    return data, {
        "uid": uid,
        "parent": identity,
        "site": folder.parent.name,
        "station": folder.name,
        "execution": sha(folder / "execution.json"),
        "visible": "v3b",
        "v3b_role": "learning",
        "accepted": len(anchors),
        "object": w.slot,
        "passed": bool(result["force_pass"]),
        "stages": metrics,
    }


def extend(c, seq):
    """Append each new whole grasp, never a fabricated transition or evaluation episode."""
    historic = c.d
    top = list(c.top)
    uids = {row["uid"] for row in top}
    blocks = [historic]
    for data, row in seq:
        if row["uid"] in uids or row["v3b_role"] != "learning":
            raise ValueError("Reused or ineligible training UID")
        uids.add(row["uid"])
        group = row["group"]
        if group < 26 or row["split"] != "train":
            raise ValueError("Tail learning groups must be new training records")
        size = len(data["x"])
        data.update(
            grasp=np.full(size, len(top), dtype="i4"),
            group=np.full(size, group),
            fold=np.full(size, group % 5),
            split=np.zeros(size, dtype=int),
        )
        if set(data) != set(historic):
            raise ValueError("Incompatible training episode schema")
        blocks.append(data)
        top.append(row)
    return {k: np.concatenate([a[k] for a in blocks]) for k in historic}, top


def memory(cfg, dest, original_corpus, state):
    """Reconstruct replay from immutable sources; the checkpoint only needs hashes and UIDs."""
    source = dest / "new_experience.json"
    if "update_evidence" not in state:
        if source.exists() or state["parent"] != S0:
            raise ValueError("An initial checkpoint cannot consume external replay")
        return original_corpus
    doc = read(bound(source, state["update_evidence"]))
    if (
        state.get("evidence") != "physical"
        or doc["kind"] != "physical"
        or doc["parent"] != state["parent"]
        or not doc["added"]
    ):
        raise ValueError("Unverified version or mock replay")
    seq = [(load_arrays(bound(Path(r["path"]), r["digest"])), r) for r in doc["added"]]
    d, rows = extend(original_corpus, seq)
    scores = load_arrays(bound(dest / "scores.npz", doc["scores"]))
    if (
        not np.array_equal(scores["ix"], np.flatnonzero(np.isfinite(d["g"])))
        or [r["uid"] for r in rows if r["split"] == "train"] != state["train_uids"]
    ):
        raise ValueError("Mismatched replay records")
    return Corpus(cfg, d, rows, scores, original_corpus.base, original_corpus.keep.numpy())


def verified_parent(cfg, parent):
    """Bind the on-disk policy, CPU receipt, training state, role and exact source inventory."""
    record = read(parent / "candidate.json")
    readiness = read(parent / "reload.json")
    identity = record["sha256"]
    if (
        readiness["ok"] is not True
        or readiness["sha256"] != identity
        or readiness["q"] != record["origin"]["q"]
        or readiness["wire"]["ok"] is not True
    ):
        raise ValueError("The previous version is not verified")
    artifact, _, origin = load_policy(bound(parent / record["file"], identity))
    if (
        origin != record["origin"]
        or origin["study"] != STUDY
        or origin["s0"] != S0
        or origin["source"] != "fv05_v3b_joint"
        or origin["evidence"] != "physical_replay"
    ):
        raise ValueError("Unverified parent provenance")
    state = load_state(bound(parent / record["training_state"], origin["training_state_sha256"]))
    base_dir = paths(cfg)[-1]
    hashes = {
        "config": fingerprint(state["config"]),
        "manifest": sha(base_dir / "manifest.json"),
        "labels": sha(base_dir / "scores.npz"),
    }
    if (
        state["study"] != STUDY
        or state.get("evidence", "physical") != "physical"
        or state["steps"] != origin["updates"]
        or state["epoch"] != origin["epoch"]
        or state["hashes"] != hashes
        or origin["hashes"] != hashes
        or state["parent"] != origin["parent"]
        or state["train_uids"] != origin["training_uids"]
    ):
        raise ValueError("Different parent state or historical sources")
    return record, state, artifact


def fit_fresh(cfg, parent, destination, folders, *, mock):
    """Only after a closed terminal window. All output is staged, never made live."""
    record, prior, artifact = verified_parent(cfg, parent)
    identity = record["sha256"]
    if not folders or destination.exists():
        raise ValueError("Use a nonempty new batch and an unused destination")
    destination.mkdir(parents=True, exist_ok=False)
    base = Corpus.load(cfg)
    prev = memory(cfg, parent, base, prior)
    if set(prior["train_uids"]) != {r["uid"] for r in prev.top if r["split"] == "train"}:
        raise ValueError("Replay does not belong to this parent")
    settings = prior["config"]
    net, opt, rng = restore(prev, settings, prior)
    actor = net.deploy(record["origin"]["q"])
    if any(not torch.equal(w, artifact.state_dict()[k]) for k, w in actor.state_dict().items()):
        raise ValueError("Training state does not recover the verified policy")
    group = max(r["group"] for r in prev.top) + 1
    additions = []
    seen = {r["uid"] for r in prev.top}
    for folder in folders:
        try:
            data, row = verified_episode(folder, identity, actor, physical=not mock)
            if row["uid"] in seen:
                raise ValueError("A physical attempt may enter replay only once")
            seen.add(row["uid"])
            if Path(row["uid"]).name != row["uid"] or row["uid"] in ("", ".", ".."):
                raise ValueError("Invalid training UID")
            path = destination / "samples" / (row["uid"] + ".npz")
            archive(path, **data)
            row.update(path=str(path.resolve()), digest=sha(path), group=group, fold=group % 5, split="train")
            additions.append((data, row))
        except Exception as exc:
            save(
                destination / "rejected.json",
                {
                    "folder": str(folder),
                    "error": repr(exc),
                    "preserved": [r["uid"] for _, r in additions],
                    "steps": 0,
                },
            )
            raise
    extended, rows = extend(prev, additions)
    scores, report = crossfit(extended, rows, seed=settings["seed"])
    export_scores(destination, extended, rows, scores, report)
    evidence = {
        "added": rows[len(base.top) :],
        "scores": sha(destination / "scores.npz"),
        "kind": "isolated_rehearsal" if mock else "physical",
        "parent": identity,
    }
    save(destination / "new_experience.json", evidence)
    c = Corpus(settings, extended, rows, scores, base.base, base.keep.numpy())
    # Preserve the units under which the optimizer and heads were fitted.
    if c.scale != prior["scales"]:
        c.set_scales(prior["scales"])
    c.event_metric = settings.get("event_metric", False)
    c.fresh_anchors = c.anchors[c.anchors >= len(prev.x)]
    fresh = c.train[c.train >= len(prev.x)]
    if not len(fresh) or not len(c.fresh_anchors):
        raise ValueError("No attributable fresh experience")
    updates, stats, gr = 0, [], []
    epoch = prior["epoch"] + 1
    net.train()
    # Four shuffled complete passes on the new grasp(s); matched quantity from old train only.
    for repeat in range(4):
        batch = rng.permutation(fresh)
        half = settings["batch"] // 2
        for pos in range(0, len(batch), half):
            new = batch[pos : pos + half]
            ix = np.r_[new, rng.choice(prev.train, len(new))]
            opt.zero_grad(set_to_none=True)
            raw, weights, counts = losses(net, c, ix, rng, settings)
            objective = sum(weights[k] * v for k, v in raw.items())
            if pos == 0:
                gr.extend(gradients(net, raw, weights, counts, epoch, prior["steps"] + updates))
            if not torch.isfinite(objective):
                raise FloatingPointError("Invalid incremental update")
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            updates += 1
            stats.append(
                dict(
                    pass_number=repeat + 1,
                    new=len(new),
                    old=len(new),
                    loss=float(objective.detach()),
                    **{k: float(v.detach()) for k, v in raw.items()},
                )
            )
    dev, _ = validate(net.eval(), c)
    fixed = fixed_review(base, prior, net)
    save(destination / "fixed_dev.json", fixed)
    target = net.deploy(record["origin"]["q"])
    before = actor.predict(c.d["x"][fresh])
    after = target.predict(c.d["x"][fresh])
    if not np.isfinite(after).all() or np.array_equal(before, after):
        raise ValueError("No valid actor update")
    checkpoint = {
        **prior,
        "network": net.state_dict(),
        "optimizer": opt.state_dict(),
        "random": rng.bit_generator.state,
        "torch_random": torch.get_rng_state(),
        "epoch": epoch,
        "steps": prior["steps"] + updates,
        "parent": identity,
        "train_uids": [r["uid"] for r in rows if r["split"] == "train"],
        "folds": [(r["uid"], r["split"], r["fold"]) for r in rows],
        "update_evidence": sha(destination / "new_experience.json"),
        "evidence": "mock" if mock else "physical",
        "finished": True,
    }
    state_path = destination / ("mock_only.pt" if mock else "updated.pt")
    atomic_checkpoint(state_path, checkpoint)
    table(destination / "gradients.csv", gr)
    table(destination / "train_metrics.csv", stats)
    if mock:
        # This is deliberately not a deployment checkpoint. Materialize no usable mock policy.
        clone, _, _ = restore(c, settings, load_state(state_path))
        reloaded = clone.deploy(record["origin"]["q"]).predict(c.d["x"][fresh])
        np.testing.assert_array_equal(after, reloaded)
    else:
        export(cfg, c, state_path, record["origin"]["q"], destination, parent=identity)
    summary = {
        "parent": identity,
        "mock": mock,
        "state_sha256": sha(state_path),
        "uid_count": len(additions),
        "rows": len(fresh),
        "updates": updates,
        "cumulative_steps": prior["steps"] + updates,
        "dev": dev,
        "fixed_dev_sha256": sha(destination / "fixed_dev.json"),
        "staged": True,
        "made_live": False,
        "touched_device": False,
        "max_policy_delta_deg": float(abs(after - before).max()),
        "next_step": "Never deploy a mock" if mock else "Verify separately in a fresh CPU process",
    }
    save(destination / "update.json", summary)
    return summary


def fixed_review(c, previous, updated):
    """Score both snapshots on the original development inputs, event IDs and scales."""
    c.event_metric = previous["config"].get("event_metric", False)
    c.set_scales(previous["scales"])
    with torch.random.fork_rng(devices=[]):
        original = restore(c, previous["config"], previous)[0].eval()
    before = validate(original, c, detailed=True)[0]
    after = validate(updated.eval(), c, detailed=True)[0]
    if before["high_count"] != after["high_count"]:
        raise ValueError("A fixed review cannot change label support")
    return {
        "before": before,
        "after": after,
        "same_original_development_ids": True,
        "v3b_screen_used": False,
        "lower_loss": after["dev_objective"] < before["dev_objective"],
    }


def check_switch(cfg, parent, folder):
    """Load a staged mock update in a fresh CPU process. Keep both policies strictly in memory."""
    rec, previous, actor = verified_parent(cfg, parent)
    identity = rec["sha256"]
    result = read(folder / "summary.json")
    run = folder / "step"
    if (
        result["parent"] != identity
        or result["mock"] is not True
        or result["made_live"]
        or result["screen_rejected"] != 24
        or not result["mock_as_physical_rejected"]
        or (run / "candidate.pt").exists()
    ):
        raise ValueError("Expected a completed isolated link test")
    state_file = bound(run / "mock_only.pt", result["state_sha256"])
    st = load_state(state_file)
    receipt = read(bound(run / "new_experience.json", st["update_evidence"]))
    if (
        st["parent"] != identity
        or st["evidence"] != "mock"
        or receipt["kind"] != "isolated_rehearsal"
        or st["steps"] != previous["steps"] + result["updates"]
        or receipt["parent"] != identity
    ):
        raise ValueError("A mock update cannot cross an evidence boundary")
    c = Corpus.load(cfg)
    try:
        export(cfg, c, state_file, rec["origin"]["q"], run, parent=identity)
    except ValueError:
        pass
    else:
        raise AssertionError("An isolated mock was deployable")
    data, row = verified_episode(folder / "learning-only", identity, actor, physical=False)
    if row["uid"] != receipt["added"][-1]["uid"] or row["execution"] != receipt["added"][-1]["execution"]:
        raise ValueError("Unrelated learning record")
    joint, _, _ = restore(c, st["config"], st)
    fixed = fixed_review(c, previous, joint)
    save(folder / "fixed_dev.json", fixed)
    policy = joint.eval().deploy(rec["origin"]["q"])
    # No version change can occur inside this loop. Swap only between complete dry replays.
    ordered = []
    for model in (actor, policy, actor):
        ordered.append(np.array([model.predict(x[None])[0] for x in data["x"]]))
    np.testing.assert_array_equal(ordered[0], ordered[2])
    np.testing.assert_allclose(ordered[0], data["sent"], rtol=0, atol=WIRE)
    difference = abs(ordered[1] - ordered[0])
    if not np.isfinite(difference).all() or not difference.max() > 0:
        raise ValueError("No usable policy change in the shadow slot")
    bound(parent / rec["file"], identity)
    doc = {
        "parent": identity,
        "ticks_per_pass": len(difference),
        "parent_unchanged": True,
        "fixed_before": fixed["before"]["dev_objective"],
        "fixed_after": fixed["after"]["dev_objective"],
        "changed_ticks": int((difference > 1e-6).sum()),
        "max_abs_delta_deg": float(difference.max()),
        "rollback_exact": True,
        "mock_export_rejected": True,
        "mock": True,
        "made_live": False,
        "device_io": False,
    }
    save(folder / "shadow.json", doc)
    return doc
