"""Persist FV05 group boundaries and stage verified starts in a new directory, with no device I/O."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict

import numpy as np
import torch
from fv05_publish import verified_batch
from fv05_sources import choices_for

from lerobot.force_rl.fv05_continuous import GROUP, Program, check_resume_total, resolve_release
from lerobot.force_rl.fv05_data import Episode
from lerobot.force_rl.fv05_learning_v3 import Options, Trainer, stages
from lerobot.force_rl.fv05_release import bound, read_json
from lerobot.force_rl.fv05_reward import RandomUtility
from lerobot.force_student.fv04 import load_policy
from lerobot.force_student.pilot_data import sha256_file


def apply_training_options(trainer, requested):
    """Retune only future updates, after loading the old moments or replaying the original run."""
    previous = asdict(trainer.options)
    changes = {k: {"old": previous[k], "new": v} for k, v in asdict(requested).items() if previous[k] != v}
    editable = {"actor_lr", "batch", "seed", "steady", "match_n", "match_deg", "match_ms"}
    editable.update(
        {"q_lr", "q_ratio", "actor_interval", "scope"} if trainer.options.route == "A" else {"r_steps"}
    )
    if not changes.keys() <= editable:
        raise ValueError("断点续训只能调整当前训练方法适用的参数。")
    if not changes:
        return {}
    # Adam.load_state_dict restores the old parameter-group rates as well as the moments.
    # Change just the rates, keeping the same Parameter objects, steps and moment buffers.
    rates = [(trainer.opt, requested.actor_lr)]
    if requested.route == "A":
        rates.extend([(trainer.q_opt, requested.q_lr), (trainer.temp_opt, requested.q_lr)])
    for optimizer, rate in rates:
        optimizer.defaults["lr"] = rate
        for group in optimizer.param_groups:
            group["lr"] = rate
    if "seed" in changes:
        trainer.rng.manual_seed(requested.seed)
        trainer.shuffle_rng.manual_seed(requested.seed + 2431)
        trainer.sampling = np.random.default_rng(requested.seed)
        trainer.random_labels = np.random.default_rng(requested.seed + 2431)
    trainer.options = requested
    trainer.cfg = requested.config()
    return changes


def save_state(path, trainer, records, pending=()):
    """The caller publishes the SHA only after all learning state is written."""
    state = {
        "format": 1,
        "options": asdict(trainer.options),
        "evidence": trainer.source,
        "actor_sha": trainer.parent,
        "retention": trainer.retention_hash,
        "records": list(records),
        "version": trainer.version,
        "round": trainer.round,
        "actor_steps": trainer.a_steps,
        "q_steps": trainer.q_steps,
        "optimizer": trainer.opt.state_dict(),
        "rng": trainer.rng.get_state(),
        "shuffle_rng": trainer.shuffle_rng.get_state(),
        "sampling": json.dumps(trainer.sampling.bit_generator.state),
        "labels": json.dumps(trainer.random_labels.bit_generator.state),
        "replay": [e.state() for e in trainer.experience],
        "pending": [e.state() for e in pending],
    }
    if trainer.options.route == "A":
        state.update(
            q=trainer.q.state_dict(),
            target=trainer.target.state_dict(),
            q_optimizer=trainer.q_opt.state_dict(),
            temperature_optimizer=trainer.temp_opt.state_dict(),
            log_sigma=trainer.log_sigma.detach(),
            log_alpha=trainer.log_alpha.detach(),
        )
    tmp = path.with_suffix(".tmp")
    with tmp.open("xb") as f:
        torch.save(state, f)
    tmp.rename(path)
    return sha256_file(path)


def load_state(path, trainer, records, through, origin):
    """Restore Adam moments, target networks, sampling streams and complete native episode payloads."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["format"] != 1
        or state["actor_sha"] != trainer.parent
        or state["options"] != asdict(trainer.options)
        or state["evidence"] != trainer.source
        or state["retention"] != trainer.retention_hash
        or state["records"] != records
        or state["version"] != through
        or state["round"] * GROUP != through
        or len(state["replay"]) != through
        or len(state["pending"]) != len(records) - through
        or (through and (state["actor_steps"] != origin["updates"] or state["q_steps"] != origin["q_steps"]))
    ):
        raise ValueError("断点的权重、训练配置或进度不一致")
    trainer.experience = [Episode.restore(data) for data in state["replay"]]
    pending = [Episode.restore(data) for data in state["pending"]]
    all_eps = trainer.experience + pending
    if (
        len({e.uid for e in all_eps}) != len(all_eps)
        or any(
            e.evidence != trainer.source or trainer.options.route not in e.visible or e.end_reason != "timed"
            for e in all_eps
        )
        or any(e.parent != trainer.parent for e in pending)
        or (
            through
            and (
                [e.uid for e in trainer.experience] != origin["training_uids"]
                or [e.parent for e in trainer.experience] != origin["behavior_parents"]
            )
        )
    ):
        raise ValueError("断点中的经验与权重来源不一致")
    trainer.scores = {e.uid: stages(e) for e in trainer.experience}
    trainer.opt.load_state_dict(state["optimizer"])
    trainer.rng.set_state(state["rng"])
    trainer.shuffle_rng.set_state(state["shuffle_rng"])
    trainer.sampling.bit_generator.state = json.loads(state["sampling"])
    trainer.random_labels.bit_generator.state = json.loads(state["labels"])
    trainer.a_steps, trainer.q_steps = state["actor_steps"], state["q_steps"]
    trainer.version, trainer.round = through, state["round"]
    if trainer.options.route == "A":
        trainer.q.load_state_dict(state["q"])
        trainer.target.load_state_dict(state["target"])
        trainer.q_opt.load_state_dict(state["q_optimizer"])
        trainer.temp_opt.load_state_dict(state["temperature_optimizer"])
        with torch.no_grad():
            trainer.log_sigma.copy_(state["log_sigma"])
            trainer.log_alpha.copy_(state["log_alpha"])
    return pending


def install_actor(trainer, path):
    model, _, origin = load_policy(path)
    trainer.actor.load_state_dict(model.state_dict(), strict=True)
    trainer.parent = sha256_file(path)
    return origin


def load_start(site, lock, trainer):
    start = lock["continuation"]
    origin = install_actor(trainer, bound(site / "inputs/start.pt", start["sha256"]))
    if start["mode"] == "weights":
        return []
    path = bound(site / "inputs/start-state.pt", start["state_sha256"])
    return load_state(path, trainer, start["records"], start["through"], origin)


def verify_schedule(program, slots, eps):
    """Validate each newly read episode against the plan in effect when it was recorded."""
    for slot, e in zip(slots, eps, strict=True):
        if e.bursts != program.events(slot.number) or e.burst_budget_deg != (program.bursts or {}).get(
            "budget_deg"
        ):
            raise ValueError("实录探针时间表、幅度、拍数或方向与已确认的计划不符")
        if program.random is not None:
            planned = program.cycle(slot.number)
            u = e.utility
            if (
                not isinstance(u, RandomUtility)
                or not np.array_equal(u.goals, planned.goals)
                or not np.array_equal(u.dwell_s, planned.dwell_s)
                or u.probe != planned.probe_stage
            ):
                raise ValueError("实录目标力、各段时长或探针阶段与本批计划不符")


def verified_episodes(site, program, begin, end, evidence):
    slots = [program.slot(n) for n in range(begin, end + 1)]
    eps, missing, sources = verified_batch(site, slots, evidence)
    if (
        missing
        or len(eps) != len(slots)
        or any(
            e.version != program.base_epoch + ((s.number - 1) // GROUP) * GROUP or e.end_reason != "timed"
            for s, e in zip(slots, eps, strict=True)
        )
    ):
        raise ValueError("只能恢复完整且已核实卸载的抓次")
    verify_schedule(program, slots, eps)
    return eps, [sources[f"F{s.number:03}"] for s in slots]


def recover_legacy(source, program, trainer, through, check):
    """For older releases, accept a reconstruction only after exact tensor and counter comparisons."""
    print("旧版断点正在离线恢复优化器与经验，逐组核对已发布权重。", flush=True)
    for n in range(GROUP, through + 1, GROUP):
        check()
        eps, _ = verified_episodes(source, program, n - GROUP + 1, n, trainer.source)
        if any(e.parent != trainer.parent for e in eps):
            raise ValueError("旧版训练来源发生变化")
        trainer.fit(eps, lambda *_: check())
        folder = source / "training" / program.version_at(n)
        doc = read_json(folder / "release.json")
        model, _, origin = load_policy(bound(folder / "candidate.pt", doc["sha256"]))
        ref = model.state_dict()
        if (
            any(not torch.equal(t.cpu(), ref[k]) for k, t in trainer.actor.state_dict().items())
            or trainer.a_steps != doc["cumulative_actor"]
            or trainer.q_steps != doc["cumulative_q"]
            or [e.uid for e in trainer.experience] != origin["training_uids"]
        ):
            raise ValueError("旧版断点重放与保存权重不一致，可选择仅加载权重开新批")
        trainer.version, trainer.parent = n, doc["sha256"]
        print(f"已复核 {doc['version']} 全部策略参数和更新步数。", flush=True)


def stage_start(field, site, selection, program, configs, *, evidence="physical", check=lambda: None):
    """Create a self-contained local starting point. Never copy a launch token, STOP or device state."""
    name = selection["source"]
    source = (field / name).resolve()
    if (
        source.parent != field.resolve()
        or source == site.resolve()
        or selection not in choices_for(source, evidence=evidence)
    ):
        raise ValueError("历史批次已变化，请刷新并重新选择")
    original = read_json(bound(source / "lock.json", selection["source_lock"]))
    old = Program(**original["program"])
    if program.route != old.route:
        raise ValueError("权重与训练方法不匹配")
    if evidence == "physical":
        from lerobot.force_student.fv05_station import validate_lock

        validate_lock(original)
    check()
    n = selection["through"]
    actor, label = resolve_release(source, original, n, evidence=evidence)
    dest = site / "inputs/start.pt"
    shutil.copyfile(bound(actor, selection["sha256"]), dest)
    _, _, origin = load_policy(bound(dest, selection["sha256"]))
    start = {**selection, "evidence": evidence, "actor_lock": origin.get("lock_sha256"), "records": []}
    if label != selection["version"]:
        raise ValueError("初始策略编号不一致")
    if selection["mode"] == "weights":
        if not n or program.base_epoch != old.base_epoch + n:
            raise ValueError("权重必须来自已发布版本")
        start["through"] = 0
        return start
    if selection["mode"] != "resume" or program.base_epoch != old.base_epoch or set(configs) != {old.route}:
        raise ValueError("断点续训需保留原训练方法和权重版本。")
    requested = Options(**configs[old.route])
    done = selection["completed"]
    check_resume_total(program.total, done, n)
    if "order" in original:
        from lerobot.force_student.fv04_station import digest

        start["history_sha256"] = digest(original["order"][:done])
    # Legacy A4 must be reconstructed with the original Q schedule and random stream.
    trainer = Trainer(site / "inputs", Options(**original["configs"][old.route]), source=evidence)
    prior = original.get("continuation", {})
    records = list(prior.get("records", []))
    begin = len(records)
    records.extend(sha256_file(source / f"F{i:03}/record.json") for i in range(begin + 1, done + 1))
    pending = []
    if n > prior.get("through", 0):
        folder = source / "training" / label
        release = read_json(bound(folder / "release.json", selection["release"]))
        if "trainer_sha256" in release:
            install_actor(trainer, dest)
            state = bound(folder / "trainer.pt", release["trainer_sha256"])
            load_state(state, trainer, records[:n], n, origin)
        else:
            if prior or old.base_epoch:
                raise ValueError("续训状态缺失，不能重新初始化优化器")
            recover_legacy(source, old, trainer, n, check)
        begin = n
    elif prior:
        pending = load_start(source, original, trainer)
    if done > begin:
        extra, hashes = verified_episodes(source, old, begin + 1, done, evidence)
        if hashes != records[begin:]:
            raise ValueError("未更新组的实录已变化")
        pending.extend(extra)
    if (
        trainer.parent != selection["sha256"]
        or len(pending) != done - n
        or len(pending) > GROUP
        or any(e.parent != trainer.parent for e in pending)
    ):
        raise ValueError("断点进度或未更新组与权重不一致")
    check()
    start["training_changes"] = apply_training_options(trainer, requested)
    if start["training_changes"]:
        print(
            f"已沿用优化器状态，后续训练使用策略学习率 {requested.actor_lr:g}，批量 {requested.batch}。",
            flush=True,
        )
    start["records"] = records
    start["state_sha256"] = save_state(site / "inputs/start-state.pt", trainer, records, pending)
    print(f"恢复 {label}，已完成 {done} 抓，经验 {n} 抓，待更新 {len(pending)} 抓。", flush=True)
    return start
