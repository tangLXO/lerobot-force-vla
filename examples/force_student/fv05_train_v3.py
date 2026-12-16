"""FV05 v3a training on B23 learning opportunities only. This executable has no device mode."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from lerobot.force_rl.fv05_data import Episode
from lerobot.force_rl.fv05_learning_v3 import Options, Trainer, replay_masks, stages
from lerobot.force_rl.fv05_plan import training_batches
from lerobot.force_rl.fv05_release import bound
from lerobot.force_rl.fv05_retest import STANDARD
from lerobot.force_student.fv04 import load_policy
from lerobot.force_student.fv04_ds42 import DS_ID
from lerobot.force_student.fv05_cycle_v3 import export_schedule
from lerobot.force_student.pilot_data import sha256_file

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/fv05_v3/B23-04"
PINS = ROOT / "research/tasks/FV-05-SAC-RWR/v3a/training_inputs.json"


def receipt(path, report):
    """Never expose an incomplete result as a completed run."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
    tmp.replace(path)


def pinned_inputs(source):
    pins = json.loads(PINS.read_bytes())
    for filename in ("inputs/S0.pt", "inputs/retention.npz", "inputs/S0.json"):
        bound(source / filename, pins[filename])
    return pins


def historical(source, route):
    """Use the immutable small subset previously checked against raw traces and unload receipts."""
    pins = pinned_inputs(source)
    groups = []
    for n in (6, 10):
        batch = []
        for slot in training_batches(route)[n]:
            name = f"F{slot.number:03}/episode.pt"
            path = bound(source / name, pins[name])
            e = Episode.restore(torch.load(path, weights_only=True, map_location="cpu"))
            if (
                e.evidence != "physical"
                or e.visible != slot.learn
                or e.pair != slot.block
                or e.sign != {"+": 1, "-": -1}[slot.sign]
                or e.parent != STANDARD[slot.version]
                or e.version != (0 if n == 6 else 6)
                or e.end_reason != "timed"
            ):
                raise ValueError(f"训练来源不匹配 {name}")
            batch.append(e)
        groups.append(batch)
    return groups


def cold_start(trainer, inputs, eps):
    """Check the no-exploration actor and the float32-radian command path on identical states."""
    net, _, _ = load_policy(inputs / "S0.pt")
    actor = trainer.deployment()
    x = np.concatenate([e.x for e in eps])
    before = np.concatenate([e.before for e in eps])
    a, b = actor.predict(x), net.predict(x)

    # The original FV04 static fixture uses the same measured position and recorded dt.
    def wire(action):
        target = before + np.clip(action, -3000 * x[:, 4], 3000 * x[:, 4])
        q = np.clip(target, np.maximum(-270.0, x[:, 2] - 100.0), np.minimum(0.0, x[:, 2] + 100.0))
        return np.deg2rad(q).astype("<f4")

    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(wire(a), wire(b))
    for one in x[:: max(1, len(x) // 32)]:
        np.testing.assert_array_equal(actor.predict(one[None]), net.predict(one[None]))
    return {"n": len(x), "output_max_deg": 0.0, "simulated_wire_max_deg": 0.0}


def train(
    inputs,
    out,
    opt,
    first,
    next_batch=(),
    *,
    include_next=False,
    check_only=False,
    stop=lambda: False,
    source="physical",
):
    """Evaluate the next whole batch before optional continued offline, off-policy fitting."""
    if stop():
        raise InterruptedError("已收到停止请求")
    if opt.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前 Python 环境没有 CUDA，请选 CPU")
    out.mkdir(parents=True, exist_ok=False)
    if {e.uid for e in first} & {e.uid for e in next_batch} or {e.pair for e in first} & {
        e.pair for e in next_batch
    }:
        raise ValueError("Training and next-batch pairs overlap")
    learner = Trainer(inputs, opt, source=source)
    name = "SAC" if opt.route == "A" else "RWR"
    report = {
        "source": source,
        "options": asdict(opt),
        "s0": DS_ID["sha256"],
        "retention": learner.retention_hash,
        "check_only": check_only,
        "initial": cold_start(learner, inputs, first),
        "next_batch": [e.uid for e in next_batch],
        "training": [],
        "candidate": None,
        "held_out": [] if include_next else [e.uid for e in next_batch],
    }
    print(f"{name} 初始权重、输入与模拟提交一致，首组 {len(first)} 抓。", flush=True)
    for i, eps in enumerate((first, next_batch)):
        if not eps:
            break
        if stop():
            raise InterruptedError("已收到停止请求")
        if i:
            report["before_replay"] = learner.rank(eps)
            if not include_next or check_only:
                break
        if check_only:
            for e in eps:
                stages(e)
            report["pair_check"] = learner.rank(eps)
            masks = replay_masks(eps, opt.scope)
            report["available"] = {
                k: int(masks[k].sum()) for k in ("behavior", "recovery", "supported", "policy", "entropy")
            }
            continue
        folder = out / f"round-{i + 1}"
        folder.mkdir()

        def progress(n, total):
            if stop():
                raise InterruptedError("已收到停止请求")
            print(f"{name} 第 {len(report['training']) + 1} 组  {n}/{total}", flush=True)

        stats = learner.fit(eps, progress)
        if stop():
            raise InterruptedError("已收到停止请求")
        if opt.route == "A":
            np.savez_compressed(folder / "masks.npz", **replay_masks(learner.experience, opt.scope))
        step = (
            learner.save_candidate(folder, np.concatenate([e.x for e in eps]))
            if stats["actor_steps"]
            else None
        )
        if step:
            report["candidate"] = {"file": str(folder.relative_to(out) / "candidate.pt"), "sha256": step}
        stats.update(candidate=step, cumulative_actor=learner.a_steps, cumulative_q=learner.q_steps)
        receipt(folder / "update.json", stats)
        report["training"].append(
            {
                "round": i + 1,
                **{k: stats[k] for k in ("actor_steps", "q_steps", "candidate", "excluded", "drift_s0_deg")},
            }
        )
        print(
            f"{name} 更新完成  Actor {stats['actor_steps']} 步  Q {stats['q_steps']} 步  "
            f"可配对 {len(stats['paired'])} 对  排除 {len(stats['excluded'])} 对",
            flush=True,
        )
    if not check_only and report["candidate"] is None:
        print(f"{name} 没有可用的策略更新，未生成新权重。详见 update.json", flush=True)
    receipt(out / "report.json", report)
    return report


def variants(opt, ablate):
    yield "main", opt
    if not ablate:
        return
    for key, value in (("reward", "v2"), ("steady", 0.0)):
        if getattr(opt, key) != value:
            yield key, replace(opt, **{key: value})
    if opt.route == "A":
        for scope in "ABC":
            if scope != opt.scope:
                yield f"scope_{scope}", replace(opt, scope=scope)
        yield "shuffle", replace(opt, shuffle=True)
        yield "no_pair", replace(opt, pair_aux=0.0)
        for ratio in (0.125, 0.25, 0.5):
            if ratio != opt.q_ratio:
                yield f"ratio_{ratio}", replace(opt, q_ratio=ratio)
        for n in (4, 8):
            if n != opt.actor_interval:
                yield f"interval_{n}", replace(opt, actor_interval=n)
    else:
        yield "equal", replace(opt, equal=True)


def options(args, route):
    return Options(
        route=route,
        steady=args.sac_steady if route == "A" else args.rwr_steady,
        **{
            k: getattr(args, k)
            for k in (
                "scope",
                "q_ratio",
                "actor_interval",
                "actor_lr",
                "q_lr",
                "batch",
                "r_steps",
                "seed",
                "device",
                "noise_scale",
                "retention_scale",
                "q_scale",
                "match_n",
                "match_deg",
                "match_ms",
            )
        },
    )


def main(args):
    torch.set_num_threads(1)
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError("请选择一个新目录，已有结果不会覆盖")
    opts = [options(args, r) for r in {"both": "AR", "sac": "A", "rwr": "R"}[args.routes]]
    out.mkdir(parents=True)
    export_schedule(out / "design")
    result = {
        "kind": "fv05.v3a.offline",
        "split": args.split,
        "check_only": args.check_only,
        "input_pins_sha256": sha256_file(PINS),
        "runs": {},
    }
    for opt in opts:
        shared, later = historical(args.source, opt.route)
        for variant, cfg in variants(opt, args.ablate and not args.check_only):
            key = f"{opt.route}_{variant}"
            print(f"开始 {key}", flush=True)
            result["runs"][key] = train(
                args.source / "inputs",
                out / key,
                cfg,
                shared,
                later,
                include_next=args.split == "all",
                check_only=args.check_only,
            )
    receipt(out / "summary.json", result)
    print("检查完成，未更新权重。" if args.check_only else "离线作业完成，未部署。", out, flush=True)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--routes", choices=["both", "sac", "rwr"], default="both")
    p.add_argument("--split", choices=["shared", "all"], default="shared")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--scope", choices=list("ABC"), default="B")
    for key, val in (
        ("q-ratio", 0.25),
        ("actor-interval", 4),
        ("batch", 64),
        ("seed", 42),
        ("actor-lr", 1e-5),
        ("q-lr", 1e-4),
        ("r-steps", 64),
        ("sac-steady", 0.1),
        ("rwr-steady", 10.0),
        ("noise-scale", 0.4),
        ("q-scale", 0.4),
        ("retention-scale", 0.4),
        ("match-n", 0.25),
        ("match-deg", 0.5),
        ("match-ms", 40.0),
    ):
        p.add_argument("--" + key, type=type(val), default=val)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--ablate", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    main(arguments())
