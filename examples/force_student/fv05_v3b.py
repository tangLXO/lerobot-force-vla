"""FV05 v3b only. This command does not open devices or issue a hardware grant."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import torch

from lerobot.force_rl.fv05_v3b.advantage import crossfit, export_scores
from lerobot.force_rl.fv05_v3b.common import (
    LEVELS,
    bound,
    original,
    paths,
    read,
    save,
    sha,
    table,
)
from lerobot.force_rl.fv05_v3b.data import build, dataset, inventory, source_files
from lerobot.force_rl.fv05_v3b.deployment import export, verify
from lerobot.force_rl.fv05_v3b.learning import (
    Corpus,
    architecture,
    load_state,
    parameter_delta,
    predict,
    restore,
    train,
    validate,
)

ROOT = Path(__file__).resolve().parents[2]
CHECKED_RULE = (
    "fewest stops, missing tails and missed T10, then fastest Pareto improvement "
    "or T10_s + late_MAE/0.10 + overshoot/0.25 over fixed q on the final learner"
)


def develop(cfg, *, resume):
    """Build or recover the fixed dataset, train only the corrected joint model and freeze q."""
    out = paths(cfg)[-1]
    if not resume and (out / "manifest.json").exists():
        raise FileExistsError("Use a fresh run ID or --resume to preserve existing evidence.")
    if not resume or not (out / "manifest.json").is_file():
        build(cfg)
    actual = inventory(cfg)
    records = read(out / "manifest.json")["entries"]
    if actual != [{k: r[k] for k in actual[0]} for r in records]:
        raise ValueError("Training inventory no longer matches the permitted source records")
    if resume:
        for row in records:
            source_files(row)
    if not resume or not (out / "ranking.json").exists():
        d, rows = dataset(out)
        scores, report = crossfit(d, rows, seed=cfg["seed"])
        export_scores(out, d, rows, scores, report)
        del d
    c = Corpus.load(cfg)
    train(c, cfg, resume=resume, name="aligned")
    finalize(c, cfg)


def check_point(c, folder):
    path = bound(folder / "best.pt", read(folder / "result.json")["best_sha256"])
    st = load_state(path)
    model = restore(c, st["config"], st)[0].eval()
    c.event_metric = st["config"].get("event_metric", False)
    stats, matrix = validate(model, c, detailed=True)
    changes = parameter_delta(
        architecture(c, st["history"], st["config"].get("local", False)).state_dict(), model
    )
    save(
        folder / "dev.json",
        {"metrics": stats, "changes": changes, "best_epoch": st["epoch"], "steps": st["steps"]},
    )
    table(folder / "force_dev.csv", matrix)
    return model, st


def select_level(sim, prefix="joint"):
    """Prefer a Pareto improvement in development. Otherwise report the unresolved trade-off.

    This only chooses one candidate for a screen. It is NOT a threshold to replace S0.
    """
    ref = sim["S0"]

    def key(q):
        cur = sim[f"{prefix}-{q:g}"]
        penalty = (cur["failed"], cur["incomplete"], cur["missing"])
        if not all(cur[m] is not None for m in ("late_mae_N", "overshoot_N")):
            return (*penalty, 2, float("inf"), q)
        dominant = all(cur[m] <= ref[m] for m in ("cap_ms", "late_mae_N", "overshoot_N"))
        cost = cur["cap_ms"] / 1000 + cur["late_mae_N"] / 0.10 + cur["overshoot_N"] / 0.25
        return (*penalty, int(not dominant), cur["cap_ms"] if dominant else cost, q)

    return min(LEVELS, key=key)


def action_checks(c, model, split, q):
    d = c.d
    ids = np.flatnonzero((d["split"] == split) & d["clean"])
    y = predict(model.deploy(q), d["x"][ids])
    base = c.ref[ids]
    actual = d["sent"][ids]
    rows = []
    for name, sub in (
        ("all", d["clean"]),
        ("natural", d["natural"]),
        ("pulse", d["event"] >= 0),
        ("recovery", d["recovery"]),
        ("steady", d["steady"]),
        ("natural_contact", (d["age_ms"] < 1000) & (d["stage"] == 0) & d["natural"]),
    ):
        mask = sub[ids]
        if not mask.any():
            continue
        delta = y[mask] - base[mask]
        rows.append(
            {
                "kind": name,
                "count": int(mask.sum()),
                "grasps": len(np.unique(d["grasp"][ids[mask]])),
                "s0_action_mae_deg": float(np.mean(abs(actual[mask] - base[mask]))),
                "joint_action_mae_deg": float(np.mean(abs(actual[mask] - y[mask]))),
                "mean_delta_deg": float(delta.mean()),
                "mean_abs_delta_deg": float(abs(delta).mean()),
                "p99_abs_delta_deg": float(np.percentile(abs(delta), 99)),
                "more_closing": int((delta > 1e-5).sum()),
                "more_opening": int((delta < -1e-5).sum()),
            }
        )
    return rows


def finalize(c, cfg, *, variant="aligned", seed=870310):
    """Only the predeclared development cases and the development split determine selection."""
    from fv05_v3b_loop import screen

    out = paths(cfg)[-1]
    model, st = check_point(c, out / variant)
    dest = out / ("release" if variant == "aligned" else "selected")
    dest.mkdir(exist_ok=True)
    policies = {"S0": c.base, **{f"joint-{q:g}": model.deploy(q) for q in LEVELS}}
    sim = screen(dest, policies, name="development")
    level = select_level(sim, "joint")
    source = out / variant / "best.pt"
    digest = sha(source)
    decision = {
        "epoch": st["epoch"],
        "steps": st["steps"],
        "level": level,
        "state": digest,
        "development": sim[f"joint-{level:g}"],
        "reference": sim["S0"],
        "rule": CHECKED_RULE,
        "historical_tail_previously_reviewed_for_prior": True,
        "selection_used_tail": False,
        "fresh_simulation_seed": seed,
    }
    if (dest / "selection.json").exists() and read(dest / "selection.json") != decision:
        raise ValueError("The locked final decision changed. Use a fresh run.")
    save(dest / "selection.json", decision)
    if not (dest / "best.pt").exists():
        shutil.copyfile(source, dest / "best.pt")
    record = export(cfg, c, bound(dest / "best.pt", digest), level, dest)
    table(dest / "actions_dev.csv", action_checks(c, model, 1, level))
    if (
        variant == "aligned"
        and (out / "steady_decision.json").exists()
        and read(out / "steady_decision.json")["adopt"]
    ):
        return
    save(
        out / "FINAL.json",
        {
            "candidate": f"{dest.name}/candidate.pt",
            "sha256": record["sha256"],
            "use": "research",
            "hardware_authorized": False,
        },
    )
    print("Locked candidate", record["sha256"], decision, flush=True)


def goal_review(c, actor, level, location):
    """Read only the training steady states and the original paired development simulator."""
    with (location / "sim_development.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["policy"] == f"joint-{level:g}"]
    if len(rows) != 24 or {int(r["seed"]) for r in rows} != set(range(17340, 17346)):
        raise ValueError("Wrong development scenarios")
    idx = c.steady
    shift = predict(actor, c.d["x"][idx]) - c.ref[idx]
    goals = c.d["x"][idx, 8]
    drift = {f"{g:.1f}": float(shift[goals == g].mean()) for g in np.unique(goals)}
    costs = {}
    for g in (2.0, 3.0):
        subset = [r for r in rows if float(r["target_N"]) == g]
        if len(subset) != 12:
            raise ValueError("Missing paired development cases")
        cases = [
            float(r["cap_ms"]) / 1000 + float(r["late_mae_N"]) / 0.10 + float(r["overshoot_N"]) / 0.25
            for r in subset
            if r["late_mae_N"] and r["overshoot_N"]
        ]
        costs[f"{g:.1f}"] = float(np.mean(cases)) if cases else None
    sim = read(location / "sim_development.json")[f"joint-{level:g}"]
    return {
        "q": level,
        "drift_deg": drift,
        "cost_by_goal": costs,
        "max_drift_deg": max(abs(drift[key]) for key in costs),
        **{k: sim[k] for k in ("failed", "incomplete", "missing")},
    }


def improves(first, second):
    """Enforce the registered development rule without reading the simulation recheck."""
    if any(second[k] > first[k] for k in ("failed", "incomplete", "missing")):
        return False
    old = list(first["cost_by_goal"].values())
    new = list(second["cost_by_goal"].values())
    if None in new or None in old:
        return False
    return bool(
        second["max_drift_deg"] < first["max_drift_deg"] and max(new) < max(old) and sum(new) < sum(old)
    )


def stabilize(cfg, folder, *, resume):
    """Fit only the observed per-goal residual correction of the same joint learner."""
    from fv05_v3b_loop import screen

    from lerobot.force_rl.fv05_v3b.continual import verified_parent

    out = paths(cfg)[-1]
    record, _, old = verified_parent(cfg, out / "release")
    pin = {
        "source": record["sha256"],
        "change": "only compute equal-goal squared drift within condition, training measured anchors",
        "eligibility": "same q selection rule per fit. Replace the pooled bias fit only for no additional stops, incomplete tails or unconfirmed T10, smaller maximum absolute mean drift on training steady 2 & 3 N, lower development mean cost and lower worst per-goal cost. cost = cap_ms/1000 + late_mae_N/.10 + overshoot_N/.25",
        "development_seed": 17340,
        "new_check_seed": 168140,
        "new_physical_data": 0,
        "old_model_source": "aligned",
        "stage": "steady",
    }
    if (out / "predecision.json").exists():
        if read(out / "predecision.json") != pin:
            raise ValueError("A different rule was recorded")
    else:
        save(out / "predecision.json", pin)
    settings = {**cfg, **read(folder / "steady.json")}
    if settings != {**cfg, "per_goal_bias": True}:
        raise ValueError("The goal correction cannot vary other knobs")
    c = Corpus.load(settings)
    train(c, settings, resume=resume, name="steady")
    model, _ = check_point(c, out / "steady")
    policies = {"S0": c.base, **{f"joint-{q:g}": model.deploy(q) for q in LEVELS}}
    rows = screen(out / "steady", policies, name="development")
    level = select_level(rows)
    pooled = goal_review(c, old, record["origin"]["q"], out / "release")
    separate = goal_review(c, model.deploy(level), level, out / "steady")
    doc = {
        "pooled": pooled,
        "separate": separate,
        "adopt": improves(pooled, separate),
        "rule_sha256": sha(out / "predecision.json"),
        "uses_test": False,
    }
    if (out / "steady_decision.json").exists() and doc != read(out / "steady_decision.json"):
        raise ValueError("Changed development decision")
    save(out / "steady_decision.json", doc)
    print("Per-goal correction adopted", doc["adopt"], flush=True)
    if doc["adopt"]:
        finalize(c, settings, variant="steady", seed=pin["new_check_seed"])


def sealed(cfg, out):
    """One frozen candidate. No selection or updates are performed here."""
    from fv05_v3b_loop import screen

    from lerobot.force_rl.fv05_v3b.evaluation import head_diagnostics

    decision, rec, reload = [read(out / k) for k in ("selection.json", "candidate.json", "reload.json")]
    if not reload["ok"] or reload["sha256"] != rec["sha256"] or decision["level"] != rec["origin"]["q"]:
        raise ValueError("Checkpoint must pass CPU verification before the sealed report")
    bound(out / "candidate.pt", rec["sha256"])
    st = load_state(bound(out / rec["training_state"], decision["state"]))
    c = Corpus.load(cfg)
    c.event_metric = True
    model = restore(c, st["config"], st)[0].eval()
    level = decision["level"]
    a = model.deploy(level)
    stats, force = validate(model, c, split=2, detailed=True)
    table(out / "force_test.csv", force)
    actions = action_checks(c, model, 2, level)
    stats["unconditional_action_mae_deg"] = stats.pop("action_mae")
    stats["deployed_action_mae_deg"] = next(r["joint_action_mae_deg"] for r in actions if r["kind"] == "all")
    table(out / "actions_test.csv", actions)
    independent = screen(
        out, {"S0": c.base, "v3b": a}, seed=decision.get("fresh_simulation_seed", 91240), name="sealed"
    )
    save(
        out / "test.json", {"sha256": rec["sha256"], "q": level, "metrics": stats, "simulation": independent}
    )
    head_diagnostics(c, model, out, level)
    print("Locked test:", independent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "run-offline",
            "stabilize",
            "verify-exports",
            "all-ticks",
            "plan-field",
            "validate",
            "prepare-data",
            "score",
            "finalize",
            "rehearse-update",
            "update-between",
            "audit",
            "check-switch",
        ),
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fv05_v3b/checked.json")
    parser.add_argument("--resume", action="store_true", help="Resume a complete epoch boundary")
    parser.add_argument("--name", default="learning-check")
    parser.add_argument("--episode", action="append", type=Path)
    parser.add_argument("--parent", type=Path, help="Verified parent candidate directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = {**read(args.config), **read(args.config.parent / "aligned.json")}
    out = paths(cfg)[-1]
    original(cfg)
    parent = args.parent or out / "release"
    if not args.parent and (out / "FINAL.json").exists():
        chosen = read(out / "FINAL.json")
        if chosen["candidate"] not in ("release/candidate.pt", "selected/candidate.pt"):
            raise ValueError("Unexpected research directory")
        parent = bound(out / chosen["candidate"], chosen["sha256"]).parent
    if args.command in ("prepare-data", "score") and (out / "ranking.json").exists():
        raise FileExistsError("Use a new run ID. These training labels are already pinned.")
    if args.command == "prepare-data":
        build(cfg)
    elif args.command == "audit":
        from lerobot.force_rl.fv05_v3b.audit import audit

        results = audit(cfg)
        print("Reconciled", results["accepted"], "actions", results["clock"])
    elif args.command == "score":
        d, rows = dataset(out)
        scores, report = crossfit(d, rows, seed=cfg["seed"])
        export_scores(out, d, rows, scores, report)
    elif args.command == "run-offline":
        develop(cfg, resume=args.resume)
    elif args.command == "stabilize":
        stabilize(cfg, args.config.parent, resume=args.resume)
    elif args.command == "finalize":
        finalize(Corpus.load(cfg), cfg)
    elif args.command == "verify-exports":
        print(verify(cfg, parent))
    elif args.command == "all-ticks":
        from lerobot.force_rl.fv05_v3b.deployment import full_replay

        print(full_replay(cfg, parent))
    elif args.command == "plan-field":
        from fv05_v3b_field import rehearse

        print(rehearse(cfg, parent))
    elif args.command == "rehearse-update":
        from fv05_v3b_field import rehearse_update

        print(rehearse_update(cfg, parent, args.name))
    elif args.command == "check-switch":
        from lerobot.force_rl.fv05_v3b.continual import check_switch

        if Path(args.name).name != args.name or args.name in ("", ".", ".."):
            raise ValueError("Invalid rehearsal name")
        print(check_switch(cfg, parent, parent / "diagnostics" / args.name))
    elif args.command == "update-between":
        from lerobot.force_rl.fv05_v3b.continual import fit_fresh

        if (
            not args.episode
            or not args.parent
            or not args.name
            or args.name in (".", "..")
            or Path(args.name).name != args.name
        ):
            raise ValueError("Specify a verified --parent, --episode directories and a unique --name")
        print(fit_fresh(cfg, args.parent.resolve(), out / "updates" / args.name, args.episode, mock=False))
    elif args.command == "validate":
        sealed(cfg, parent)


if __name__ == "__main__":
    main()
