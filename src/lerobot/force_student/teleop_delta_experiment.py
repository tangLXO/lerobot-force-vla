"""One fixed D regression output-coordinate experiment; offline only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .contact_ablation import EVENT_INDEX, EVENT_UID, ContactSampler, datasets, details
from .sweep_teleop import SweepGRU, cpu_prediction, shorten
from .teleop_contract import TeleopContract
from .train_teleop import fit, normalization, sha, split_plan, write_json


def delta_episodes(episodes):
    """Change only label coordinates, keeping every observation and row identity."""
    return [{**e, "y": e["y"] - e["lead"]} for e in episodes]


class AuditedSampler(ContactSampler):
    """Hash actual batch indices without changing the sampler's random stream."""

    def __init__(self, episodes, seed):
        """Initialize the unchanged D sampler and independent digest."""
        super().__init__(episodes, seed)
        self.digest = hashlib.sha256()

    def __call__(self, indices):
        """Record the exact indices passed to training."""
        result = super().__call__(indices)
        self.digest.update(result.astype("<i8").tobytes())
        return result


def stats(d):
    """Report separate strata and all reverse-closing row identities."""
    result = {}
    masks = {
        "contact_window": d["groups"] == 1,
        "alignment": d["alignment"],
        "hold": d["groups"] == 2,
        "hold_small": (d["groups"] == 2) & (abs(d["label_delta_deg"]) <= 0.05),
        "opening": d["groups"] == 3,
        "opening_moving": (d["groups"] == 3) & (d["label_delta_deg"] < -1e-9),
        "opening_stopped": (d["groups"] == 3) & (abs(d["label_delta_deg"]) <= 1e-9),
    }
    for name, mask in masks.items():
        error = d["error_deg"][mask]
        wrong = mask & (d["delta_deg"] > 0) & (d["label_delta_deg"] < 0)
        result[name] = {
            "n": int(mask.sum()),
            "mae": float(error.mean()) if len(error) else None,
            "p95": float(np.percentile(error, 95)) if len(error) else None,
            "wrong_close": int(wrong.sum()),
            "wrong_ids": list(
                zip(d["episode_uid"][wrong].tolist(), d["row_index"][wrong].tolist(), strict=True)
            ),
        }
    target = (d["episode_uid"] == EVENT_UID) & (d["row_index"] == EVENT_INDEX)
    if target.sum() != 1:
        raise ValueError("missing or duplicated retained failure")
    result["event"] = {
        k: float(d[k][target][0]) for k in ("delta_deg", "lead_deg", "prediction", "error_deg")
    }
    return result


def run(prepared, baseline, output):
    """Run exactly three folds by three seeds at the original 60-epoch budget."""
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    original, evidence = datasets(prepared)
    episodes = original[True]
    baseline_report = json.loads((baseline / "report.json").read_text())
    jobs = [j for j in baseline_report["results"] if j["arm"] == "D"]
    if len(jobs) != 9:
        raise ValueError("expected nine frozen D baselines")
    for p in baseline.glob("D_*"):
        evidence[str(p)] = {"sha256": sha(p), "mtime_ns": p.stat().st_mtime_ns}
    manifest = json.loads((prepared / "manifest.json").read_text())
    source = Path(next(e["source"] for e in manifest["episodes"] if e["episode_uid"] == EVENT_UID))
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    fields = (
        "tick_id",
        "phase",
        "q_prev_sent_deg",
        "q_measured_deg",
        "q_candidate_deg",
        "q_sent_deg",
        "delta_contact_deg",
        "delta_i_deg",
        "delta_p_deg",
        "force_mean_N",
        "send_status",
    )
    audit = [
        {"row_index": i, **{k: rows[i].get(k) for k in fields}}
        for i in range(EVENT_INDEX - 2, EVENT_INDEX + 3)
    ]
    write_json(output / "event_log_audit.json", {"source": str(source), "sha256": sha(source), "rows": audit})
    report = {
        "complete": False,
        "epochs": 60,
        "seeds": [42, 43, 44],
        "output": "close_sign * (q_sent - q_prev_sent), degrees per tick",
        "normalization": "unchanged training-only input stats; output stats refit to delta labels",
        "architecture": "GRU128x2 head64 history5",
        "evidence": evidence,
        "source_sha256": sha(Path(__file__)),
        "results": [],
        "acceptance": "separate paired contact direction/remaining lead, hold-small, release; no exact 19-degree or half-error gate; no further search if contact not improved",
    }
    write_json(output / "report.json", report)
    all_parts = {s: {"baseline": [], "delta": []} for s in (42, 43, 44)}
    for job in jobs:
        split, seed = job["split"], job["seed"]
        held = dict(split_plan(episodes))[split]
        training = [e for e in episodes if e["uid"] not in held]
        testing = [e for e in episodes if e["uid"] in held]
        if [e["uid"] for e in training] != job["training_episodes"]:
            raise ValueError("training order drift")
        norm_old = normalization(training)
        if norm_old != job["normalization"]:
            raise ValueError("baseline normalization drift")
        train, test = shorten(delta_episodes(training), 5), shorten(delta_episodes(testing), 5)
        norm = normalization(train)
        assert norm["feature_mean"] == norm_old["feature_mean"]
        assert norm["feature_scale"] == norm_old["feature_scale"]
        sampler = AuditedSampler(train, seed)
        # Reproduce the original D index stream independently, including all 60 epochs.
        expected = AuditedSampler(shorten(training, 5), seed)
        groups = np.concatenate([e["groups"] for e in training])
        pools = [np.flatnonzero(groups == i) for i in range(4)]
        rng = np.random.default_rng(seed + 1000)
        for _ in range(60 * ((len(groups) + 127) // 128)):
            ix = np.concatenate([rng.choice(p, 32, replace=True) for p in pools])
            rng.shuffle(ix)
            expected(ix)
        model, norm, curve, _ = fit(
            TeleopContract("trend7", "measured_offset", history=5),
            train,
            test,
            seed,
            60,
            "cuda",
            model_factory=lambda: SweepGRU(128, 2),
            fixed_normalization=norm,
            batch_sampler=sampler,
        )
        assert sampler.digest.hexdigest() == expected.digest.hexdigest()
        pred, _ = cpu_prediction(model, test, norm)
        name = f"D_{split}_seed{seed}"
        checkpoint = output / (name + ".pt")
        torch.save(
            {
                "contract": "offline_D_target_delta_v1",
                "state_dict": model.state_dict(),
                "normalization": norm,
                "seed": seed,
                "split": split,
                "training_episodes": job["training_episodes"],
                "purpose": "offline_only_not_owner_integrated",
                "output": report["output"],
            },
            checkpoint,
        )
        loaded = SweepGRU(128, 2).eval()
        loaded.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"])
        again, _ = cpu_prediction(loaded, test, norm)
        assert np.array_equal(pred, again)
        lead = np.concatenate([e["lead"] for e in testing])
        new = details(pred + lead, testing)
        np.savez_compressed(output / (name + "_predictions.npz"), **new)
        with np.load(baseline / (name + "_predictions.npz"), allow_pickle=False) as archive:
            old = dict(archive)
        for k in ("label", "lead_deg", "episode_uid", "row_index", "groups", "alignment"):
            assert np.array_equal(old[k], new[k]), k
        old_model = SweepGRU(128, 2).eval()
        old_model.load_state_dict(
            torch.load(baseline / (name + ".pt"), map_location="cpu", weights_only=True)["state_dict"]
        )
        old_pred, _ = cpu_prediction(old_model, shorten(testing, 5), norm_old)
        assert np.array_equal(old_pred, old["prediction"])
        all_parts[seed]["baseline"].append(old)
        all_parts[seed]["delta"].append(new)
        report["results"].append(
            {
                "name": name,
                "curve": curve,
                "normalization": norm,
                "checkpoint_sha256": sha(checkpoint),
                "sample_order_sha256": sampler.digest.hexdigest(),
                "baseline_reproduced_exact": True,
                "reload_exact": True,
            }
        )
        write_json(output / "report.json", report)
        print(f"{len(report['results'])}/9 {name}", flush=True)
    summary = {}
    for seed, arms in all_parts.items():
        summary[seed] = {
            arm: stats({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
            for arm, parts in arms.items()
        }
    for p, identity in evidence.items():
        assert sha(Path(p)) == identity["sha256"] and Path(p).stat().st_mtime_ns == identity["mtime_ns"], p
    write_json(output / "summary.json", summary)
    report.update(complete=True, source_and_baseline_integrity=True)
    write_json(output / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.prepared, args.baseline, args.output)
