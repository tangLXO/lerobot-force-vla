"""Frozen 2x2 contact-input and exact-contact sampling experiment, offline only."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .sweep_teleop import SweepGRU, cpu_prediction, rebuild, shorten
from .teleop_contract import TeleopContract, TeleopHistory, encode_rows
from .train_teleop import fit, metrics, normalization, sha, split_plan, write_json

EVENT_UID = "a54c6473-5daa-4b27-a599-1dc488ff9954"
EVENT_INDEX = 196
ARMS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}


class ImmediateForceHistory(TeleopHistory):
    """Replace only force trend; use the existing causal/reset/duplicate rules."""

    def _slope(self, samples, timestamp, value):
        result = super()._slope(samples, timestamp, value)
        if samples is self.force and len(samples) >= 2:
            before, after = samples[-2], samples[-1]
            return (after[1] - before[1]) / ((after[0] - before[0]) / 1e9)
        return result


class ContactSampler:
    """Replace only the 32 contact slots, retaining all other sampled indices."""

    def __init__(self, episodes, seed):
        """Use a separate random stream so baseline sampling remains identical."""
        self.groups = np.concatenate([e["groups"] for e in episodes])
        alignment = np.concatenate([e["alignment"] for e in episodes])
        self.exact = np.flatnonzero((self.groups == 1) & alignment)
        self.other = np.flatnonzero((self.groups == 1) & ~alignment)
        if not len(self.exact) or not len(self.other):
            raise ValueError("contact subgroups missing")
        self.rng = np.random.default_rng(seed + 9000)

    def __call__(self, indices):
        """Keep batch128 with exactly eight exact-contact labels and 24 neighbors."""
        slots = np.flatnonzero(self.groups[indices] == 1)
        if len(slots) != 32:
            raise ValueError("expected 32 contact slots")
        replacement = np.r_[self.rng.choice(self.exact, 8), self.rng.choice(self.other, 24)]
        self.rng.shuffle(replacement)
        result = indices.copy()
        result[slots] = replacement
        return result


def datasets(prepared):
    """Keep exact sample/label identity while constructing both causal representations."""
    old, evidence = rebuild(prepared)
    baseline = old["measured_offset"]
    manifest = json.loads((prepared / "manifest.json").read_text())
    immediate = []
    for ep in baseline:
        info = next(e for e in manifest["episodes"] if e["episode_uid"] == ep["uid"])
        rows = [json.loads(s) for s in Path(info["source"]).read_text().splitlines()]
        encoded = encode_rows(
            rows,
            TeleopContract("trend7", "measured_offset", history=40),
            history_factory=ImmediateForceHistory,
        )
        mask = encoded["supervised"]
        windows = encoded["windows"][mask]
        if not np.array_equal(np.flatnonzero(mask), ep["indices"]) or not np.array_equal(
            encoded["labels"][mask], ep["y"]
        ):
            raise ValueError("changed labels or supervised indices")
        if not np.array_equal(windows[:, :, [0, 1, 2, 3, 4, 6, 7]], ep["x"][:, :, [0, 1, 2, 3, 4, 6, 7]]):
            raise ValueError("changed a feature other than force trend")
        used = set()
        for i in ep["indices"]:
            used.update(i - 39 + j for j in np.flatnonzero(encoded["windows"][i, :, -1]))
        times = np.array([r["decision_anchor_ns"] for r in rows])
        precontact = np.zeros(len(rows), bool)
        for i, r in enumerate(rows):
            if r.get("delta_contact_deg", 0) != 0:
                precontact |= (times < times[i]) & (times >= times[i] - 200_000_000)
        ep["precontact"] = precontact[mask]
        immediate.append({**ep, "x": windows, "unique": encoded["windows"][sorted(used), -1, :-1]})
    return {False: baseline, True: immediate}, evidence


def details(pred, episodes):
    """Retain per-frame errors/directions, including the prespecified failure event."""
    y = np.concatenate([e["y"] for e in episodes])
    lead = np.concatenate([e["lead"] for e in episodes])
    uid = np.concatenate([np.repeat(e["uid"], len(e["y"])) for e in episodes])
    index = np.concatenate([e["indices"] for e in episodes])
    return {
        "prediction": pred,
        "label": y,
        "error_deg": np.abs(pred - y),
        "delta_deg": pred - lead,
        "label_delta_deg": y - lead,
        "lead_deg": lead,
        "episode_uid": uid,
        "row_index": index,
        "groups": np.concatenate([e["groups"] for e in episodes]),
        "alignment": np.concatenate([e["alignment"] for e in episodes]),
        "precontact": np.concatenate([e["precontact"] for e in episodes]),
    }


def run(prepared, root):
    """Run all 36 fits, never tune after looking at the target event."""
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise ValueError("existing CUDA environment required")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    data, evidence = datasets(prepared)
    jobs = [
        {"arm": arm, "seed": seed, "split": name, "held": held}
        for name, held in split_plan(data[False])[:3]
        for arm in ARMS
        for seed in (42, 43, 44)
    ]
    np.random.default_rng(20261117).shuffle(jobs)
    root.mkdir(parents=True, exist_ok=False)
    report = {
        "complete": False,
        "protocol": {
            "jobs": jobs,
            "arms": ARMS,
            "epochs": 60,
            "architecture": "GRU128x2 head64",
            "history": 5,
            "normalization": "train-only unique40 population; separate input stats for new slope",
            "sampling": "stage32 each; C/D exact8 and other24 within contact; noncontact draws identical to A/B",
            "target_event": [EVENT_UID, EVENT_INDEX],
            "thresholds": {"event_error_reduction": 0.5, "noncontact_max_regression": 0.05},
            "precision": "FP32 TF32 off; CPU evaluation",
            "source_code": {
                str(p): sha(p)
                for p in [
                    Path(__file__),
                    Path(__file__).with_name("teleop_contract.py"),
                    Path(__file__).with_name("train_teleop.py"),
                ]
            },
        },
        "torch": str(torch.__version__),
        "evidence": evidence,
        "results": [],
    }
    write_json(root / "report.json", report)
    for job in jobs:
        start = time.perf_counter()
        immediate, weighted = ARMS[job["arm"]]
        training = [e for e in data[immediate] if e["uid"] not in job["held"]]
        testing = [e for e in data[immediate] if e["uid"] in job["held"]]
        norm = normalization(training)
        train, test = shorten(training, 5), shorten(testing, 5)
        sampler = ContactSampler(train, job["seed"]) if weighted else None
        contract = TeleopContract("trend7", "measured_offset", history=5)
        model, norm, curve, gpu = fit(
            contract,
            train,
            test,
            job["seed"],
            60,
            "cuda",
            model_factory=lambda: SweepGRU(128, 2),
            fixed_normalization=norm,
            batch_sampler=sampler,
        )
        pred, _ = cpu_prediction(model, test, norm)
        if not np.isfinite(pred).all():
            raise ValueError("nonfinite prediction")
        name = f"{job['arm']}_{job['split']}_seed{job['seed']}"
        path = root / (name + ".pt")
        torch.save(
            {
                **contract.identity,
                "contract": "teleop_contact_ablation_v3",
                "force_trend": "two_unique_points" if immediate else "five_point_fit",
                "architecture": {"hidden": 128, "layers": 2, "head": 64},
                "state_dict": model.state_dict(),
                "normalization": norm,
                "job": job,
                "training_episodes": [e["uid"] for e in train],
                "purpose": "offline_only_not_owner_integrated",
            },
            path,
        )
        loaded = SweepGRU(128, 2).eval()
        loaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
        again, _ = cpu_prediction(loaded, test, norm)
        if not np.array_equal(pred, again):
            raise ValueError("reload mismatch")
        predictions = root / (name + "_predictions.npz")
        np.savez_compressed(predictions, **details(pred, test))
        record = {
            **job,
            "checkpoint": path.name,
            "sha256": sha(path),
            "prediction_sha256": sha(predictions),
            "metrics": metrics(pred, test, "measured_offset"),
            "normalization": norm,
            "curve": curve,
            "cpu_reload_exact": True,
            "cpu_gpu_max_target_diff_deg": float(abs(pred - gpu).max()),
            "seconds": time.perf_counter() - start,
            "training_episodes": [e["uid"] for e in train],
        }
        report["results"].append(record)
        write_json(root / "report.json", report)
        print(
            f"{len(report['results'])}/36 {name} align={record['metrics']['alignment_exact']['mae_deg']:.3f}",
            flush=True,
        )
    for p, identity in evidence.items():
        if sha(Path(p)) != identity["sha256"] or Path(p).stat().st_mtime_ns != identity["mtime_ns"]:
            raise ValueError("source changed")
    report.update(complete=True, source_integrity_verified=True)
    write_json(root / "report.json", report)
    summarize(root)


def summarize(root):
    """Apply prespecified event, regression and no-new-wrong-close checks per seed."""
    report = json.loads((root / "report.json").read_text())
    if not report["complete"] or len(report["results"]) != 36:
        raise ValueError("incomplete experiment")
    summaries = {}
    for arm in ARMS:
        summaries[arm] = []
        for seed in (42, 43, 44):
            files = [
                root / (Path(r["checkpoint"]).stem + "_predictions.npz")
                for r in report["results"]
                if r["arm"] == arm and r["seed"] == seed
            ]
            parts = []
            for p in files:
                with np.load(p, allow_pickle=False) as z:
                    parts.append(dict(z))
            data = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
            order = np.lexsort((data["row_index"], data["episode_uid"]))
            data = {k: v[order] for k, v in data.items()}
            stats = {}
            for name, mask in {
                "approach": data["groups"] == 0,
                "contact": data["groups"] == 1,
                "hold": data["groups"] == 2,
                "opening": data["groups"] == 3,
                "alignment": data["alignment"],
                "precontact": data["precontact"],
            }.items():
                err = data["error_deg"][mask]
                wrong = mask & (data["delta_deg"] > 0) & (data["label_delta_deg"] < 0)
                stats[name] = {
                    "n": int(mask.sum()),
                    "mae_deg": float(err.mean()),
                    "p95_deg": float(np.percentile(err, 95)),
                    "wrong_close": int(wrong.sum()),
                    "wrong_ids": [
                        (str(u), int(i))
                        for u, i in zip(data["episode_uid"][wrong], data["row_index"][wrong], strict=True)
                    ],
                }
            target = (data["episode_uid"] == EVENT_UID) & (data["row_index"] == EVENT_INDEX)
            if target.sum() != 1:
                raise ValueError("target event missing/duplicated")
            event = {
                k: float(data[k][target][0])
                for k in ("prediction", "label", "error_deg", "delta_deg", "lead_deg")
            }
            summaries[arm].append({"seed": seed, "stats": stats, "event": event})
    gates = {}
    for arm in ("B", "C", "D"):
        gate = []
        for a, b in zip(summaries["A"], summaries[arm], strict=True):
            preserved = {
                stage: all(
                    b["stats"][stage][metric] <= a["stats"][stage][metric] * 1.05
                    for metric in ("mae_deg", "p95_deg")
                )
                for stage in ("approach", "precontact", "hold", "opening")
            }
            new = set(map(tuple, b["stats"]["alignment"]["wrong_ids"])) - set(
                map(tuple, a["stats"]["alignment"]["wrong_ids"])
            )
            gate.append(
                {
                    "seed": b["seed"],
                    "event_pass": b["event"]["delta_deg"] <= 0
                    and b["event"]["error_deg"] <= a["event"]["error_deg"] * 0.5,
                    "preserved": preserved,
                    "opening_wrong_not_increased": b["stats"]["opening"]["wrong_close"]
                    <= a["stats"]["opening"]["wrong_close"],
                    "new_alignment_wrong": sorted(new),
                }
            )
        gates[arm] = gate
    write_json(root / "summary.json", {"arms": summaries, "gates": gates})
    lines = [
        "# 首次突变输入与接触权重最小对照",
        "",
        "36次离线训练完成。双层128、5帧、位置偏移输出，3折×3种子，无真机操作。",
        "",
        "|组|事件目标增量：seed42/43/44°|事件目标误差°|保力平均误差°|松开平均误差°|对齐错误闭合/96|",
        "|---|---|---|---:|---:|---:|",
    ]
    for arm, items in summaries.items():
        delta = "/".join(f"{x['event']['delta_deg']:+.3f}" for x in items)
        err = "/".join(f"{x['event']['error_deg']:.3f}" for x in items)
        lines.append(
            f"|{arm}|{delta}|{err}|{np.mean([x['stats']['hold']['mae_deg'] for x in items]):.4f}|{np.mean([x['stats']['opening']['mae_deg'] for x in items]):.4f}|{sum(x['stats']['alignment']['wrong_close'] for x in items)}|"
        )
    lines += [
        "",
        "A=原输入原采样；B=两点力变化；C=接触精确帧8/32；D=两项同时改变。",
        "",
        "逐种子门槛检查见 summary.json：目标事件须不再闭合且误差至少减半；保力、松开、接近与接触前MAE/P95退化不得超过5%，松开错误闭合不得增加，检查是否新增其他对齐事件错误。",
        "",
        "原始记录及标签未改，目标事件在对应折保持留出。所有预测基于Teacher执行后的旧轨迹；修复已知事件属于探索性分析，不是独立泛化或闭环验收。",
        "",
        "完整权重和预测哈希、训练曲线、归一化与划分见 report.json。每模型CPU全部留出预测重载精确一致；输入文件哈希和mtime前后核验。",
    ]
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    """Start only a new, explicitly named offline experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.prepared, args.output)


if __name__ == "__main__":
    main()
