"""Complete offline GRU width/depth/history factorial, with frozen labels and splits."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .teleop_contract import TeleopContract, encode_rows
from .train_teleop import (
    STAGES,
    fit,
    load_episodes,
    metrics,
    normalization,
    sha,
    split_plan,
    tensors,
    write_json,
)

ARCHITECTURES = ((64, 1), (128, 1), (256, 1), (128, 2))
HISTORIES = (5, 20, 40)
OUTPUTS = ("reference_velocity", "measured_offset")


class SweepGRU(nn.Module):
    """Keep the scalar head width fixed while varying recurrent width and depth."""

    def __init__(self, hidden, layers):
        """Consume seven features plus the history validity bit."""
        super().__init__()
        self.gru = nn.GRU(8, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, inputs):
        """Use a fresh recurrent state for each causal window."""
        _, hidden = self.gru(inputs)
        return self.head(hidden[-1]).squeeze(-1)


def rebuild(prepared):
    """Rebuild real forty-frame histories and prove twenty-frame cache equivalence."""
    manifest, datasets, evidence = load_episodes(prepared)
    answer = {}
    for output in OUTPUTS:
        name = f"trend7_{output}"
        answer[output] = []
        for original in datasets[name]:
            item = next(
                e
                for e in manifest["episodes"]
                if e["contract"] == name and e["episode_uid"] == original["uid"]
            )
            rows = [json.loads(line) for line in Path(item["source"]).read_text().splitlines()]
            encoded = encode_rows(rows, TeleopContract("trend7", output, history=40))
            mask = encoded["supervised"]
            x = encoded["windows"][mask]
            if not np.array_equal(np.flatnonzero(mask), original["indices"]):
                raise ValueError("long history changed supervised indices")
            if not np.array_equal(x[:, -20:], original["x"]):
                raise ValueError("rebuilt last twenty frames differ from frozen cache")
            if not np.array_equal(encoded["labels"][mask], original["y"]):
                raise ValueError("long history changed labels")
            used = set()
            for i in original["indices"]:
                used.update(i - 39 + j for j in np.flatnonzero(encoded["windows"][i, :, -1]))
            if min(used) < 0:
                raise ValueError("fabricated past")
            answer[output].append({**original, "x": x, "unique": encoded["windows"][sorted(used), -1, :-1]})
        answer[output].sort(key=lambda e: e["uid"])
    return answer, evidence


def shorten(episodes, history):
    """Select the exact suffix; preserve labels and normalization population."""
    return [{**e, "x": e["x"][:, -history:]} for e in episodes]


@torch.inference_mode()
def cpu_prediction(model, entries, norm):
    """Evaluate all held-out windows on the intended CPU inference backend."""
    x, _ = tensors(entries, norm, "cpu")
    pred = torch.cat([model(b) for b in x.split(512)]).numpy().astype(float)
    return pred * norm["action_scale"] + norm["action_mean"], x


@torch.inference_mode()
def benchmark(model, x):
    """Measure batch-one forward latency only, with one CPU thread and warm-up."""
    sample = x[-1:]
    for _ in range(30):
        model(sample)
    times = []
    for _ in range(200):
        start = time.perf_counter_ns()
        model(sample)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "n": len(times),
        "p50_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "max_ms": max(times),
        "scope": "CPU single-thread batch1 forward only; not owner latency",
    }


def protocol_jobs(episodes):
    """Randomize all 216 fits with a fixed scheduling seed."""
    jobs = [
        {
            "split": split,
            "held": held,
            "hidden": hidden,
            "layers": layers,
            "history": history,
            "output": output,
            "seed": seed,
        }
        for split, held in split_plan(episodes)[:3]
        for hidden, layers in ARCHITECTURES
        for history in HISTORIES
        for output in OUTPUTS
        for seed in (42, 43, 44)
    ]
    np.random.default_rng(20261116).shuffle(jobs)
    return jobs


def key(job):
    """Name each model independently of randomized execution order."""
    return f"{job['split']}_gru{job['hidden']}x{job['layers']}_h{job['history']}_{job['output']}_seed{job['seed']}"


def run(prepared, root, resume=False):
    """Train every approved combination without changing originals or old weights."""
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise ValueError("the complete sweep requires the existing CUDA environment")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    datasets, evidence = rebuild(prepared)
    jobs = protocol_jobs(datasets[OUTPUTS[0]])
    protocol = {
        "jobs": jobs,
        "epochs": 60,
        "features": "trend7",
        "head_width": 64,
        "precision": "float32; cudnn and matmul TF32 disabled; CPU held-out metrics",
        "normalization": "training-only unique observations in maximum40 history, shared across history lengths",
        "sampling": "fixed seed;32 per stage per batch128;ceil(train_n/128) batches;AdamW lr1e-3 wd1e-4;SmoothL1;clip1",
        "comparison": "exploratory model selection on previously inspected episodes; not independent test",
        "source_code": {
            str(p): sha(p)
            for p in [
                Path(__file__),
                Path(__file__).with_name("train_teleop.py"),
                Path(__file__).with_name("teleop_contract.py"),
            ]
        },
        "prepared_manifest_sha256": sha(prepared / "manifest.json"),
        "evidence": evidence,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
    }
    if resume:
        if json.loads((root / "protocol.json").read_text()) != protocol:
            raise ValueError("resume protocol/source mismatch")
    else:
        root.mkdir(parents=True, exist_ok=False)
        write_json(root / "protocol.json", protocol)
    results = []
    for job in jobs:
        prefix = key(job)
        record_path = root / (prefix + ".json")
        if record_path.exists():
            record = json.loads(record_path.read_text())
            if sha(root / record["checkpoint"]) != record["sha256"]:
                raise ValueError("completed checkpoint changed")
            results.append(record)
            continue
        start = time.perf_counter()
        entries = datasets[job["output"]]
        train40 = [e for e in entries if e["uid"] not in job["held"]]
        test40 = [e for e in entries if e["uid"] in job["held"]]
        norm = normalization(train40)
        train, test = shorten(train40, job["history"]), shorten(test40, job["history"])
        contract = TeleopContract("trend7", job["output"], history=job["history"])

        def factory(hidden=job["hidden"], layers=job["layers"]):
            return SweepGRU(hidden, layers)

        model, norm, curve, gpu_pred = fit(
            contract, train, test, job["seed"], 60, "cuda", model_factory=factory, fixed_normalization=norm
        )
        pred, x = cpu_prediction(model, test, norm)
        if not np.isfinite(pred).all():
            raise ValueError("nonfinite CPU prediction")
        path = root / (prefix + ".pt")
        torch.save(
            {
                **contract.identity,
                "architecture": {"hidden": job["hidden"], "layers": job["layers"], "head": 64},
                "model": "sweep_gru",
                "normalization": norm,
                "state_dict": model.state_dict(),
                "training_episodes": [e["uid"] for e in train],
                "job": job,
                "purpose": "offline_model_selection_not_owner_integrated",
            },
            path,
        )
        loaded = factory().eval()
        loaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
        reloaded, _ = cpu_prediction(loaded, test, norm)
        if not np.array_equal(pred, reloaded):
            raise ValueError("full CPU reload mismatch")
        difference = np.abs(pred - gpu_pred)
        if job["output"] == "reference_velocity":
            difference *= np.concatenate([e["dt"] for e in test])
        pred_path = root / (prefix + "_predictions.npz")
        np.savez_compressed(
            pred_path,
            prediction=pred,
            gpu_prediction=gpu_pred,
            row_index=np.concatenate([e["indices"] for e in test]),
            episode_uid=np.concatenate([np.repeat(e["uid"], len(e["y"])) for e in test]),
        )
        record = {
            **job,
            "checkpoint": path.name,
            "sha256": sha(path),
            "prediction_sha256": sha(pred_path),
            "metrics": metrics(pred, test, job["output"]),
            "parameters": sum(p.numel() for p in model.parameters()),
            "cpu_latency": benchmark(model, x),
            "curve": curve,
            "normalization": norm,
            "train_episodes": [e["uid"] for e in train],
            "cpu_reload_exact": True,
            "cpu_gpu_max_target_difference_deg": float(difference.max()),
            "seconds": time.perf_counter() - start,
        }
        write_json(record_path, record)
        results.append(record)
        write_json(
            root / "progress.json",
            {"complete": False, "completed": len(results), "total": len(jobs), "latest": prefix},
        )
        print(
            f"{len(results)}/{len(jobs)} {prefix} contact={record['metrics']['contact']['mae_deg']:.4f} "
            f"alignment={record['metrics']['alignment_exact']['mae_deg']:.4f} seconds={record['seconds']:.1f}",
            flush=True,
        )
    for path, identity in evidence.items():
        if sha(Path(path)) != identity["sha256"] or Path(path).stat().st_mtime_ns != identity["mtime_ns"]:
            raise ValueError("input changed")
    write_json(
        root / "report.json", {"complete": True, "source_integrity_verified": True, "results": results}
    )
    write_json(root / "progress.json", {"complete": True, "completed": len(results), "total": len(jobs)})
    summarize(root)


def summarize(root):
    """Pool disjoint fold predictions per seed and compare to freshly trained baseline."""
    report = json.loads((root / "report.json").read_text())
    if report.get("complete") is not True or len(report["results"]) != 216:
        raise ValueError("incomplete factorial")
    results = report["results"]
    summaries = []
    for hidden, layers in ARCHITECTURES:
        for history in HISTORIES:
            for output in OUTPUTS:
                records = [
                    r
                    for r in results
                    if (r["hidden"], r["layers"], r["history"], r["output"])
                    == (hidden, layers, history, output)
                ]
                seed_metrics = []
                for seed in (42, 43, 44):
                    group = [r for r in records if r["seed"] == seed]
                    values = {}
                    for stage in ("all", *STAGES, "alignment_exact"):
                        n = sum(r["metrics"][stage]["n"] for r in group)
                        values[stage] = (
                            sum(r["metrics"][stage]["mae_deg"] * r["metrics"][stage]["n"] for r in group) / n
                        )
                    values["wrong_close"] = sum(
                        round(
                            r["metrics"]["alignment_exact"]["closing_fraction"]
                            * r["metrics"]["alignment_exact"]["n"]
                        )
                        for r in group
                    )
                    seed_metrics.append({"seed": seed, **values})
                summaries.append(
                    {
                        "hidden": hidden,
                        "layers": layers,
                        "history": history,
                        "output": output,
                        "parameters": records[0]["parameters"],
                        "seeds": seed_metrics,
                        **{
                            stage: float(np.mean([r[stage] for r in seed_metrics]))
                            for stage in ("all", *STAGES, "alignment_exact")
                        },
                        "wrong_close": sum(r["wrong_close"] for r in seed_metrics),
                        "cpu_p95_ms_median": float(np.median([r["cpu_latency"]["p95_ms"] for r in records])),
                    }
                )
    write_json(root / "summary.json", summaries)
    lines = [
        "# 网络复杂度与历史长度完整对照",
        "",
        "216 次拟合完成。7 输入固定，两种输出分别比较；每组 3 折 × 3 种子。所有指标为 CPU 上的留出预测，未上真机。",
        "",
        "|网络|历史帧|输出|参数量|总体误差°|接触邻域°|对齐帧°|错误闭合/96|CPU p95 中位数 ms|",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summaries:
        lines.append(
            f"|GRU{r['hidden']}×{r['layers']}|{r['history']}|{r['output']}|{r['parameters']}|{r['all']:.4f}|{r['contact']:.4f}|{r['alignment_exact']:.4f}|{r['wrong_close']}|{r['cpu_p95_ms_median']:.3f}|"
        )
    lines += [
        "",
        "## 比较边界",
        "",
        "- 基线为本轮重新训练的 GRU128×1、20 帧，同样关闭 TF32；不把上一轮默认 TF32 的结果直接当基线。",
        "- 40 帧从原日志恢复，最后 20 帧与原缓存逐元素一致。5/20 帧使用同一真实历史的后缀；标签、样本索引、训练划分及抽样顺序相同。",
        "- 每折归一化只用训练段的 40 帧窗口覆盖的唯一观察，所有历史长度共享该统计，避免归一化变化混入历史长度效果。",
        "- 每模型 60 轮、相同更新次数；网络大小不同，训练耗时及算力不相同。GRU 头宽度固定为 64。",
        "- CPU 耗时仅为单线程、batch1 模型前向，30 次预热后 200 次计时，不是包含通信、安全检查的整拍实时延迟。",
        "- 96 次为 32 个对齐事件×3 种子，不是独立物理重复。这些 episode 已被反复查看，本轮是探索性模型选择，不是未见测试集的泛化验收。",
        "- 三折验证仍共享两个采集运行，3 N/5 N 与运行混杂；本轮不训练全数据赢家、不替换现有部署权重。",
        "- 每个模型均保存完整 CPU/GPU 预测、权重哈希、学习曲线和归一化；CPU 重载全部留出预测精确一致，原件与缓存前后完整性通过。",
        "",
    ]
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    """Run or resume only the explicitly frozen complete factorial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.prepared, args.output, args.resume)


if __name__ == "__main__":
    main()
