"""Freeze the matched A6 continuation schedules. No training or prediction is performed."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTPUTS = ROOT / "outputs"
PHASES = ("approach", "contact_to_air", "confirmed_air", "air_to_release", "after_release")
SEED = 660501
ARMS = ("uniform", "balanced")


def require(ok, reason):
    """Stop on an invalid training origin or a broken pairing contract."""
    if not ok:
        raise ValueError(reason)


def sha(path):
    """Digest the full file without changing its line endings."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(path, payload):
    """Write a new artifact or verify an already frozen copy byte for byte."""
    if path.exists():
        require(path.read_bytes() == payload, f"Frozen artifact changed: {path}")
    else:
        path.write_bytes(payload)


def csv_bytes(rows):
    """Serialize one schedule with a stable layout across operating systems."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def csv_read(path):
    """Read historical Windows CSVs and the portable new schedules."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def shuffled(values, *namespace):
    """Order a cycle by independent keyed digests without touching the trainer RNG."""

    def key(value):
        data = json.dumps([SEED, *namespace, value], ensure_ascii=True, separators=(",", ":")).encode("ascii")
        return hashlib.sha256(data).digest(), value

    return sorted(values, key=key)


def trace(paths, expected):
    """Recover each batch from its actual update and verify cumulative step coverage."""
    steps = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            row = json.loads(line)
            n = row["step"]
            require(n not in steps and len(row["windows"]) == 2, f"duplicate or malformed update {n}")
            steps[n] = [(uid, int(f)) for uid, f in row["windows"]]
            if n > 500:
                require(row["lr"] == 2.5e-6, f"control learning rate {n}")
    require(sorted(steps) == list(expected), "missing source update")
    return [w for n in sorted(steps) for w in steps[n]]


def balanced_sequence(pool, prior, control):
    """Keep every recording position and balance source phases within each recording."""
    strata = defaultdict(list)
    for (uid, f), (phase, _) in pool.items():
        strata[uid, phase].append(f)
    first_pass = {k: [f for f in frames if (k[0], f) not in prior] for k, frames in strata.items()}
    stage_queue, frame_queue = defaultdict(list), defaultdict(list)
    stage_round, frame_round = Counter(), Counter()
    selected = []
    for uid, _ in control:
        if not stage_queue[uid]:
            phases = [p for p in PHASES if (uid, p) in strata]
            stage_queue[uid] = shuffled(phases, "phase", uid, stage_round[uid])[::-1]
            stage_round[uid] += 1
        p = stage_queue[uid].pop()
        k = uid, p
        if not frame_queue[k]:
            first = frame_round[k] == 0 and first_pass[k]
            frame_queue[k] = shuffled(
                first_pass[k] if first else strata[k], "origin", uid, p, frame_round[k]
            )[::-1]
            frame_round[k] += 1
        selected.append((uid, frame_queue[k].pop()))
    return selected


def batches_for_view(view, csv_file, expected_sha256, first_update=501):
    """Return the native dataset indices to pass as DataLoader(batch_sampler=...)."""
    require(
        501 <= first_update <= 1001 and sha(csv_file) == expected_sha256, "schedule hash or resume update"
    )
    indices = {}
    for index in range(len(view)):
        uid, frame = view.window_id(index)
        require((uid, frame) not in indices, "duplicate runtime dataset origin")
        indices[uid, frame] = index
    rows = csv_read(csv_file)
    require(len(rows) == 1000, "plan length")
    batches = []
    for i, row in enumerate(rows):
        update, pos = i // 2 + 501, i % 2
        require((int(row["optimizer_update"]), int(row["batch_index"])) == (update, pos), "batch order")
        index = indices[row["run_uid"], int(row["frame"])]
        if update >= first_update:
            if pos == 0:
                batches.append([])
            batches[-1].append(index)
    return batches


def main():
    """Freeze plans, composition and decision rules, then optionally test the native view."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native-cpu-check",
        action="store_true",
        help="Open the real read-only native train view, round-trip every window ID and decode the first batch per schedule.",
    )
    args = parser.parse_args()
    paired = OUTPUTS / "b601_stage5_paired500"
    stage6 = OUTPUTS / "b601_stage6"
    manifest = OUTPUTS / "b601_stage5_native/data/windows.csv"
    base_dir = paired / "training/A6/paired_receipts"
    parent_path, previous = base_dir / "saved_500.json", sorted(base_dir.glob("steps_*.jsonl"))
    old = json.loads(parent_path.read_text(encoding="utf-8-sig"))
    control_log = stage6 / "training/extend/diagnostics/training_from_500.jsonl"
    evaluation = paired / "protocol.json"
    scorer = stage6 / "motion/analyze_motion.py"
    pool = {}
    for row in csv_read(manifest):
        if row["split"] != "train":
            continue
        uid, f = row["run_uid"], int(row["frame_index"])
        require(
            (uid, f) not in pool
            and int(row["frame_stop_exclusive"]) == f + 50
            and row["phase"] in PHASES
            and row["high_motion"] in ("0", "1"),
            "invalid train manifest",
        )
        pool[uid, f] = row["phase"], int(row["high_motion"])
    parent_draws = trace(previous, range(1, 501))
    prior = set(parent_draws)
    uniform = trace([control_log], range(501, 1001))
    require(
        len(uniform) == len(prior) == len(parent_draws) == len(set(uniform)) == 1000
        and prior.isdisjoint(uniform),
        "historical sampler uniqueness",
    )
    require(prior | set(uniform) <= pool.keys(), "unexpected train origin")
    require(
        old["step"] == old["budget"]["optimizer_updates"] == 500
        and old["lr"] == [2.5e-6]
        and [list(w) for w in uniform[:2]] == old["next_windows"],
        "mismatched parent artifact",
    )
    balanced = balanced_sequence(pool, prior, uniform)
    require(
        [u for u, _ in uniform] == [u for u, _ in balanced] and set(balanced) <= pool.keys(),
        "unmatched recording order or illegal origin",
    )
    require(len(pool) == 11058 and len({uid for uid, _ in pool}) == 8, "wrong frozen training corpus")
    phase_counts = Counter((u, pool[u, f][0]) for u, f in balanced)
    for uid in {u for u, _ in pool}:
        actual = [phase_counts[uid, p] for p in {p for (u, _), (p, _) in pool.items() if u == uid}]
        require(max(actual) - min(actual) <= 1, "per-recording phase quota")

    measures = []
    overall = {}
    schedule_hashes = {}
    for arm, sequence in zip(ARMS, (uniform, balanced), strict=True):
        rows = []
        freq = Counter()
        for i, key in enumerate(sequence):
            u, f = key
            p, h = pool[key]
            rows.append(
                {
                    "optimizer_update": 501 + i // 2,
                    "batch_index": i % 2,
                    "run_uid": u,
                    "frame": f,
                    "stop_exclusive": f + 50,
                    "source_phase": p,
                    "high_motion": h,
                    "seen_in_parent_1_500": int(key in prior),
                    "earlier_draws_this_arm": freq[key],
                }
            )
            freq[key] += 1
        path = HERE / f"{arm}.csv"
        publish(path, csv_bytes(rows))
        schedule_hashes[arm] = sha(path)
        for uid in ["*", *sorted({u for u, _ in pool})]:
            for phase in ["*", *PHASES]:
                keys = [k for k, (p, _) in pool.items() if uid in ("*", k[0]) and phase in ("*", p)]
                exposures = sum(freq[k] for k in keys)
                distinct = sum(freq[k] > 0 for k in keys)
                measures.append(
                    {
                        "arm": arm,
                        "run_uid": uid,
                        "source_phase": phase,
                        "legal_origins": len(keys),
                        "eligible_unseen_at_500": sum(k not in prior for k in keys),
                        "exposures": exposures,
                        "unique_origins": distinct,
                        "repeat_exposures": exposures - distinct,
                        "high_motion_exposures": sum(freq[k] * pool[k][1] for k in keys),
                        "parent_seen_exposures": sum(freq[k] for k in keys if k in prior),
                    }
                )
        overall[arm] = next(
            r for r in measures if r["arm"] == arm and r["run_uid"] == r["source_phase"] == "*"
        )
    publish(HERE / "composition.csv", csv_bytes(measures))

    input_files = [manifest, control_log, parent_path, *previous]
    side_files = [
        evaluation,
        scorer,
        stage6 / "train/paired_noise.npy",
        stage6 / "train/B601-DM.urdf",
        paired / "A6_TRAIN_CONFIG.json",
    ]
    for path in side_files:
        require(path.is_file(), "missing evaluation/config reference")
    spec = json.loads(evaluation.read_text(encoding="utf-8-sig"))
    protocol = {
        "version": 1,
        "status": "design_only_no_training",
        "hypothesis": "At equal update budget and matched within-batch recording identity, balancing source phases improves within-chunk six-joint dynamics on both existing development recordings.",
        "population": {
            "source_split": "eight training recordings only",
            "legal": len(pool),
            "source_window_length": 50,
            "stage_labels": PHASES,
            "note": "Phase labels describe the source observation. Several 50-slot plans cross phase boundaries.",
        },
        "parent": {
            "condition": "A6",
            "step": 500,
            "checkpoint_cluster": "~/work/force-vla/runs/b601-stage5-paired500-20261202/training/A6/checkpoints/000500",
            "parameter_sha256": old["parameter_sha"],
            "adam_sha256": old["adam_sha"],
            "rng_per_field_sha256": old["rng"],
            "scheduler_start_position": 500,
        },
        "common_training": {
            "updates": [501, 1000],
            "additional_optimizer_updates": 500,
            "additional_micro_batch_steps": 500,
            "gradient_accumulation": 1,
            "micro_batch": 2,
            "window_exposures_per_arm": 1000,
            "lr_constant": 2.5e-6,
            "inherited_train_seed": 417,
            "amp_dtype_and_architecture": "inherit A6 native config",
            "same_components": [
                "full A6 parent including model, AdamW moments, scheduler and all training RNG states",
                "train-only normalization statistics",
                "50 slots, same masks and Flow Matching reduction",
                "Teacher dataset and two images/state/verbatim task",
                "lr floor every update, scheduler position 501..1000",
                "training time/noise RNG stream for matching steps",
                "no shuffle/drop-last/resampling after schedule restoration",
            ],
            "control": "Use actual uniform 501..1000 control receipts. Replay only if matching full train state/precision/augmentation/noise pipeline fails; a replacement run requires authorization.",
            "after_read": "Compare every actual batch (UID,frame) to the schedule before processing its update. Abort and retain trace on discrepancy.",
            "resume": "Resume at next real optimizer update and use the corresponding CSV rows, with full optimizer, scheduler, RNG and counter restoration.",
        },
        "only_planned_change": "Within the original recording at each batch position, reallocate source windows across available phases.",
        "selection": {
            "master_seed": SEED,
            "generator": "Sort SHA256(ASCII compact JSON [seed,namespace,run_uid,(phase if origin),zero_based_cycle,value]); value breaks ties. No model RNG consumption.",
            "phase_cycle": "Per recording, each block visits every available phase once in a freshly seeded order. Final partial block allowed.",
            "origin_cycle": "Per recording and phase, the common first 500 updates count toward the first pass. Shuffle remaining legal starts without replacement. After exhaustion restore the entire stratum and start a fresh without-replacement pass.",
            "parent_seen_and_repeat_accounting": "Exposure counters are in composition.csv. Eligible pool is identical for the two arms at the start of update 501.",
            "selection_inputs_sha256": {str(f.relative_to(ROOT).as_posix()): sha(f) for f in input_files},
            "dev_prediction_files_read_for_selection": 0,
            "selection_on_high_motion": False,
        },
        "frozen_schedules_sha256": schedule_hashes,
        "composition_sha256": sha(HERE / "composition.csv"),
        "pairwise_same_run_positions": 1000,
        "same_as_control_uid_frame_same_position": sum(
            a == b for a, b in zip(uniform, balanced, strict=True)
        ),
        "shared_distinct_origins_across_arms": len(set(uniform) & set(balanced)),
        "summary": overall,
        "evaluation": {
            "when": "One prespecified assessment at 1000 cumulative updates, no tuning on dev.",
            "grid": "Use unchanged V2 starts_by_run and held_out_run_uids. Fixed Linux seed417 artifact and shared ten-step predictions give primary results. Two-step and additional seeds are secondary.",
            "development_runs": spec["held_out_run_uids"],
            "primary_horizon": 50,
            "metric_source": "analyze_motion.measure, proximal axes normalized by pre-existing fixed_axis_scales_deg; nominal FK from B601-DM.urdf",
            "decision": "Both development recordings must meet all four inequalities individually. Equal weighting across recordings is descriptive only. Missing/invalid endpoints leave assessment pending.",
            "primary_shape": "On all grid origins, R=proximal_shape_relative_to_static must be <1 and lower than paired uniform U1000.",
            "primary_amplitude": "On prespecified high_motion_origins, absolute distance |proximal_amplitude-1| must be smaller than paired uniform U1000.",
            "guards": [
                "On all grid slots, six-joint mae_deg must be <= paired uniform U1000 and below source-hold baseline.",
                "On all grid slots, nominal endpoint fk_mm must be <= paired uniform U1000.",
            ],
            "guard_noninferiority_margin": 0,
            "parent_diagnostics": "Also report R, amplitude, MAE and FK against A6-500. If relative-to-control gains are smaller than parent values permit, explicitly report absolute progress relative to parent.",
            "secondary": [
                "phase-level diagnostics and supports",
                "signed direction, amplitude/shape at short horizons",
                "per-axis and paired seed sensitivity",
            ],
            "reference_file_sha256": {str(f.relative_to(ROOT).as_posix()): sha(f) for f in side_files},
        },
        "limits": [
            "One window sequence/seed and two development recordings cannot establish independent task generalization or physical success.",
            "Balancing source phases also changes the distribution of velocities, directions and overlapping targets. A net sampling effect does not identify a unique mechanism.",
            "The existing uniform endpoint was known when this follow-up was designed. The candidate selection reads zero development predictions and a future result is developmental.",
        ],
    }
    publish(
        HERE / "protocol.json",
        (json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(),
    )
    lines = [
        "# A6 下一轮阶段均衡采样协议",
        "",
        "候选和对照均从 A6-500 的同一模型、AdamW 状态及训练随机状态续接。各组固定学习率 2.5×10⁻⁶，计划再做 500 次真实更新，每次 2 窗。对照采用已有 501–1000 步的实际清单。候选与对照的 1,000 个批内位置逐一使用同一录像。设计生成阶段实际训练更新为 0。",
        "",
        "| 源阶段 | 对照曝光 | 候选曝光 | 对照高运动 | 候选高运动 |",
        "|---|---:|---:|---:|---:|",
    ]
    for p in (*PHASES, "*"):
        a, b = [
            next(r for r in measures if r["run_uid"] == "*" and r["source_phase"] == p and r["arm"] == arm)
            for arm in ARMS
        ]
        lines.append(
            f"| {p} | {a['exposures']} | {b['exposures']} | {a['high_motion_exposures']} | {b['high_motion_exposures']} |"
        )
    a, b = [overall[k] for k in ARMS]
    lines += [
        "",
        f"两组各有 {a['unique_origins']}、{b['unique_origins']} 个不同起点，各自重复 {a['repeat_exposures']}、{b['repeat_exposures']} 次，抽到共同父训练已见起点 {a['parent_seen_exposures']}、{b['parent_seen_exposures']} 次。两组有 {len(set(uniform) & set(balanced))} 个相同起点。选窗只读训练清单、父权重回执与历史更新序列。分层使用源阶段，不使用高运动标签挑窗。",
        "",
        f"种子 {SEED}。每条录像将可用阶段逐轮打乱。某阶段内先抽完父训练尚未见过的所有合法起点，再全量洗牌重开一轮。protocol.json 冻结每个输入、两份清单及评测文件的 SHA256。composition.csv 提供逐录像×阶段的合法窗、曝光、不同起点、重复、与父训练交集及高运动计数。",
        "",
        "主比较使用同一噪声、10 步推理、每个动作块完整 50 拍。两条开发录像各自都需满足全网格形状误差比小于 1 且低于均匀对照，高运动幅度比更接近 1。同时，六轴 MAE 须不超过均匀对照并优于保持源角，名义 FK 位置误差也须不超过均匀对照。保护指标采用零退化容限。另列共同父 A6-500，以交代改善是否超过出发点。",
        "",
        "已知对照终点，候选尚待批准后训练。此试验估计八条示范及这一次固定顺序上，重分配源阶段的净效果。阶段同时关联速度、方向和重叠标签。两条开发录像仍只支持开发判断。",
        "",
        "运行 `uv run --no-sync python outputs/b601_stage6/sampling/freeze.py` 可逐字节复算。训练入口可导入 `batches_for_view(train_view, schedule_path, expected_sha256, first_update=501)` 作为 DataLoader 的 batch_sampler，并保留独立 loader generator。每次更新前核对实际两窗 ID 及固定学习率。续跑使用下一次真实更新号。",
        "",
    ]
    publish(HERE / "REPORT.md", "\n".join(lines).encode())
    if args.native_cpu_check:
        verify_native(paired, manifest, schedule_hashes)
    print(
        json.dumps(
            {
                "schedule_sha256": schedule_hashes,
                "protocol_sha256": sha(HERE / "protocol.json"),
                "summary": overall,
            }
        )
    )


def verify_native(paired, manifest, hashes):
    """Round-trip both schedules through the real read-only training dataset on CPU."""
    import torch

    import lerobot
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_train_eval_datasets
    from lerobot.policies.pi0.configuration_pi0 import PI0Config  # noqa: F401 -- draccus registration

    cfg = TrainPipelineConfig.from_pretrained(paired / "A6_TRAIN_CONFIG.json", cli_args=[])
    cfg.dataset.root = str(Path.home() / "work/force-vla/data/b601_demos")
    cfg.dataset.teacher_pilot_index = str(
        Path(lerobot.__file__).resolve().parents[2] / "examples/force_teacher/teacher_pilot_index.json"
    )
    cfg.dataset.teacher_window_manifest = str(manifest)
    train, _ = make_train_eval_datasets(cfg)
    checks = {}
    for arm in ARMS:
        plan = HERE / f"{arm}.csv"
        batches = batches_for_view(train, plan, hashes[arm])
        rows = csv_read(plan)
        ids = [train.window_id(i) for batch in batches for i in batch]
        require(ids == [(r["run_uid"], int(r["frame"])) for r in rows], "native window round-trip")
        require(batches_for_view(train, plan, hashes[arm], 1000) == batches[-1:], "resume contract")
        for i in batches[0]:
            sample = train[i]
            require(
                set(sample)
                == {
                    "observation.images.front",
                    "observation.images.wrist",
                    "observation.state",
                    "task",
                    "action",
                }
                and tuple(sample["action"].shape) == (50, 6)
                and bool(torch.isfinite(sample["action"]).all()),
                "native data read",
            )
        checks[arm] = {
            "mapped_real_origins": len(ids),
            "mapped_real_batches": len(batches),
            "first_batch_samples_decoded": len(batches[0]),
            "final_batch_resume_match": True,
        }
    audit = {
        "native_dataset_length": len(train),
        "schedule_checks": checks,
        "training_updates_executed": 0,
        "schedule_sha256": hashes,
    }
    publish(HERE / "native_cpu_check.json", (json.dumps(audit, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
