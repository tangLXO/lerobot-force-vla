"""Audit force targets inside the actual historical input-window builders on CPU.

Run from the lerobot-force-vla checkout with uv run --no-sync python -B <this file>.
"""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
RUNS = OUT.parents[1]
REPO = Path("C:/Users/BEAR/Desktop/lerobot-force-vla")
HIST = REPO.parent / "force-vla-cerebellum-offline-20261111"
ADAPT = REPO / "outputs/student_closed_loop_20261117"
sys.path[:0] = [str(HIST), str(ADAPT)]
import audit_next
import finetune_pair
import run_causal_history
import run_offline


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def exposure(windows, norm, raw_rows):
    column = run_offline.FEATURES.index("force_target_N")
    x = np.asarray(windows)
    valid = x[..., -1]
    assert np.isin(valid, (0, 1)).all() and valid[:, -1].all()
    # Map each actually observed normalized value to the corresponding raw setpoint.
    # Require a unique exact float32 encoding, including any intermediate ramps.
    targets = sorted({float(r["force_target_effective_N"]) for r in raw_rows
                      if r.get("force_target_effective_N") is not None})
    encoded = np.asarray((np.asarray(targets) - norm["feature_mean"][column]) /
                         norm["feature_scale"][column], dtype=np.float32)
    vals, counts = np.unique(x[..., column][valid.astype(bool)], return_counts=True)
    inputs = {}
    for value, count in zip(vals, counts, strict=True):
        matches = np.flatnonzero(encoded == value)
        assert len(matches) == 1, (value, targets, encoded)
        inputs[targets[matches[0]]] = int(count)
    return inputs, targets


def gains(config):
    return config["kp_deg_per_N"], config["ki_deg_per_N_s"]


def source_line(stage, split, cfg, object_id, run, uid, windows, norm, rows, path):
    inputs, full_trace_targets = exposure(windows, norm, rows)
    assert not any(r.get("parameter_update") for r in rows), "Inspect parameter update before assigning gains"
    p, i = gains(cfg)
    return dict(stage=stage, split=split, object_id=object_id, run_uid=run, episode_or_run_uid=uid,
                target_N=cfg["force_target_N"], Kp=p, Ki=i, windows=len(windows),
                valid_history_slots=sum(inputs.values()), targets_and_slot_counts=json.dumps(inputs),
                all_trace_effective_targets=json.dumps(full_trace_targets), control_file=str(path),
                control_sha256=sha(path))


def main():
    torch.set_num_threads(1)
    manifest, episodes = run_offline.load_data()
    init_path = HIST / "run_006_causal_history/regression_causal_seed42.pt"
    deployed_path = REPO / "models/force_student/force_feedback_20261117/force.pt"
    legacy = REPO / "outputs/force_student/position_feedback_age_ablation_20261104/gru_relative_no_age"
    adapt_protocol = read(ADAPT / "paired_finetune/protocol.json")
    fine_summary = read(ADAPT / "paired_finetune/summary.json")
    norm = torch.load(init_path, map_location="cpu", weights_only=True)["normalization"]
    early_norm = read(legacy / "normalization.json")
    weights = {
        "nov04_gru": sha(legacy / "last.pt"),
        "run006_initial": sha(init_path),
        "nov17_force": sha(deployed_path),
        "nov17_no_force": sha(ADAPT / "paired_finetune/no_force.pt"),
    }
    assert weights["nov04_gru"] == read(legacy.parent / "live_analysis.json")["checkpoint_sha256"]
    assert weights["run006_initial"] == adapt_protocol["initial_sha256"]
    assert weights["nov17_force"] == sha(ADAPT / "paired_finetune/force.pt") == fine_summary["force"]["sha256"]
    assert weights["nov17_no_force"] == fine_summary["no_force"]["sha256"]
    for fname in ("force", "no_force"):
        cp = torch.load(ADAPT / f"paired_finetune/{fname}.pt", map_location="cpu", weights_only=True)
        assert cp["normalization"] == norm and cp["pilot_adaptation"]["initial_sha256"] == weights["run006_initial"]
        assert "force_target_N" not in cp["pilot_adaptation"]["removed_input_features"]
    assert sha(run_offline.PREPARED / "manifest.json") == read(legacy / "train_config.json")["prepared_manifest_sha256"]
    sources = []
    for entry, ep in episodes:
        root, rows, _ = audit_next.raw_rows(entry)
        path = root / "control.jsonl"
        assert sha(path) == entry["input_evidence"]["control"]["sha256"]
        assert sha(root / "frames.jsonl") == entry["input_evidence"]["frames"]["sha256"]
        cfg = read(Path(entry["root"]) / "meta/teacher_episodes" / (entry["episode_uid"] + ".json"))
        args = (entry["split"], cfg["provenance"]["run_config"]["teacher"], entry["object_id"],
                entry["run_uids"][0], entry["episode_uid"])
        indices = np.flatnonzero(ep["supervised"])
        old_x = run_offline.data.windows(ep, indices, 20, early_norm, run_offline.FEATURES)
        sources.append(source_line("nov04_gru", *args, old_x, early_norm, rows, path))
        init_x, _, _ = run_causal_history.build([(entry, ep)], {entry["episode_uid"]: rows}, norm)
        sources.append(source_line("run006_initial", *args, init_x.numpy(), norm, rows, path))

    for stream in [*adapt_protocol["training_runs"], adapt_protocol["validation_run"]]:
        path = Path(stream) / "control.jsonl"
        assert sha(path) == adapt_protocol["input_hashes"][str(path)]
        cfg = read(path.parents[1] / "result.json")["config"]["teacher"]
        rows = [json.loads(s) for s in path.open(encoding="utf8")]
        x, _, _, _ = finetune_pair.load_windows(path.parent, norm)
        uid = rows[0]["run_uid"]
        split = "validation" if stream == adapt_protocol["validation_run"] else "train"
        sources.append(source_line("nov17_paired_adaptation", split, cfg, "supported_bottle",
                                   uid, uid, x.numpy(), norm, rows, path))

    index = read(REPO / "outputs/model_development_20261126/teacher_pilot_index.json")
    brain_dir = RUNS / "pi0-b601-release-sampling-20261201"
    with (brain_dir / "new_training.csv").open(encoding="utf-8-sig", newline="") as f:
        steps = list(csv.DictReader(f))
    counts = Counter(r["run_uid"] for r in steps)
    assert len(steps) == read(brain_dir / "new_train.json")["updates"] == 512
    dev = []
    for e in index["episodes"]:
        root = RUNS.parent / "data/b601_demos" / Path(e["root"]).relative_to("outputs")
        m = read(root / e["manifest"])
        cfg = m["provenance"]["run_config"]["teacher"]
        assert m["complete"] and m["task_result"] == "success"
        path = root / "teacher" / e["episode_uid"] / "control.jsonl"
        assert sha(path) == e["control_sha256"] and cfg["force_target_N"] == e["target_N"]
        evidence = [json.loads(line) for line in path.open(encoding="utf8")]
        assert not any(r.get("parameter_update") for r in evidence)
        feedback_targets = {c["force_target_effective_N"] for c in evidence if c.get("gripper_action_source") == "teacher"
                            and c.get("send_status") == "submitted"}
        assert feedback_targets == {e["target_N"]}
        p, i = gains(cfg)
        dev.append(dict(run_uid=e["run_uid"], episode_uid=e["episode_uid"], recorded_object_id=e["object_id"],
                        object_group="plush" if e["object_id"] == "small_plush_toy" else "bottle",
                        target_N=e["target_N"], Kp=p, Ki=i, completed_grasps=1, frames=e["frames"],
                        pi0_current_training_updates=counts[e["run_uid"]],
                        pi0_split="train" if counts[e["run_uid"]] else "development_replay",
                        control_sha256=e["control_sha256"]))
    assert len({r["run_uid"] for r in dev}) == len(dev) == 10
    assert set(counts) == {r["run_uid"] for r in dev if r["pi0_current_training_updates"]}
    totals = {}
    for stage, split in sorted({(s["stage"], s["split"]) for s in sources}):
        ss = [s for s in sources if (s["stage"], s["split"]) == (stage, split)]
        slots = Counter()
        for row in ss:
            slots.update(json.loads(row["targets_and_slot_counts"]))
        totals[f"{stage}/{split}"] = dict(windows=sum(s["windows"] for s in ss),
                                            valid_history_slots_by_N=dict(sorted(slots.items())),
                                            runs=len({s["run_uid"] for s in ss}), sources=len(ss))
    assert [totals[k]["windows"] for k in ("nov04_gru/train", "run006_initial/train",
            "nov17_paired_adaptation/train", "nov17_paired_adaptation/validation")] == [9584, 9584, 611, 252]
    write_csv("weight_source_episodes.csv", sources)
    write_csv("development_grasps.csv", dev)
    active_sets = {k: sorted(map(float, v["valid_history_slots_by_N"])) for k, v in totals.items()}
    result = dict(sha256=weights, source_window_totals=totals, actual_target_sets=active_sets,
                  pi0_current_head_signature=read(brain_dir / "new_train.json")["final_parameter_sha"],
                  pi0_current_updates=sorted(counts.items()), prepared_manifest_sha256=sha(run_offline.PREPARED / "manifest.json"))
    (OUT / "exposure.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result["source_window_totals"], indent=2))


if __name__ == "__main__":
    main()

