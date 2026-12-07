"""Freeze the Stage 5 native paired pilot on the previously audited complete windows."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PAIR = Path(__file__).resolve().parents[1]
PROJECT = PAIR.parents[1]
DATA = PROJECT / "outputs/b601_stage5_native/data"
RUNS = Path.home() / "work/force-vla/runs"


def file_hash(path):
    """Hash one frozen input."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    """Select source frames before reading any new model output."""
    manifest = json.loads((DATA / "window_manifest.json").read_text(encoding="utf-8"))
    high = {}
    with (DATA / "windows.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["high_motion"]):
                high.setdefault(row["run_uid"], set()).add(int(row["frame_index"]))
    note_path = RUNS / "pi0-b601-history-learning-20261201/annotations.csv"
    with note_path.open(encoding="utf-8-sig", newline="") as stream:
        annotations = {r["run_uid"]: r for r in csv.DictReader(stream)}
    vis_path = RUNS / "b601-offline-batch1-20261201/arm/phase_protocol.json"
    visual = json.loads(vis_path.read_text(encoding="utf-8"))
    held = manifest["held_out_run_uids"]
    starts, runs = {}, {}
    for uid, eligible in manifest["starts_by_run"].items():
        grid = np.array([frame for frame in eligible if frame % 50 == 0], dtype=np.int64)
        if uid not in held:
            grid = grid[np.rint(np.linspace(0, len(grid) - 1, 8)).astype(np.int64)]
        starts[uid] = grid.tolist()
        note = annotations[uid]
        item = {
            "split": "dev" if uid in held else "train",
            "root": note["root"],
            "episode_uid": note["episode_uid"],
            "recorded_frames": int(note["frames"]),
            "high_motion_origins": [i for i in starts[uid] if i in high[uid]],
            "teacher_hold_on": int(note["teacher_hold_on"]),
            "confirmed_air": [int(note["air_start"]), int(note["air_stop_exclusive"])],
            "effective_open": int(note["teacher_effective_open"]),
            "mapped_master_final_open_stroke": int(note["leader_final_open_stroke"]),
        }
        if uid in held:
            annotations_v = visual[uid[:8]]
            item["visual_phases"] = {
                key: bounds for key, bounds in annotations_v["windows"].items() if bounds
            }
            if not annotations_v["windows"]["descent"]:
                item["visual_phases"]["placement_adjust"] = annotations_v["supplement"]["placement_adjust"]
        runs[uid] = item
    noise_artifact = "inference/paired_noise_seed417_linux.npy"
    noise = np.load(PAIR / noise_artifact, allow_pickle=False)
    assert noise.shape == (1, 50, 32) and noise.dtype == np.dtype("<f4") and noise.flags.c_contiguous
    noise_sha = hashlib.sha256(noise.tobytes()).hexdigest()
    assert noise_sha == "15e5c337d63e605f7d85c46ae24b09082cf73fff80639343fb5bbd4843764fcb"
    assert (
        file_hash(PAIR / noise_artifact) == "17645ee3879345a25a403cb2e742759bba3ed6aebc9a15def0ed96b63884cd25"
    )
    stage3 = PROJECT / "outputs/b601_algorithm_stage3/arm"
    old_stat = json.loads((stage3 / "all_history_rel/receipt.json").read_text(encoding="utf-8"))
    assert sum(len(v) for uid, v in starts.items() if uid not in held) == 64
    assert all(starts[uid] == list(range(0, 1300, 50)) for uid in held)
    protocol = {
        "version": 2,
        "run": "b601_stage5_paired500",
        "actual_optimizer_updates": [300, 500],
        "conditions": ["A6", "A7"],
        "chunk_size": 50,
        "denoising_steps": [2, 10],
        "noise_seed": 417,
        "noise_shape": [1, 50, 32],
        "noise_float32_cpu_bytes_sha256": noise_sha,
        "noise_artifact": noise_artifact,
        "noise_artifact_sha256": file_hash(PAIR / noise_artifact),
        "arms": old_stat["action_axes"][:6],
        "gripper": "A7 only. Seventh absolute target physical MAE per run by actual gripper source teleop/transition/teacher and mode. Signed opening is -close_sign*(new-old); compare within-chunk adjacent predicted and submitted opening increments. Hold micro-open uses consecutive FORCE_TRACK, current source teacher, and Teacher 0<opening<=0.5 degree. Also report all positive hold corrections and sustained true release as distinct sets. For each development release at R, report command increments at R, R+4/9/20 relative to R-1, first 21 slots' MAE/open direction, peak block-boundary flag; retain source clock. An angular prediction provides no discrete mode request or actual release event.",
        "held_out_run_uids": held,
        "starts_by_run": starts,
        "runs": runs,
        "fixed_axis_scales_deg": old_stat["scale_deg"][:6],
        "selection": "Complete Stage 5 windows on the frame%50==0 grid. Development uses all 26 per run. Each training run uses 8 distinct round-to-nearest-even equally spaced grid ranks, endpoints included. No padding, repeated tail, cross-run window or new checkpoint used for selection.",
        "raw_sources_sha256": {
            "window_manifest.json": file_hash(DATA / "window_manifest.json"),
            "windows.csv": file_hash(DATA / "windows.csv"),
            "annotations.csv": file_hash(note_path),
            "phase_protocol.json": file_hash(vis_path),
            "legacy_training_scales": file_hash(stage3 / "all_history_rel/receipt.json"),
            "B601-DM.urdf": file_hash(stage3 / "B601-DM.urdf"),
        },
        "axis_metrics": "For each run and subset score six physical angles against same-slot submitted Teacher targets. MAE divides by 6*number of active slots; report per-axis MAE, within-chunk direction for |Teacher[k]-Teacher[0]|>0.5 deg, from-source direction for |Teacher[k]-q_source|>0.5 deg, physical amplitude ratio per axis. Keep denominators and zero-displacement guard. Evaluate after native inverse mapping with original q_source.",
        "shape": "Subtract each prediction and each target's own first slot. Proximal amplitude=sum(abs(predicted excursions/old_train_axis_std))/sum(abs(Teacher excursions/old_train_axis_std)); shape ratio=sum(abs((predicted-Teacher excursions)/std))/same denominator. A static block yields amplitude 0 and shape ratio 1 on moving support. High-motion uses per-axis p90 |a[k]-a[0]|>=3 degrees on at least one of the first three axes.",
        "geometry": "Nominal B601-DM URDF end_link position error in mm (mean and p95); orientation geodesic angle in degrees. Target is the submitted six-axis Teacher path; no external pose measurement.",
        "phase": "Timestamp-independent local frame ranges [start,stop) from archived dual-camera review; approach, lift, transport, visible descent on bottle, placement_adjust on plush. Score only slots falling within the specified range. Confirmed air ranges are reported separately.",
        "baselines": [
            "Teacher exact trajectory (sanity oracle)",
            "source_hold: broadcast measured q_source",
            "teacher_first_static: broadcast Teacher action slot 0 (label-aware diagnostic)",
            "old_force_vla: previously selected Stage 3 all_history_rel with seed417 for both denoising steps",
        ],
        "aggregation": "Report development bottle and plush separately. For the eight training diagnostic runs publish per-run values and equal-run mean. Report both update counts and both denoising steps even when they conflict; same-run 6-axis errors are paired; no selection by pooled MAE/independent significance or assertion of task success.",
        "packet": "predictions/{A6,A7}/step_{000300,000500}/{train,dev}_{UID}.npz; uid,split,frame,anchor,target,valid,pred_2,pred_10,noise_sha. All predictions physical degrees. Must match independent raw q, targets, order and all valid 50-slot windows.",
    }
    serialized = json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path = PAIR / "protocol.json"
    previous = PAIR / "protocol_v1_windows.json"
    previous_hash = "af181ac77c75c6daa20b11fb1da6c8e2da129a672523d76134bd4201d2d95fe8"
    assert file_hash(previous) == previous_hash
    old = json.loads(previous.read_text(encoding="utf-8"))
    mutable = {"version", "noise_float32_cpu_bytes_sha256", "noise_artifact", "noise_artifact_sha256"}
    assert {k: v for k, v in old.items() if k not in mutable} == {
        k: v for k, v in protocol.items() if k not in mutable
    }
    if not path.exists() or path.read_text(encoding="utf-8") != serialized:
        if path.exists() and file_hash(path) != previous_hash:
            raise ValueError("An unexpected frozen protocol exists; refusing to replace it")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(serialized, encoding="utf-8", newline="\n")
        tmp.replace(path)
    print(file_hash(path), sum(map(len, starts.values())), protocol["noise_float32_cpu_bytes_sha256"])


if __name__ == "__main__":
    main()
