"""Evaluate policy snapshots on separate recorded inputs and simplified plant rollouts."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation

from train import FROZEN, OUT, digest, write_report


BASE = OUT.parent / "matched_repeat_20261110_01"
sys.path.insert(0, str(FROZEN.parents[1]))
from analyze import verified_lines


def prepare(run_id):
    folder, = BASE.glob(run_id + "_balanced")
    run = Path(json.loads((folder / "terminal.json").read_bytes())["result"]).parent
    stream = run / "stream"
    manifest = json.loads((stream / "manifest.json").read_bytes())
    assert manifest["complete"]
    files = manifest["files"]
    checkpoint = torch.load(FROZEN / "training/last.pt", map_location="cpu", weights_only=True, mmap=True)
    training_stamps = {row["action_ns"] for row in checkpoint["replay"]["rows"]}
    del checkpoint
    previous_speeds = {}
    wanted = []
    target = start = prior_target = None
    for row in verified_lines(stream / "control.jsonl", files["control.jsonl"]):
        previous_speeds[row["tick_id"]] = row.get("u_label_deg_s")
        assert row.get("send_start_ns") is None or row["send_start_ns"] not in training_stamps
        if row.get("rl", {}).get("stage") != "evaluate_sac" or row["send_status"] != "submitted":
            continue
        assert row["rl"]["model"] == "deploy:5a521a196d84"
        effective = row["force_target_effective_N"]
        if effective != target:
            prior_target = target if target is not None else effective
            target, start = effective, row["rl"]["target_segment_ns"]
        age = (row["decision_anchor_ns"] - start) / 1e9
        if age <= 1.5 or row["tick_id"] % 4 == 0:
            wanted.append((row, prior_target, age))
    raw_rows = [(row["timestamp_ns"], row["arrival_timestamp_ns"], row["sequence"],
                 row["values"].get("left.normal_force", 0.0), row["values"].get("right.normal_force", 0.0),
                 row["is_valid"]) for row in verified_lines(stream / "raw_force.jsonl", files["raw_force.jsonl"])]
    timestamps, arrivals, sequences = [np.array([row[i] for row in raw_rows], dtype=np.int64) for i in range(3)]
    forces = np.array([row[3:5] for row in raw_rows])
    valid = np.array([row[5] for row in raw_rows], dtype=bool)
    assert np.all(np.diff(timestamps) >= 0)
    histories, states, metadata, offsets = [], [], [], [0]
    for row, from_target, age in wanted:
        anchor = row["decision_anchor_ns"]
        window = row["rl_window"]
        lo, hi = np.searchsorted(timestamps, [window["start_ns"], anchor], side="right")
        indices = np.arange(lo, hi)
        indices = indices[arrivals[indices] <= anchor]
        seq = sequences[indices]
        assert (len(seq), seq.min(), seq.max()) == (window["count"], window["first_seq"], window["last_seq"])
        last = indices[valid[indices]][-1]
        assert abs(forces[last].mean() - row["force_mean_N"]) < 1e-9
        history = np.zeros((len(indices), 5), dtype=np.float32)
        history[:, :2] = forces[indices]
        history[~valid[indices], :2] = 0
        history[1:, 2] = np.diff(timestamps[indices]) / 1e9
        history[:, 3] = (anchor - timestamps[indices]) / 1e9
        history[:, 4] = valid[indices]
        target = row["force_target_effective_N"]
        # The deployed Actor has target age and direct dt disabled. Actual dt still drives force rate.
        state = [target, target - row["force_mean_N"],
                 row["close_sign"] * (row["q_prev_sent_deg"] - row["q_measured_deg"]),
                 previous_speeds[row["prev_successful_tick_id"]], row["dt_control_s"], age,
                 1.0, window["covered_s"], window["valid_fraction"], 0.0]
        histories.append(history)
        states.append(state)
        metadata.append([from_target, age, row["rl_prediction"]["speed_deg_s"], row["tick_id"]])
        offsets.append(offsets[-1] + len(indices))
    np.savez_compressed(OUT / f"{run_id}_windows.npz", history=np.concatenate(histories),
                        states=np.array(states, dtype=np.float32), meta=np.array(metadata), offsets=np.array(offsets))
    write_report(OUT / f"{run_id}_provenance.json", {"run": str(run), "windows": len(wanted),
                 "training_action_timestamps_disjoint": True, "source_files": files})
    print(f"Prepared {run_id}: {len(wanted)} verified real windows", flush=True)


def inputs(run_id):
    with np.load(OUT / f"{run_id}_windows.npz") as archive:
        history, states, meta, offsets = [archive[key] for key in ("history", "states", "meta", "offsets")]
    windows = [Observation(history[i:j], state) for i, j, state in zip(offsets[:-1], offsets[1:], states, strict=True)]
    return windows, states, meta


@torch.inference_mode()
def observed_actions(policy, windows, states, meta):
    actor, norm, scale, _ = policy
    velocities, rates = [], []
    for offset in range(0, len(windows), 128):
        batch = collate(windows[offset:offset + 128], norm, "cuda")
        velocities.extend(scale.denormalize(u) for u in actor(batch).tolist())
        rates.extend((batch.state[:, 0] * norm.state_scale[0] + norm.state_mean[0]).tolist())
    velocity, rate = np.array(velocities), np.array(rates)
    result = {}
    for before, target in [(10, 1), (5, 3), (5, 5), (1, 10), (3, 10)]:
        selected = (states[:, 0] == target) & (meta[:, 0] == before)
        if not selected.any():
            continue
        error, age = states[:, 1], meta[:, 1]
        near = selected & (np.abs(error) <= 0.2) & (np.abs(rate) >= 2.0) & (age >= 1.5)
        quiet = selected & (np.abs(error) >= 0.04) & (np.abs(error) <= 0.1) & (np.abs(rate) <= 0.5)
        settled = selected & (np.abs(error) < 0.04) & (np.abs(rate) <= 0.5)
        start = selected & (age <= 1)
        result[f"{before}to{target}"] = {
            "windows": int(selected.sum()), "opening_mean_first_1s_deg_s": float(-velocity[start].mean()),
            "dynamic_near_band_count": int(near.sum()),
            "dynamic_near_band_speed_p95_deg_s": float(np.quantile(np.abs(velocity[near]), .95)) if near.any() else None,
            "quiet_error_count": int(quiet.sum()),
            "quiet_correct_direction_fraction": float(np.mean(error[quiet] * velocity[quiet] > 0)) if quiet.any() else None,
            "settled_count": int(settled.sum()),
            "settled_speed_p95_deg_s": float(np.quantile(np.abs(velocity[settled]), .95)) if settled.any() else None,
            "action_change_from_recorded_rms_deg_s": float(np.sqrt(np.mean((velocity[selected] - meta[selected, 2]) ** 2))),
        }
    return result, float(np.max(np.abs(velocity - meta[:, 2])))


@torch.inference_mode()
def simulated_steps(policy):
    sys.path.insert(0, str(OUT.parent / "reward_stability_20261109"))
    from compare_closed_loop import ClosedLoop, Plant, score_step
    from lerobot.force_control.config import TeacherConfig
    from lerobot.force_control.teacher import ForceTeacher

    fit = json.loads((OUT.parent / "actor_critic_diagnosis_20261109/plant.json").read_bytes())["plant"]
    alternate = json.loads((OUT.parent / "closure_resolution_20261105/plant_identification.json").read_bytes())
    models = {"fit_a": Plant(**fit), "fit_b": Plant(**{key: alternate[key] for key in fit})}
    settings = json.loads((BASE / "final_ip.json").read_bytes())["teacher"]
    actor, norm, scale, _ = policy
    cases = []
    for name, plant in models.items():
        for start, target, seconds in ((10.0, 1.0, 45), (5.0, 3.0, 60)):
            for lag in (0.006, 0.014):
                loop = ClosedLoop(plant, start, lag)
                teacher = ForceTeacher(TeacherConfig(**{**settings, "force_target_N": start}), close_sign=1)
                teacher.arm()
                teacher.start(loop.inputs().now_ns, loop.q, force_N=start)
                teacher.set_target(target)
                cases.append({"fit": name, "start": start, "target": target, "duration_s": seconds,
                              "lag_ms": lag * 1000, "loop": loop, "teacher": teacher, "force": [], "speed": []})
    for tick in range(3000):
        elapsed = tick * .02
        active = [case for case in cases if elapsed < case["duration_s"] and not case.get("fault")]
        if not active:
            break
        batch = collate([c["loop"].observation(c["target"], elapsed) for c in active], norm, "cuda")
        for case, normalized in zip(active, actor(batch).tolist(), strict=True):
            loop = case["loop"]
            speed = scale.denormalize(normalized)
            sample = loop.inputs()
            proposal = case["teacher"].propose(sample)
            delta = speed * .02
            proposal = replace(proposal, q_candidate_deg=loop.reference + delta, u_raw_deg_s=speed,
                               delta_raw_deg=delta, delta_i_deg=0.0, delta_p_deg=0.0, delta_student_deg=delta)
            case["force"].append(loop.force)
            case["speed"].append(speed)
            error, _ = loop.advance(sample, proposal)
            if error:
                case["fault"] = error
    result = []
    for case in cases:
        t = np.arange(len(case["force"])) * .02
        force = np.array(case["force"])
        target = case["target"]
        outside = np.flatnonzero(np.abs(force - target) > .1)
        final = int(outside[-1] + 1) if len(outside) else 0
        sustained = final < len(t) and t[-1] - t[final] >= .5 and not case.get("fault")
        scores = score_step(t, force, target, np.array(case["speed"]))
        result.append({key: case.get(key) for key in ("fit", "start", "target", "lag_ms", "fault")}
                      | scores | {"sustained_entry_s": float(t[final]) if sustained else None,
                                  "mae_N": float(np.mean(np.abs(force - target))),
                                  "undershoot_N": float(max(0, target - force.min()))})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="R04", choices=("R04", "R08"))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--policies", type=Path, nargs="*")
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.prepare:
        prepare(args.run)
    if args.policies:
        windows, states, meta = inputs(args.run)
        for path in args.policies:
            model = load_policy(path, device="cuda")
            recorded, max_delta = observed_actions(model, windows, states, meta)
            if path.resolve() == (FROZEN / "deployment.pt").resolve():
                assert max_delta < .002, max_delta
            simulation = simulated_steps(model) if args.simulate else None
            label = "seed" if path.name == "deployment.pt" else path.parent.name + "_" + path.stem
            write_report(OUT / f"probe_{args.run}_{label}.json", {"policy": str(path.resolve()),
                         "sha256": digest(path), "real_action_only": recorded,
                         "max_delta_from_recorded_speed_deg_s": max_delta, "simplified_plant": simulation})
            print(json.dumps({"run": args.run, "policy": label, "drop_probes": {key: recorded[key] for key in ("10to1", "5to3")},
                              "sim_sustained_entry_s": [r["sustained_entry_s"] for r in simulation] if simulation else None}), flush=True)
