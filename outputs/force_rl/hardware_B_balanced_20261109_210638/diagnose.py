"""Separate measured 3 N exits, replay mix, and frozen Actor/Critic changes."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
EARLY = ROOT / "hardware_live_damping_20261109_194916"
LATE = ROOT / "hardware_B_drop_focus_20261109_204426"
sys.path.insert(0, str(ROOT / "actor_critic_diagnosis_20261109"))
import observed_windows as windows
from lerobot.force_rl.learner import SACLearner, load_policy
from lerobot.force_rl.model import collate
from lerobot.force_rl.observations import Observation


def stats(values):
    return {
        "mean": float(np.mean(values)), "sd": float(np.std(values)), "min": float(np.min(values)),
        "max": float(np.max(values)), "p05": float(np.quantile(values, .05)), "p95": float(np.quantile(values, .95)),
    }


def stationary(target, error, rate=0.0):
    ages = np.arange(159, -1, -1) * .0025
    history = np.ones((160, 5), dtype=np.float32)
    history[:, :2] = (target - error - rate * ages)[:, None]
    history[1:, 2] = .0025
    history[0, 2] = 0.
    history[:, 3] = ages
    state = np.array([target, error, 0., 0., .02, 10., 1., .3975, 1., 0.], dtype=np.float32)
    return Observation(history, state)


def trace(run, expected):
    file = run / "stream/control.jsonl"
    manifest = json.loads((run / "stream/manifest.json").read_bytes())
    with file.open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == manifest["files"][file.name]["sha256"]
    rows = []
    with file.open("rb") as source:
        for line in source:
            row = json.loads(line)
            rl = row.get("rl", {})
            if rl.get("stage") != "evaluate_sac" or row["force_target_effective_N"] != 3:
                continue
            if row["send_status"] != "submitted" or not row["force_valid"] or not row["feedback_valid"]:
                continue
            assert rl["model"] == expected and not rl["learner"].get("actor_updates")
            rows.append(row)
    t0 = rows[0]["rl"]["target_segment_ns"]
    t = np.array([(r["decision_anchor_ns"] - t0) * 1e-9 for r in rows])
    force = np.array([r["force_mean_N"] for r in rows])
    command = np.array([r["u_label_deg_s"] for r in rows])
    age = np.array([r["force_age_ns"] * 1e-6 for r in rows])
    valid = t >= 2.0
    outside = abs(force - 3.) > .1
    i_peak = int(np.argmax(force))
    return {
        "count": len(t), "first_force_N": float(force[0]),
        "post_2s_force_N": stats(force[valid]), "post_2s_command_deg_s": stats(command[valid]),
        "post_2s_outside_rows": int((valid & outside).sum()),
        "post_2s_under_rows": int((valid & (force < 2.9)).sum()),
        "post_2s_over_rows": int((valid & (force > 3.1)).sum()),
        "last_outside_t_s": float(t[outside][-1]),
        "force_age_ms": stats(age), "decision_gap_ms": stats(np.diff(t) * 1000),
        "peak_at_s": float(t[i_peak]), "peak_force_N": float(force[i_peak]),
        "commands_first_250ms_deg_s": command[t < .25].tolist(),
    }


def by_target(rows):
    return {str(k): v for k, v in sorted(Counter(float(r.observation.state[0]) for r in rows).items())}


@torch.inference_mode()
def critic_gaps(learner, obs, center=None):
    values = []
    for i in range(0, len(obs), 128):
        batch = collate(obs[i:i + 128], learner.normalization, learner.device)
        reference = np.zeros(len(obs[i:i + 128])) if center is None else center[i:i + 128]
        center_speed = torch.tensor(reference, device=learner.device, dtype=torch.float32)
        vals = []
        for delta in (-2., 0., 2.):
            speed = center_speed + delta
            action = torch.where(speed >= 0, speed / learner.action_scale.closing_deg_s,
                                 speed / learner.action_scale.opening_deg_s)
            vals.append(learner.critic(batch, action).min(dim=0).values.cpu().numpy())
        values.append(np.stack(vals, axis=-1))
    return np.concatenate(values)


def main():
    torch.set_num_threads(1)
    report_files = {key: json.loads((folder / "hardware_training_metrics.json").read_bytes())
                    for key, folder in (("before", EARLY), ("after", LATE))}
    runs = {}
    [runs["before"]] = (EARLY / "trained_B").glob("*/run")
    [runs["after"]] = (LATE / "recovery/trained_B").glob("*/run")
    report = {"trace": {}, "replay": {}, "probes": {}}
    for label, run in runs.items():
        report["trace"][label] = trace(run, report_files[label]["frozen_after"]["plan"]["model"])
        print(label, "trace", report["trace"][label], flush=True)
    # Use the same real 3 N and 5 N input windows for both snapshots.
    windows.RUN = runs["before"]
    records = windows.load_windows()
    obs = [o for o, _, _, _ in records]
    rows = [r for _, r, _, _ in records]
    state = np.stack([o.state for o in obs])
    indices = {
        "3N_steady_actual": np.flatnonzero((state[:, 0] == 3) & (abs(state[:, 1]) <= .06) & (state[:, 5] >= 2.)),
        "5N_steady_actual": np.flatnonzero((state[:, 0] == 5) & (abs(state[:, 1]) <= .06) & (state[:, 5] >= 2.)),
        "1N_steady_actual": np.flatnonzero((state[:, 0] == 1) & (abs(state[:, 1]) <= .10) & (state[:, 5] >= 2.)),
    }
    base, newest = [load_policy(Path(report_files[k]["training"]["deployment"])) for k in ("before", "after")]
    assert base[1:3] == newest[1:3]
    for key, model in (("before", base), ("after", newest)):
        if key == "before":
            logged = np.array([row["rl_prediction"]["speed_deg_s"] for row in rows])
            maximum = float(np.max(abs(windows.infer(obs, model) - logged)))
            assert maximum < .001, maximum
            report["matched_recorded_action_max_error_deg_s"] = maximum
        path = Path(report_files[key]["training"]["checkpoint"])
        learner, replay, _, progress = SACLearner.load(path, device="cuda")
        report["replay"][key] = {"all": by_target(replay._rows), "objects": replay.object_counts,
                                 "updates": learner.updates, "actor_updates": learner.actor_updates,
                                 "temperature": learner.temperature, "actor_lr": learner.actor_optimizer.param_groups[0]["lr"],
                                 "critic_lr": learner.critic_optimizer.param_groups[0]["lr"],
                                 "pending_batches": progress["pending_update_batches"]}
        if key == "after":
            old_size = report_files["before"]["training"]["replay_after"]
            report["replay"]["added"] = by_target(replay._rows[old_size:])
            report["replay"]["added_faults"] = dict(Counter(r.fault_kind for r in replay._rows[old_size:] if r.terminated))
        print(key, "replay", report["replay"][key], flush=True)
        del replay
        evidence = {}
        for label, selected in indices.items():
            states = [obs[i] for i in selected]
            u = windows.infer(states, model)
            baseline_u = windows.infer(states, base)
            q = critic_gaps(learner, states, baseline_u)
            evidence[label] = {
                "n": len(states), "speed_deg_s": stats(u),
                "speed_minus_before_deg_s": stats(u - baseline_u),
                "Q_close_minus_open_centered_at_before_actor": stats(q[:, 2] - q[:, 0]),
                "Q_close_preference_fraction": float(np.mean(q[:, 2] > q[:, 0])),
            }
        synthetic = [stationary(target, error, rate) for target in (1., 3., 5.)
                     for error in (-.08, 0., .08) for rate in (-1., 0., 1.)]
        q = critic_gaps(learner, synthetic)
        evidence["synthetic"] = {
            "targets_N": [1, 3, 5], "errors_N": [-.08, 0, .08], "rates_N_s": [-1, 0, 1],
            "speed_deg_s": windows.infer(synthetic, model).reshape(3, 3, 3).tolist(),
            "Q_close_minus_open": (q[:, 2] - q[:, 0]).reshape(3, 3, 3).tolist(),
        }
        print(key, "3 N paired probe", evidence["3N_steady_actual"], flush=True)
        report["probes"][key] = evidence
        del learner
    (OUT / "diagnosis.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
