"""Read-only comparison of the official BC artifact, experiment, and offline Shadow admission."""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lerobot.force_control.types import ControlInputs, ControlPhase, ForceObservation, TeacherProposal
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.model import collate, predict_speed
from lerobot.force_rl.online import OnlineControl
from lerobot.force_rl.process import load_cpu_policy
from lerobot.force_rl.session import RLSession
from lerobot.sensors import SensorSample

OUT = Path(__file__).resolve().parent
HOLD = OUT.parent / "ip_holdout_20261106"
sys.path.insert(0, str(HOLD))
sys.path.insert(0, str(HOLD / "rate_input_trial"))
from evaluate import BASE, FOLDERS, TRACE_ROOT, _predict, digest, load_holdout  # noqa: E402
from rate_bc import CK as EXPERIMENT, rate_input  # noqa: E402

BC = OUT / "bc"
CASES = (
    (FOLDERS[0], (5.0, 3.0)),
    (FOLDERS[1], (3.0, 7.0)),
    (FOLDERS[1], (7.0, 10.0)),
    (FOLDERS[1], (10.0, 1.0)),
)


def read(path):
    """Read an on-disk JSON file."""
    return json.loads(path.read_bytes())


def shadow_smoke(cfg, policy, folder, meta, tick):
    """Exercise real Shadow request/propose/commit at the recorded first tick with archived Raw."""
    stream = TRACE_ROOT / folder / "run/stream"
    with (stream / "control.jsonl").open("rb") as source:
        row = next(row for row in map(json.loads, source) if row["tick_id"] == tick.tick_id)
    anchor = tick.anchor_ns
    learner = SimpleNamespace(
        progress={},
        status={},
        saved=None,
        learning=SimpleNamespace(value=False),
        actor_learning=SimpleNamespace(value=False),
    )
    control = OnlineControl(cfg, policy, policy, learner, "bottle")
    samples = []
    with (stream / "raw_force.jsonl").open("rb") as source:
        for line in source:
            raw = json.loads(line)
            if raw["arrival_timestamp_ns"] > anchor:
                break
            if raw["timestamp_ns"] < tick.observation.window_start_ns:
                continue
            samples.append(
                SensorSample(
                    timestamp_ns=raw["timestamp_ns"],
                    arrival_timestamp_ns=raw["arrival_timestamp_ns"],
                    sequence=raw["sequence"],
                    values=raw["values"] or {},
                    is_valid=raw["is_valid"],
                    status=raw["status"],
                    error=raw["error"],
                )
            )
    for s in samples:
        control.observe_raw(s)
    force = next(s for s in samples if s.sequence == row["force_sequence"])
    control.previous_speed = float(tick.observation.state[3])
    control.target_changed_ns = anchor
    control.target = (tick.target_N, anchor, 1 if meta["from_target_N"] < tick.target_N else -1)
    control.in_contact = bool(tick.observation.state[6])
    control.contact_since = tick.observation.window_start_ns
    assert control.request("shadow_bc") is None
    observation = ForceObservation(
        force.values["left.normal_force"],
        force.values["right.normal_force"],
        force.timestamp_ns,
        force.arrival_timestamp_ns,
        force.sequence,
    )
    inputs = ControlInputs(
        anchor,
        row["dt_control_s"],
        row["q_measured_deg"],
        row["q_prev_sent_deg"],
        observation,
        row["feedback_received_ns"],
        row["feedback_sequence"],
    )
    proposal = TeacherProposal(
        revision=0,
        phase=ControlPhase.FORCE_TRACK,
        next_phase=ControlPhase.FORCE_TRACK,
        inputs=inputs,
        command_enabled=True,
        target_N=tick.target_N,
        target_version=row["target_version"],
        error_N=tick.target_N - row["force_mean_N"],
        delta_i_deg=row["delta_i_deg"],
        delta_p_deg=row["delta_p_deg"],
        delta_raw_deg=row["delta_raw_deg"],
        u_raw_deg_s=row["u_raw_deg_s"],
        q_candidate_deg=row["q_candidate_deg"],
    )
    original_q = row["q_candidate_deg"]
    assert control.propose(row, proposal, aligned=True) is proposal
    assert np.array_equal(control.observation.history, tick.observation.history)
    assert np.array_equal(control.observation.state, tick.observation.state)
    ref = predict_speed(policy.actor, tick.observation, policy.normalization, policy.scale)
    assert row["rl_prediction"]["speed_deg_s"] == ref
    assert row["q_candidate_deg"] == original_q and row["gripper_action_source"] == "teacher"
    outgoing = control.finish_tick(row, anchor, None, None)
    assert not outgoing and row["rl"]["shadow_bc_verified"] and not row["rl"]["bc_submitted"]
    assert not learner.learning.value and not learner.actor_learning.value
    return {
        "tick": tick.tick_id,
        "shadow_command": "shadow_bc",
        "candidate_identity_preserved": True,
        "proposal_source": row["gripper_action_source"],
        "bc_shadow_verified_on_archived_ip_receipt": True,
        "learning": False,
        "owner_predicted_deg_s": ref,
        "verified_raw_rows": len(samples),
    }


def compare_case(cfg, policy, experiment, folder, change):
    """Compare independently fitted models separately from two input paths with the exact same weights."""
    meta, ticks = load_holdout(folder, change=change)
    raw = [t.observation for t in ticks]
    norm = policy.normalization
    manual_norm = replace(norm, relative_force_rate=False)
    for i in range(0, len(raw), 128):
        section = raw[i : i + 128]
        production = collate(section, norm, "cpu")
        reference = collate([rate_input(o) for o in section], manual_norm, "cpu")
        for field in ("history", "state", "mask"):
            assert torch.equal(getattr(production, field), getattr(reference, field))
    official = _predict(ticks, (policy.actor, norm, policy.scale, lambda obs: obs))
    original = _predict(ticks, (experiment[0], experiment[1], experiment[2], rate_input))
    same_weights = _predict(ticks, (policy.actor, manual_norm, policy.scale, rate_input))
    assert np.array_equal(official, same_weights)
    ip = np.asarray([t.submitted_speed_deg_s for t in ticks])
    ts = np.asarray([(t.anchor_ns - meta["switch_anchor_ns"]) / 1e9 for t in ticks])
    regions = {"all": np.ones(len(ticks), dtype=bool), "first_second": ts < 1, "last_second": ts > ts[-1] - 1}
    out = {
        "session": folder,
        "run_uid": meta["run_uid"],
        "from_N": change[0],
        "to_N": change[1],
        "first": {
            "tick": meta["switch_tick"],
            "ip": float(ip[0]),
            "official": float(official[0]),
            "experiment": float(original[0]),
        },
        "all_collated_history_state_mask_equal_with_same_normalization": True,
        "same_weights_max_difference": 0.0,
        "regions": {},
        "raw_shadow": shadow_smoke(cfg, policy, folder, meta, ticks[0]),
    }
    for name, b in regions.items():
        out["regions"][name] = {
            "n": int(b.sum()),
            "official_vs_ip_mae": float(np.abs(official[b] - ip[b]).mean()),
            "experiment_vs_ip_mae": float(np.abs(original[b] - ip[b]).mean()),
            "official_vs_ip_signed_bias": float((official[b] - ip[b]).mean()),
            "official_minus_experiment_mae": float(np.abs(official[b] - original[b]).mean()),
            "official_minus_experiment_abs_max": float(np.abs(official[b] - original[b]).max()),
        }
    return out


def main():
    """Verify six original demonstrations, inference compatibility, and the production Shadow software path."""
    cfg = RLConfig.load(BC / "config.json")
    before = RLConfig.load(BASE / "config.json")
    assert (
        cfg
        == replace(before, bc=replace(before.bc, relative_force_rate=True))
        == RLConfig.load(OUT / "training_config.json")
    )
    data = read(BC / "data_report.json")
    baseline = read(BASE / "data_report.json")
    assert data["episodes"] == baseline["episodes"] and len(data["episodes"]) == 6
    assert data["source"] == "verified_teacher"
    log = read(BC / "bc_report.json")
    assert log["best_epoch"] == 60 and not log["independent_validation"]
    path = BC / "best.pt"
    policy = load_cpu_policy(path, "bc:" + digest(path)[:12])
    assert policy.normalization.relative_force_rate and policy.scale == cfg.action
    assert policy.contract["schema"] == "force_rl_native_history_v1"
    RLSession.validate_policy(SimpleNamespace(config=cfg, backend="b601"), policy)
    try:
        RLSession.validate_policy(SimpleNamespace(config=before, backend="b601"), policy)
    except ValueError:
        pass
    else:
        raise AssertionError("A different rate configuration passed admission")
    experiment = load_policy(EXPERIMENT, "cpu")
    assert not experiment[1].relative_force_rate
    raw_norm = replace(policy.normalization, relative_force_rate=False)
    norm_delta = max(
        float(np.max(np.abs(np.asarray(getattr(raw_norm, k)) - np.asarray(getattr(experiment[1], k)))))
        for k in ("history_mean", "history_scale", "state_mean", "state_scale")
    )
    equal_weights = all(
        torch.equal(w, experiment[0].state_dict()[k]) for k, w in policy.actor.state_dict().items()
    )
    report = {
        "scope": "Standard offline CLI training and CPU inference. B601 admission and online Shadow's proposal/commit logic executed on archived I-P data. No motor, sensor, hardware connection or actual real-time Shadow session.",
        "bc_kind": log["source"],
        "bc_root": str(BC),
        "config_sha256": digest(BC / "config.json"),
        "policy_sha256": digest(path),
        "experiment_sha256": digest(EXPERIMENT),
        "episodes": len(data["episodes"]),
        "train_run_uids": sorted({x for ep in data["episodes"] for x in ep["run_uids"]}),
        "eligible_train_labels": sum(e["supervised_rows"] for e in data["episodes"]),
        "config_change": "bc.relative_force_rate = true",
        "model_config": asdict(cfg.model),
        "action": asdict(cfg.action),
        "independent_training_validation": log["independent_validation"],
        "production_b601_admission": True,
        "mismatched_legacy_input_config_rejected": True,
        "weights_identical_to_experiment": equal_weights,
        "fit_normalization_stats_max_diff": norm_delta,
        "cases": [compare_case(cfg, policy, experiment, folder, change) for folder, change in CASES],
    }
    assert set(report["train_run_uids"]).isdisjoint(x["run_uid"] for x in report["cases"])
    report["total_observations"] = sum(c["regions"]["all"]["n"] for c in report["cases"])
    report["max_actual_retraining_diff_deg_s"] = max(
        c["regions"]["all"]["official_minus_experiment_abs_max"] for c in report["cases"]
    )
    tmp = OUT / "shadow_verification.tmp"
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(OUT / "shadow_verification.json")
    print(report["total_observations"], report["max_actual_retraining_diff_deg_s"], flush=True)


if __name__ == "__main__":
    main()
