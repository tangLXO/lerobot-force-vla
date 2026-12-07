"""Evaluate fixed policies on the actual decision histories of two new archived I-P sessions.

From the repository root, with src on PYTHONPATH: python outputs/force_rl/ip_holdout_20261106/evaluate.py
load_holdout(folder) returns metadata and BCTick records for the downward transition including its first tick.
"""

import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.data import _encode, _submitted_speed
from lerobot.force_rl.learner import load_policy
from lerobot.force_rl.model import collate
from lerobot.force_student.data import holding_decision
from lerobot.sensors import SensorSample

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
TRACE_ROOT = REPO / "outputs/force_teacher_tuning"
BASE = OUT.parent / "ip20_policy400_20261106/bc"
EXPERIMENT = OUT.parent / "ip_action_scale_20261106"
RELATIVE = EXPERIMENT / "relative_input_trial"
sys.path.insert(0, str(RELATIVE))
from relative_trial import relative  # noqa: E402

FOLDERS = ("8ce87919219949629fecb832db45b555", "19f3b239389d43bfa671bce6e2aaca83")
REPLAY = TRACE_ROOT / "11698e2eb1f1426fb14fe93a7a48cebf/run/rl/last.pt"
MODELS = {
    "abs_bc": (BASE / "best.pt", False, None),
    "abs_sac": (EXPERIMENT / "fresh_bc/offline_only.pt", False, EXPERIMENT / "fresh_bc/report.json"),
    "abs_cql5": (
        OUT / "raw_cql_reproduction/OFFLINE_ONLY_raw_cql5_sac.pt",
        False,
        OUT / "raw_cql_reproduction/reproduction.json",
    ),
    "rel_bc": (RELATIVE / "OFFLINE_ONLY_relative_bc.pt", True, None),
    "rel_sac": (RELATIVE / "OFFLINE_ONLY_relative_sac.pt", True, RELATIVE / "sac_report.json"),
    "rel_cql5": (RELATIVE / "cql5/OFFLINE_ONLY_relative_sac.pt", True, RELATIVE / "cql5/sac_report.json"),
}


def read_json(path):
    """Decode an existing archived JSON document."""
    return json.loads(path.read_bytes())


def digest(path):
    """Hash the entire file used by this evaluation."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verified_rows(stream, manifest, name):
    """Verify the manifest hash, size, row count and run identity before decoding."""
    evidence = manifest["files"][name]
    path = stream / name
    assert path.stat().st_size == evidence["size_bytes"] and digest(path) == evidence["sha256"]
    with path.open("rb") as source:
        rows = [json.loads(line) for line in source]
    assert len(rows) == evidence["rows"] and all(r["run_uid"] == manifest["run_uid"] for r in rows)
    return rows


def load_holdout(folder, change=None):
    """Return metadata and causal BCTicks for the downward step or an explicit target pair."""
    stream = TRACE_ROOT / folder / "run/stream"
    manifest = read_json(stream / "manifest.json")
    cfg = manifest["metadata"]["config"]
    assert manifest["complete"] and cfg["backend"] == "b601" and cfg["runtime"]["object_id"] == "bottle"
    assert cfg["teacher"]["controller_type"] == "ip" and cfg["runtime"]["control_hz"] == 50
    assert cfg.get("rl") is None and cfg.get("student") is None
    rows = verified_rows(stream, manifest, "control.jsonl")
    raw_rows = verified_rows(stream, manifest, "raw_force.jsonl")
    raw = [
        SensorSample(
            timestamp_ns=r["timestamp_ns"],
            arrival_timestamp_ns=r["arrival_timestamp_ns"],
            sequence=r["sequence"],
            values=r["values"] or {},
            status=r["status"],
            is_valid=r["is_valid"],
            error=r["error"],
        )
        for r in raw_rows
    ]
    assert all(a.sequence < b.sequence for a, b in zip(raw, raw[1:], strict=False))
    assert all(a.arrival_timestamp_ns <= b.arrival_timestamp_ns for a, b in zip(raw, raw[1:], strict=False))
    config = RLConfig.load(BASE / "config.json")
    ticks, _ = _encode(
        rows, dict.fromkeys(r["tick_id"] for r in rows), tuple(raw), config.observation, config.action
    )
    by_id = {r["tick_id"]: r for r in rows}
    switches = [
        i
        for i in range(1, len(rows))
        if holding_decision(rows[i])
        and rows[i].get("force_target_effective_N") is not None
        and rows[i - 1].get("force_target_effective_N") is not None
        and (
            rows[i]["force_target_effective_N"] < rows[i - 1]["force_target_effective_N"]
            if change is None
            else (rows[i - 1]["force_target_effective_N"], rows[i]["force_target_effective_N"]) == change
        )
    ]
    assert len(switches) == 1
    start = switches[0]
    switch, before = rows[start], rows[start - 1]
    target, time0 = switch["force_target_effective_N"], switch["decision_anchor_ns"]
    assert switch["event"] == "parameters" and switch["parameter_update"]["timestamp_ns"] == time0
    assert switch["parameter_update"]["teacher"]["force_target_N"] == target
    selected = []
    excluded = Counter()
    raw_force_differences = []
    raw_sequence_differences = []
    for tick, r in zip(ticks[start:], rows[start:], strict=True):
        if r.get("phase") != "FORCE_TRACK" or r["force_target_effective_N"] != target:
            break
        assert r.get("controller_algorithm") == "ip" and r.get("gripper_action_source") == "teacher"
        assert holding_decision(r)
        o = tick.observation
        speed = tick.submitted_speed_deg_s
        if o is None or speed is None or r.get("action_label_valid") is not True:
            excluded["unavailable verified action or observation"] += 1
            continue
        assert np.isclose(speed, r["u_label_deg_s"], rtol=1e-8, atol=1e-8)
        assert (
            o.anchor_ns == r["decision_anchor_ns"]
            and o.timestamps_ns.max() <= o.anchor_ns
            and o.arrival_timestamps_ns.max() <= o.anchor_ns
        )
        assert o.timestamps_ns.min() >= o.window_start_ns and r["feedback_received_ns"] <= o.anchor_ns
        assert o.state[0] == target and np.isclose(
            o.state[5], (o.anchor_ns - time0) / 1e9, rtol=1e-6, atol=1e-8
        )
        prev = by_id[r["prev_successful_tick_id"]]
        assert prev["decision_anchor_ns"] < o.anchor_ns and np.isclose(
            o.state[3], _submitted_speed(prev), rtol=1e-6, atol=1e-8
        )
        raw_force_differences.append(abs(target - o.state[1] - r["force_mean_N"]))
        latest_valid_seq = int(o.sequences[np.where(o.history[:, -1] == 1)[0][-1]])
        raw_sequence_differences.append(latest_valid_seq - r["force_sequence"])
        selected.append(tick)
    assert selected[0].tick_id == switch["tick_id"]
    first = selected[0]
    o = first.observation
    uid = manifest["run_uid"]
    evidence = {
        "folder": folder,
        "run_uid": uid,
        "object": cfg["runtime"]["object_id"],
        "condition": cfg["runtime"]["contact_condition_id"],
        "terminal_reason": rows[-1].get("failure_reason"),
        "files": manifest["files"],
        "from_target_N": before["force_target_effective_N"],
        "target_N": target,
        "switch_tick": first.tick_id,
        "switch_anchor_ns": time0,
        "switch_event": switch["event"],
        "switch_receipt_ns": switch["parameter_update"]["timestamp_ns"],
        "measured_before_N": before["force_mean_N"],
        "measured_at_switch_N": first.measured_force_N,
        "switch_label_valid": switch["label_valid"],
        "switch_action_label_valid": switch["action_label_valid"],
        "switch_previous_successful_tick": switch["prev_successful_tick_id"],
        "switch_history_rows": o.window_count,
        "switch_history_first_timestamp_ns": int(o.timestamps_ns.min()),
        "switch_latest_arrival_ns": int(o.arrival_timestamps_ns.max()),
        "switch_state": o.state.tolist(),
        "matched_ticks": len(selected),
        "excluded_ticks": dict(excluded),
        "otherwise_verified_general_label_masked": sum(t.speed_deg_s is None for t in selected),
        "last_time_s": (selected[-1].anchor_ns - time0) / 1e9,
        "raw_vs_ip_force_max_diff_N": float(max(raw_force_differences)),
        "encoder_raw_minus_ip_latest_sequence_range": [
            min(raw_sequence_differences),
            max(raw_sequence_differences),
        ],
        "all_sensor_arrivals_at_or_before_anchor": True,
        "all_prior_speed_labels_match_previous_successful_tick": True,
    }
    return evidence, selected


def average(x):
    """Return a JSON-serializable mean."""
    return float(np.mean(x))


def stride_stats(ip, estimated, mask):
    """Compare policy proposals to verified submitted I-P speeds in one interval."""
    if not mask.any():
        return {"n": 0}
    u = ip[mask]
    p = estimated[mask]
    d = p - u
    return {
        "n": int(mask.sum()),
        "ip_mean": average(u),
        "policy_mean": average(p),
        "ip_fastest_open": float(min(0, u.min())),
        "policy_fastest_open": float(min(0, p.min())),
        "bias_policy_minus_ip": average(d),
        "mae": average(abs(d)),
        "policy_open_when_ip_nonopening": int(((p < 0) & (u >= 0)).sum()),
        "ip_nonopening": int((u >= 0).sum()),
    }


def _predict(ticks, policy):
    model, norm, scale, adapt = policy
    obs = [adapt(t.observation) for t in ticks]
    proposals = []
    with torch.inference_mode():
        for i in range(0, len(obs), 128):
            a = model(collate(obs[i : i + 128], norm, "cpu")).tolist()
            proposals.extend(scale.denormalize(v) for v in a)
    return np.asarray(proposals)


def compare(meta, ticks, classified):
    """Summarize the switch, first second, reversal, band entry and final steady time."""
    ts = np.array([(t.anchor_ns - meta["switch_anchor_ns"]) / 1e9 for t in ticks])
    ip = np.array([t.submitted_speed_deg_s for t in ticks])
    heat = np.array([t.measured_force_N for t in ticks])
    target = meta["target_N"]
    report = {"evidence": meta}
    in_band = abs(heat - target) <= 0.1
    first_band = int(np.flatnonzero(in_band)[0])
    first20 = int(np.flatnonzero(abs(heat - target) <= 0.2)[0])
    i_min = int(np.argmin(np.where(ts < 1, ip, np.inf)))
    i_brake = next(i for i in range(i_min + 1, len(ip)) if ip[i] > ip[i - 1])
    i_stop = next((i for i in range(i_min + 1, len(ip)) if ip[i] >= 0), None)
    events = {f"nearest_{offset:g}s": int(np.argmin(abs(ts - offset))) for offset in (0.0, 0.2, 0.5, 1.0)}
    events.update(
        first_ip_braking_after_peak_open=i_brake, first_ip_nonopening=i_stop, first_band_0p10=first_band
    )
    report["alignment"] = {
        "first_entry_0p10_s": float(ts[first_band]),
        "first_entry_0p20_s": float(ts[first20]),
        "first_1s_samples": int((ts < 1).sum()),
        "fastest_IP_open_time_first_1s": float(ts[i_min]),
    }
    regions = {
        "first_second": ts < 1,
        "first_second_after_0p10_entry": (ts >= ts[first_band]) & (ts < ts[first_band] + 1),
        "after_first_0p10_entry": ts >= ts[first_band],
        "last_second": ts > ts[-1] - 1,
    }
    predictions = {}
    for name, policy in classified.items():
        proposals = _predict(ticks, policy)
        report.setdefault("policies", {})[name] = {
            k: stride_stats(ip, proposals, mask) for k, mask in regions.items()
        }
        predictions[name] = proposals
    report["samples"] = {
        k: {
            "tick": ticks[i].tick_id,
            "elapsed_s": float(ts[i]),
            "measured_N": float(heat[i]),
            "ip": float(ip[i]),
            "policy": {n: float(p[i]) for n, p in predictions.items()},
        }
        for k, i in events.items()
        if i is not None
    }
    return report


def _rise(folder, change, classified):
    meta, ticks = load_holdout(folder, change)
    ticks = [t for t in ticks if t.anchor_ns - meta["switch_anchor_ns"] < 10**9]
    ip = np.array([t.submitted_speed_deg_s for t in ticks])
    out = {
        "evidence": meta,
        "ip_first_deg_s": float(ip[0]),
        "first_second_samples": len(ticks),
        "ip_mean_deg_s": average(ip),
        "policies": {},
    }
    for name, policy in classified.items():
        pred = _predict(ticks, policy)
        out["policies"][name] = {
            "first_deg_s": float(pred[0]),
            "first_second_mean_deg_s": average(pred),
            "bias_policy_minus_ip": average(pred - ip),
            "mae": average(abs(pred - ip)),
            "policy_open_when_ip_closing": int(((pred < 0) & (ip > 0)).sum()),
            "ip_closing": int((ip > 0).sum()),
        }
    return out


def main():
    """Verify all available artifacts and write the run-level report."""
    torch.set_num_threads(2)
    training = read_json(BASE / "data_report.json")
    train_uids = sorted({uid for e in training["episodes"] for uid in e["run_uids"]})
    rel_training = read_json(RELATIVE / "bc_training.json")
    assert train_uids == sorted({uid for group in rel_training["run_uids"] for uid in group})
    replay_uid = read_json(REPLAY.parent.parent / "stream/manifest.json")["run_uid"]
    replay_hash = digest(REPLAY)
    baseline_hashes = {k: digest(MODELS[k][0]) for k in ("abs_bc", "rel_bc")}
    assert baseline_hashes["rel_bc"] == rel_training["bc_sha256"]
    cfg = RLConfig.load(BASE / "config.json")
    policies = {}
    catalog = {}
    bc_normalizations = {k: load_policy(MODELS[k][0], "cpu")[1] for k in ("abs_bc", "rel_bc")}
    for name, (path, is_relative, train_report) in MODELS.items():
        if not path.is_file():
            catalog[name] = {"unavailable": True, "path": str(path.relative_to(REPO))}
            continue
        model, norm, scale, contract = load_policy(path, "cpu")
        expected_schema = (
            "experimental_relative_force_native_v1" if is_relative else "force_rl_native_history_v1"
        )
        assert contract["schema"] == expected_schema and scale == cfg.action
        assert norm == bc_normalizations["rel_bc" if is_relative else "abs_bc"]
        if is_relative:
            assert norm.state_mean[0] == 0 and norm.state_scale[0] == 1
        else:
            assert contract["observation"] == asdict(cfg.observation)
        catalog[name] = {
            "path": str(path.relative_to(REPO)),
            "sha256": digest(path),
            "schema": contract["schema"],
            "action": asdict(scale),
        }
        if train_report:
            train = read_json(train_report)
            last = train["checks"][-1]
            assert (
                train["status"] == "complete"
                and last["actor_updates"] == 12000
                and last["critic_updates"] == 15000
            )
            assert (
                train["bc_sha256"] == baseline_hashes["rel_bc" if is_relative else "abs_bc"]
                and train["replay_sha256"] == replay_hash
            )
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            assert (
                checkpoint["updates"] == last["critic_updates"]
                and checkpoint["actor_updates"] == last["actor_updates"]
            )
            assert checkpoint["sac_config"] == train["sac"]
            if name == "abs_cql5":
                ref = read_json(EXPERIMENT / "ablation/cql5.json")
                peer = read_json(EXPERIMENT / "fresh_bc/report.json")
                for key in (
                    "bc_sha256",
                    "replay_sha256",
                    "train_rows",
                    "tail_rows",
                    "purge_ticks",
                    "action",
                    "sac",
                ):
                    assert train[key] == ref[key]
                assert train["sac"] == {**peer["sac"], "conservative_weight": 5.0}
                assert train["variant"] == "cql5" and train["production_update"]
                catalog[name]["comparison_to_original"] = train["comparison_to_original"]
            catalog[name].update(
                critic_updates=last["critic_updates"],
                actor_updates=last["actor_updates"],
                cql_weight=train["sac"]["conservative_weight"],
                whiten_actor=train["sac"]["whiten_actor"],
                train_report=str(train_report.relative_to(REPO)),
            )
            del checkpoint
        policies[name] = (model, norm, scale, relative if is_relative else (lambda o: o))
    result = {
        "method": "Deterministic teacher-forced policies. Same causal 0.4s Raw and actually submitted previous I-P command for every model. All signed speeds are deg/s with closing positive. Recorded speed is close_sign*(q_sent-q_prev_sent)/dt compared to u_label. No warmup restart at a target change. Model inputs use the exact feature adapter used to train that checkpoint; inference denormalizes a=u/M. New I-P data enter evaluation only. Outcomes describe I-P and do not simulate learned-policy force.",
        "definitions": "Attribution reference is the applied parameters event, not UI/host command time. Primary band is measured target ±0.10 N; also report first entry of the existing ±0.20 N reward band. First second is 0<=t<1. Last second ends at the last verified FORCE_TRACK action. Samples at requested offsets use nearest actual anchor. 'Braking' is first signed speed increase after the most negative I-P speed in the first second. First nonopening uses I-P speed >=0. Generic label_valid=False at each switch is retained only for diagnostic comparison, independently verified by the action mask and q/dt receipt.",
        "bc_train_run_uids": train_uids,
        "sac_replay_run_uid": replay_uid,
        "sac_replay_sha256": replay_hash,
        "policies": catalog,
        "runs": [],
    }
    seen = set(train_uids) | {replay_uid}
    for folder in FOLDERS:
        meta, ticks = load_holdout(folder)
        assert meta["run_uid"] not in seen
        seen.add(meta["run_uid"])
        result["runs"].append(compare(meta, ticks, policies))
    result["rising_steps_same_second_session"] = [
        _rise(FOLDERS[1], change, policies) for change in ((3.0, 7.0), (7.0, 10.0))
    ]
    result["train_eval_run_uid_overlap"] = []
    path = OUT / "report.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf8")
    tmp.replace(path)
    print("Verified", path, flush=True)


if __name__ == "__main__":
    main()
