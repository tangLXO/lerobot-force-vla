"""Read historical JSONL and calculate the force-RL command/reward audit."""
import hashlib
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path.cwd()
BASE = ROOT / "outputs/force_rl"
OUT = BASE / "historical_review_20261203"
CONTROL_FILE = "control.jsonl"
SUBMITTED = "submitted"
INTEGER_TOLERANCE = 1e-6
MISSING = float("nan")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def quantiles(values):
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if not len(clean):
        return None
    return {key: float(val) for key, val in zip(("min", "p05", "p50", "p95", "p99", "max"), np.percentile(clean, [0, 5, 50, 95, 99, 100]))}


def difference(a, b, scale=1):
    return scale * (a - b) if finite(a) and finite(b) else MISSING


def add_bool(counts, key, condition):
    if condition:
        counts[key] += 1


def append(mapping, key, value):
    if finite(value):
        mapping[key].append(value)


def save_result(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_manifests():
    tuning = ROOT / "outputs/force_teacher_tuning"
    return sorted({
        p
        for p in [*BASE.glob("**/run/stream/manifest.json"), *tuning.glob("*/run/stream/manifest.json")]
        if "frozen" not in p.parts
        and "SYNTHETIC" not in str(p)
        and (p.parent / CONTROL_FILE).is_file()
        and (metadata := read_json(p).get("metadata", {})).get("backend") == "b601"
        and metadata.get("rl_config")
    })


def label_for(path):
    relative = path.relative_to(ROOT)
    if relative.parts[1] == "force_teacher_tuning":
        return f"tune/{relative.parts[2][:8]}"
    return "/".join(part[:8] if len(part) == 32 else part for part in relative.parts[2:-3])


def process_manifest(path):
    j = read_json(path)
    meta = j["metadata"]
    cfg = meta["rl_config"]
    final = meta.get("rl_final") or {}
    settings = meta.get("config") or {}
    safety = settings.get("safety") or settings.get("safety_config") or {}
    stage_counts = defaultdict(Counter)
    stage_stats = defaultdict(lambda: defaultdict(list))
    clip_flags = defaultdict(Counter)
    source_by_stage = defaultdict(Counter)
    model_by_stage = defaultdict(Counter)
    send_by_stage = defaultdict(Counter)
    reasons = Counter()
    updates = defaultdict(list)
    selected = []
    dts_all = []
    first_anchor = last_anchor = None
    previous = {}
    control_hash = hashlib.sha256()
    phase_seconds = defaultdict(float)
    reward_terms = defaultdict(Counter)
    target_count = defaultdict(Counter)
    target_stats = defaultdict(lambda: defaultdict(list))
    startup_context = Counter()
    clip_examples = []
    with (path.parent / CONTROL_FILE).open("rb") as raw:
        for line in raw:
            control_hash.update(line)
            row = json.loads(line)
            rl = row.get("rl") or {}
            pred = row.get("rl_prediction") or {}
            learner = rl.get("learner") or {}
            stage = rl.get("stage") or "before_rl_or_missing"
            c = stage_counts[stage]
            s = stage_stats[stage]
            c["rows"] += 1
            anchor = row.get("decision_anchor_ns")
            if finite(anchor):
                first_anchor = anchor if first_anchor is None else min(first_anchor, anchor)
                last_anchor = anchor if last_anchor is None else max(last_anchor, anchor)
            dt = row.get("dt_control_s")
            if finite(dt):
                phase_seconds[stage] += dt
                if rl:
                    dts_all.append(dt)
            source = row.get("gripper_action_source") or row.get("candidate_source") or "unlabeled"
            sent = row.get("send_status") == SUBMITTED
            is_rl = source == "force_rl"
            clip = row.get("clip_flags") or []
            send_by_stage[stage][str(row.get("send_status"))] += 1
            add_bool(c, "deadline_miss", row.get("deadline_miss") is True)
            add_bool(c, "soft_deadline_miss", row.get("soft_deadline_miss") is True)
            if row.get("failure_reason"):
                reasons[row["failure_reason"]] += 1
            if row.get("rl_safety_rejection"):
                c["safety_rejection"] += 1
            append(updates, "critic", learner.get("updates"))
            append(updates, "actor", learner.get("actor_updates"))
            append(updates, "replay", learner.get("replay_size"))
            append(updates, "pending", learner.get("pending_update_batches"))
            if pred:
                c["predictions"] += 1
                append(s, "inference_ms", (pred.get("inference_ns") or 0) / 1e6)
            if sent:
                c["all_submissions"] += 1
                source_by_stage[stage][source] += 1
                if pred:
                    c["submissions_with_prediction"] += 1
            if stage in ("train", "critic_warmup", "bc", "evaluate_sac", "evaluate_bc", "deploy") and not is_rl and sent:
                key = f"{stage}/{source}/{row.get('phase_before')}/{row.get('tracking_tag')}"
                startup_context[key] += 1
            if is_rl:
                c["rl_candidates"] += 1
                sign = row.get("close_sign", 1)
                speed = pred.get("speed_deg_s", row.get("u_raw_deg_s"))
                prev = row.get("q_prev_sent_deg")
                candidate = row.get("q_candidate_deg")
                safe = row.get("q_after_safety_deg")
                committed = row.get("q_sent_deg")
                requested_delta = difference(candidate, prev, sign)
                bounded_delta = difference(safe, prev, sign)
                sent_delta = difference(committed, prev, sign)
                candidate_target = row.get("force_target_effective_N")
                add_bool(c, "safety_flags", clip)
                add_bool(c, "safety_override", row.get("safety_override"))
                clip_flags[stage].update(clip)
                if finite(speed):
                    append(s, "proposal_speed_signed_deg_s", speed)
                    append(s, "abs_proposal_speed_deg_s", abs(speed))
                    action = cfg.get("action", {})
                    cap = action.get("policy_limit_deg_s")
                    if not cap:
                        cap = action.get("closing_deg_s" if speed >= 0 else "opening_deg_s")
                    if cap:
                        add_bool(c, "near_policy_envelope_95pct", abs(speed) >= 0.95 * cap)
                        add_bool(c, "near_policy_envelope_99pct", abs(speed) >= 0.99 * cap)
                    if finite(candidate_target) and stage in ("train", "critic_warmup"):
                        target_count[stage][str(candidate_target)] += 1
                        append(target_stats[stage], str(candidate_target), speed)
                if finite(requested_delta) and finite(speed) and finite(dt):
                    add_bool(c, "integration_check_rows", True)
                    add_bool(c, "candidate_mismatch_gt_1e_minus_6_deg", abs(requested_delta - speed * dt) > INTEGER_TOLERANCE)
                if finite(requested_delta) and finite(bounded_delta):
                    safety_diff = bounded_delta - requested_delta
                    append(s, "abs_safety_change_deg", abs(safety_diff))
                    add_bool(c, "has_safety_position", True)
                    add_bool(c, "safety_position_changed_gt_1e_minus_6_deg", abs(safety_diff) > INTEGER_TOLERANCE)
                    add_bool(c, "safety_changed_direction", requested_delta * bounded_delta < -1e-12)
                    if abs(safety_diff) > INTEGER_TOLERANCE and len(clip_examples) < 12:
                        clip_examples.append({"tick": row.get("tick_id"), "stage": stage, "flags": clip,
                                              "proposal_delta_deg": requested_delta, "safety_delta_deg": bounded_delta})
                add_bool(c, "nonzero_legacy_i", abs(row.get("delta_i_deg") or 0) > INTEGER_TOLERANCE)
                add_bool(c, "nonzero_legacy_p", abs(row.get("delta_p_deg") or 0) > INTEGER_TOLERANCE)
                add_bool(c, "nonzero_contact", abs(row.get("delta_contact_deg") or 0) > INTEGER_TOLERANCE)
                add_bool(c, "nonzero_setpoint", abs(row.get("delta_setpoint_deg") or 0) > INTEGER_TOLERANCE)
                if sent:
                    c["rl_submissions"] += 1
                    model_by_stage[stage][row.get("candidate_source") or pred.get("model") or "unlabeled"] += 1
                    append(s, "abs_proposed_delta_deg", abs(requested_delta))
                    append(s, "abs_sent_delta_deg", abs(sent_delta))
                    append(s, "abs_labeled_speed_deg_s", abs(row.get("u_label_deg_s") if finite(row.get("u_label_deg_s")) else MISSING))
                    append(s, "abs_owner_change_deg", abs(difference(committed, safe)))
                    delta_force = difference(row.get("force_mean_N"), previous.get("force"))
                    delta_q = difference(row.get("q_measured_deg"), previous.get("q"), sign)
                    if previous.get("was_rl_sent") and finite(delta_force) and finite(delta_q):
                        add_bool(c, "adjacent_rl_feedback_rows", True)
                        add_bool(c, "zero_measured_angle_change", abs(delta_q) < INTEGER_TOLERANCE)
                        add_bool(c, "zero_force_mean_change", abs(delta_force) < INTEGER_TOLERANCE)
                        append(s, "abs_next_measured_delta_deg", abs(delta_q))
                        append(s, "abs_next_force_mean_change_N", abs(delta_force))
                    if finite(committed) and finite(safe):
                        add_bool(c, "both_safe_and_sent", True)
                        add_bool(c, "owner_position_changed_gt_1e_minus_6_deg", abs(committed-safe) > INTEGER_TOLERANCE)
                        add_bool(c, "owner_position_changed_gt_0p01_deg", abs(committed-safe) > 0.01)
                        add_bool(c, "owner_position_changed_gt_0p1_deg", abs(committed-safe) > 0.1)
                    if finite(requested_delta) and finite(sent_delta):
                        add_bool(c, "zero_position_change", abs(sent_delta) < INTEGER_TOLERANCE)
                        add_bool(c, "request_nonzero_but_sent_zero", abs(requested_delta) > INTEGER_TOLERANCE and abs(sent_delta) < INTEGER_TOLERANCE)
                        add_bool(c, "requested_to_sent_direction_reversal", requested_delta * sent_delta < -1e-12)
                        append(s, "abs_requested_to_sent_delta_deg", abs(requested_delta - sent_delta))
                        if abs(requested_delta) > 0.01:
                            append(s, "sent_to_proposed_abs_ratio_request_gt_0p01", abs(sent_delta) / abs(requested_delta))
                    if finite(speed) and finite(row.get("u_label_deg_s")):
                        add_bool(c, "proposal_label_sign_reversal", speed * row["u_label_deg_s"] < -1e-12)
            for reward in row.get("rl_reward") or []:
                if not isinstance(reward, dict):
                    continue
                c["reward_records"] += 1
                add_bool(c, "reward_terminated", reward.get("terminated"))
                add_bool(c, "reward_truncated", reward.get("truncated"))
                val = reward.get("reward")
                append(s, "reward", val)
                terms = reward.get("terms") or {}
                for k,v in terms.items():
                    if finite(v):
                        reward_terms[stage][k] += v
                add_bool(c, "reward_term_rows", finite(terms.get("raw")) and finite(terms.get("clipped")))
                add_bool(c, "reward_clipped", finite(terms.get("raw")) and finite(terms.get("clipped")) and abs(terms["raw"]-terms["clipped"]) > 1e-9)
                append(s, "reward_interval_ms", difference(reward.get("end_ns"), reward.get("start_ns"), 1e-6))
                if is_rl and sent and len(selected) < 8:
                    selected.append({"tick": row.get("tick_id"), "reward": reward})
            previous = {"q": row.get("q_measured_deg"), "force": row.get("force_mean_N"), "was_rl_sent": is_rl and sent}
    expected = j["files"][CONTROL_FILE]
    observed_rows = sum(c["rows"] for c in stage_counts.values())
    digest = control_hash.hexdigest()
    if observed_rows != expected["rows"] or digest != expected["sha256"]:
        raise ValueError(f"Manifest mismatch for {path}, {observed_rows}, {digest}")
    result_path = path.parent.parent / "result.json"
    observations = {"min_max": {k: [int(min(vals)), int(max(vals))] for k, vals in updates.items() if vals}}
    stage_summary = {
        stage: {"counts": counts, "quantiles": {k: quantiles(v) for k,v in stage_stats[stage].items()},
                "clip_flags": clip_flags[stage], "submitted_sources": source_by_stage[stage],
                "submitted_rl_models": model_by_stage[stage], "send_statuses": send_by_stage[stage],
                "control_dt_sum_s": phase_seconds[stage], "reward_term_sums": reward_terms[stage],
                "target_candidate_rows": target_count[stage],
                "proposal_deg_s_by_target": {k: quantiles(v) for k,v in target_stats[stage].items()}}
        for stage, counts in stage_counts.items()
    }
    evidence = read_json(result_path) if result_path.exists() else {}
    final_learner = (final.get("rl") or {}).get("learner") or {}
    saved = (final.get("rl") or {}).get("saved") or {}
    shutdown = (evidence.get("shutdown_evidence") or {}).get("fault_disposition") or {}
    return {
        "label": label_for(path), "manifest": path.relative_to(ROOT).as_posix(), "run_uid": j.get("run_uid"),
        "complete": j.get("complete"), "manifest_failure": j.get("failure_reason"), "control_verified": True,
        "control_rows": observed_rows, "control_sha256": digest, "force_raw_manifest": j["files"].get("raw_force.jsonl"),
        "anchor_span_s": difference(last_anchor, first_anchor, 1e-9) if first_anchor is not None else None,
        "observed_rl_tick_dt_s": quantiles(dts_all), "stage": stage_summary,
        "source_with_non_rl_submissions_during_rl_stages": startup_context,
        "failure_rows": reasons, "progress_observed": observations,
        "final_contact_s": (final.get("rl") or {}).get("contact_s"),
        "final_live_counts": {k: final_learner.get(k) for k in ("updates", "actor_updates", "replay_size", "pending_update_batches")},
        "saved_counts": {k: saved.get(k) for k in ("updates", "actor_updates")},
        "result_errors": evidence.get("errors"), "shutdown_feedback": shutdown.get("disabled_feedback_observed"),
        "shutdown_transport_closed": (evidence.get("shutdown_evidence") or {}).get("transport_closed"),
        "examples": {"safety_changes": clip_examples, "reward_rows": selected[:2]},
        "safety": safety, "rl_config": cfg,
    }


def code_audit():
    snapshot = BASE / "offline_freeze_20261110_01/frozen/source_snapshot.zip"
    paths = list((ROOT / "src/lerobot/force_rl").glob("*.py")) + [
        ROOT / "src/lerobot/force_control" / name for name in ("runtime.py", "safety.py", "teacher.py", "config.py")
    ]
    result = []
    with ZipFile(snapshot) as z:
        for source in paths:
            filename = source.relative_to(ROOT).as_posix()
            old = z.read(filename)
            new = source.read_bytes()
            result.append({"file": filename, "frozen_sha256": hashlib.sha256(old).hexdigest(),
                           "current_sha256": hashlib.sha256(new).hexdigest(), "byte_identical": old == new,
                           "line_normalized_equal": old.replace(b"\r\n", b"\n") == new.replace(b"\r\n", b"\n")})
    return result


if __name__ == "__main__":
    manifests = select_manifests()
    with ProcessPoolExecutor(max_workers=3) as executor:
        results = []
        for run in executor.map(process_manifest, manifests):
            print(f'{run["label"]}: {run["control_rows"]} ticks', flush=True)
            results.append(run)
    assert len({run["run_uid"] for run in results}) == len(results)
    save_result(OUT / "trace_audit.json", {"runs": results, "frozen_source_diff": code_audit()})

