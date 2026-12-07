"""Audit one completed hardware run read-only. The report is written outside the run."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from lerobot.datasets.sensor_window import SensorStreamReader
from lerobot.force_rl.learner import SACLearner, load_policy


FOLDER = Path(__file__).resolve().parent
RUN = FOLDER.parents[2] / "outputs/force_teacher_tuning/fee05055e43b4c59a5446a8b2385fc84/run"


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run():
    result = read_json(RUN / "result.json")
    manifest = read_json(RUN / "stream/manifest.json")
    if not manifest.get("closed_ns") or not manifest.get("files"):
        raise RuntimeError("The control stream has not been sealed.")
    meta, config = manifest["metadata"], result["config"]
    issues = []
    report = {"run": str(RUN), "run_uid": manifest["run_uid"], "trace_complete": manifest["complete"],
              "terminal_state": manifest["terminal_state"], "errors": result["errors"], "issues": issues}

    def check(condition, message):
        if not condition:
            issues.append(message)

    def section(name, func):
        try:
            report[name] = func()
        except Exception as exc:
            issues.append(f"{name}: {type(exc).__name__}: {exc}")

    check(not result["errors"] and manifest["complete"], "Run did not finish cleanly.")
    joints = config["runtime"]["joint_names"]
    specs = [s["name"] for s in config["b601"]["joint_specs"]]
    report["hardware"] = {"backend": config["backend"], "dry_run": config["dry_run"], "joint_names": joints,
                          "joint_specs": specs, "object_id": config["runtime"]["object_id"],
                          "leader_backend": config["leader_backend"]}
    check(config["backend"] == "b601" and not config["dry_run"] and config["allow_motion"]
          and joints == specs == ["gripper"] and config["leader_backend"] is None,
          "Single-gripper physical B601 profile mismatch.")

    stages, sources, policies, failures, per_target = (Counter() for _ in range(5))
    stage_models = {}
    shadow_bc = 0
    evaluation_versions = Counter()
    evaluation_segments = {}
    wire = {}
    examples = {}
    first_weights = last_weights = None
    files = {}
    for name in ("control.jsonl", "raw_force.jsonl"):
        evidence = manifest["files"][name]
        sha = hashlib.sha256()
        rows = size = foreign = gaps = 0
        prev = None
        with (RUN / "stream" / name).open("rb") as data:
            for encoded in data:
                sha.update(encoded)
                rows += 1
                size += len(encoded)
                row = json.loads(encoded)
                foreign += row["run_uid"] != report["run_uid"]
                seq = row["tick_id" if name == "control.jsonl" else "sequence"]
                gaps += prev is not None and seq != prev + 1
                prev = seq
                if name != "control.jsonl":
                    continue
                stage = row.get("rl", {}).get("stage")
                stages[stage or "none"] += 1
                if row.get("failure_reason"):
                    failures[row["failure_reason"]] += 1
                if row["send_status"] != "submitted":
                    continue
                source = row.get("gripper_action_source")
                model = (row.get("rl_prediction") or {}).get("model", "")
                sources[source or "none"] += 1
                family = model.partition(":")[0]
                if stage == "shadow" and family == "bc" and source == "teacher":
                    shadow_bc += 1
                    examples.setdefault("shadow", [row["tick_id"], source, model, row["u_label_deg_s"]])
                if source != "force_rl" or not model:
                    continue
                check(row.get("candidate_source") == model and
                      row.get("action_sources", {}).get("gripper.pos") == "force_rl",
                      f"Wire action provenance differs at tick {seq}.")
                stage_models.setdefault(stage, Counter())[family] += 1
                policies[model] += 1
                examples.setdefault(family, [seq, source, model, row["u_label_deg_s"]])
                wire[row["send_start_ns"]] = (row["rl_prediction"]["speed_deg_s"], row["u_label_deg_s"])
                if family == "sac" and stage == "train":
                    per_target[str(row["force_target_effective_N"])] += 1
                    if first_weights is None:
                        first_weights = model
                    last_weights = model
                if stage == "evaluate_sac":
                    evaluation_versions[model] += 1
                    key = (model, row["rl"]["evaluation_index"], row["force_target_effective_N"])
                    evaluation_segments.setdefault(key, []).append(row["force_mean_N"])
        actual = {"rows": rows, "size_bytes": size, "sha256": sha.hexdigest()}
        match = all(actual[key] == evidence.get(key) for key in actual)
        files[name] = dict(**actual, matches_manifest=match, foreign_run_rows=foreign, sequence_breaks=gaps)
        check(match and not foreign and not gaps, f"{name} integrity or continuity mismatch.")
    report.update(files=files, stage_rows=stages, submitted_sources=sources, submitted_models_by_stage=stage_models,
                  unique_wire_policy_versions=len(policies), shadow_bc_with_ip_submission=shadow_bc,
                  first_trained_version_on_wire=first_weights, last_trained_version_on_wire=last_weights,
                  sac_training_submits_by_target=per_target, examples_tick_source_model_submitted_speed=examples,
                  stop_reasons=failures)
    check(shadow_bc > 0 and bool(first_weights) and bool(stage_models.get("bc", {}).get("bc")),
          "BC Shadow, BC takeover, or trained SAC submissions were absent.")
    finish = meta["rl_final"]
    saved = finish["rl"].get("saved") or {}

    def evaluated_policy():
        path = FOLDER / "evaluated_policy.pt"
        note = read_json(FOLDER / "evaluated_policy.json")
        frozen, _, _, contract = load_policy(path, "cpu")
        final, _, _, _ = load_policy(RUN / "rl/deployment.pt", "cpu")
        weights_equal = all(torch.equal(v, final.state_dict()[k]) for k, v in frozen.state_dict().items())
        version = f"sac:{contract['sac_updates']}"
        sha = digest(path)
        matched = (note["sha256"] == sha and note["run_uid"] == report["run_uid"]
                   and note["policy_version"] == version and version in evaluation_versions)
        check(matched, "Frozen snapshot hash or version differs from the evaluation trace.")
        segments = [{"index": index, "target_N": target, "version": model, "ticks": len(values),
                     "mean_last_25_ticks_N": round(sum(values[-25:]) / min(25, len(values)), 5)}
                    for (model, index, target), values in evaluation_segments.items()]
        return {"file": path.name, "version": version, "sha256": sha, "updates": contract["sac_updates"],
                "actor_updates": contract["sac_actor_updates"], "matches_logged_evaluation": matched,
                "submitted_versions": evaluation_versions, "observed_segments": segments,
                "same_weights_as_final_deployment": weights_equal}

    def checkpoint():
        path = RUN / "rl/last.pt"
        portable = RUN / "rl/deployment.pt"
        sac, replay, contract, progress = SACLearner.load(path, device="cpu")
        actor, norm, scale, deploy_contract = load_policy(portable, "cpu")
        bc, _, _, _ = load_policy(RUN / "rl/bc.pt", "cpu")
        same_actor = all(torch.equal(v, actor.state_dict()[k]) for k, v in sac.actor.state_dict().items())
        mean_delta = (sac.actor.mean.weight.detach().double() - bc.mean.weight.detach().double()).norm().item()
        matched = unavailable = mismatch = 0
        for transition in replay._rows:
            pair = wire.get(transition.action_ns)
            if pair is None:
                unavailable += 1
                continue
            matched += 1
            mismatch += (abs(sac.action_scale.denormalize(transition.action) - pair[0]) > 1e-4
                         or transition.submitted_speed_deg_s is None
                         or abs(transition.submitted_speed_deg_s - pair[1]) > 1e-4)
        versions = sorted((RUN / "rl").glob("actor_*.pt"))
        snapshot = None
        if versions:
            snap, _, _, c = load_policy(versions[-1], "cpu")
            snapshot = {"file": versions[-1].name, "actor_updates": c.get("sac_actor_updates"),
                        "critic_updates": c.get("sac_updates"), "sha256": digest(versions[-1])}
        counts_match = ((sac.updates, sac.actor_updates) == (saved.get("updates"), saved.get("actor_updates"))
                        == (deploy_contract.get("sac_updates"), deploy_contract.get("sac_actor_updates")))
        check(same_actor and norm == sac.normalization and scale == sac.action_scale and counts_match
              and mean_delta > 0 and sac.actor_updates > 0 and len(replay) > 0 and not mismatch,
              "Checkpoint, deployment weights, update counts, or Replay evidence mismatch.")
        check(matched + unavailable == len(replay) and matched > 0, "No submitted replay transitions verified.")
        return {"updates": sac.updates, "actor_updates": sac.actor_updates, "replay_rows": len(replay),
                "replay_object_counts": replay.object_counts, "replay_matched_to_wire": matched,
                "replay_without_matching_submission": unavailable, "replay_value_mismatches": mismatch,
                "bc_mean_weight_change_l2": mean_delta, "relative_force_rate": norm.relative_force_rate,
                "full_and_deployment_actor_identical": same_actor, "saved_receipt_counts_match": counts_match,
                "last_sha256": digest(path), "deployment_sha256": digest(portable),
                "bc_sha256": digest(RUN / "rl/bc.pt"), "last_published_snapshot": snapshot,
                "contact_s": progress.get("contact_s"), "pending_update_batches": progress.get("pending_update_batches")}

    def sidecar():
        state = meta["rl_sidecar"]
        uid = state["episode_uid"]
        root = RUN / "rl/evidence"
        transaction = read_json(root / "meta/sensor_transactions" / f"{uid}.json")
        reader = SensorStreamReader(root, episode_uid=uid, verify="full", cache_mb=0)
        frames = len(reader.read_sync())
        committed = transaction["state"] == "COMMITTED"
        check(state["state"] == "saved" and committed and frames == state["frame_count"] > 0,
              "Sidecar did not commit all reported frames.")
        return {"state": state["state"], "transaction": transaction["state"], "episode_uid": uid,
                "verified_sync_frames": frames, "end_reason": state["end_reason"], "verification": "full"}

    def shutdown():
        evidence = result["shutdown_evidence"]
        disposition = evidence.get("fault_disposition") or {}
        joints = disposition.get("per_joint_results") or []
        feedback = next((j.get("feedback") for j in joints if j.get("name") == "gripper"), None) or {}
        rx = feedback.get("rx_context") or {}
        checked = (evidence == meta.get("shutdown_evidence") and evidence.get("transport_closed") is True
                   and disposition.get("disabled_feedback_observed") is True and feedback.get("status_code") == 0)
        check(checked, "Hardware shutdown lacks a matching closed transport and disabled feedback receipt.")
        return {"transport_closed": evidence.get("transport_closed"), "reason": disposition.get("reason"),
                "action": disposition.get("action"), "status": disposition.get("status"),
                "disabled_feedback_observed": disposition.get("disabled_feedback_observed"),
                "drive_status_code": feedback.get("status_code"), "feedback_source": rx.get("source"),
                "receive_timestamp_ns": feedback.get("receive_timestamp_ns"), "feedback_time_source": feedback.get("time_source"),
                "result_matches_manifest": evidence == meta.get("shutdown_evidence")}

    for name, function in (("shutdown", shutdown), ("checkpoints", checkpoint), ("sidecar", sidecar),
                           ("evaluated_policy", evaluated_policy)):
        section(name, function)
    report["verified"] = not issues
    return report


if __name__ == "__main__":
    audit = run()
    target = FOLDER / "verified_run.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(target)
    print(f"{target}: verified={audit['verified']}; issues={audit['issues']}")
