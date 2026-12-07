"""Episode-local training views and real-input acceptance for the Stage 8 collection workflow."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.force_control.async_plan import Attempt, Observation
from lerobot.force_student.pilot_data import load_pilot_data, sha256_file
from lerobot.force_student.portable_feedback import FORCE_DEFINITION, PORTABLE_VERSION

from ..stage7.collection import outside_dataset
from ..stage7.collection_plan import read, require
from ..stage7.collection_qc import capture
from .adapters import JOINTS, AdapterObservation
from .collection import ROOT, write


def export(root, uid, role, out, trial_id, *, verified=None, companion_path=None):
    """One scalar/array index and original video refs; no video transcoding or source annotation edits."""
    root = root.resolve()
    outside_dataset(out)
    require(
        not out.resolve().is_relative_to(root) and role in {"train", "development", "sealed"},
        "invalid view location or role",
    )
    info, frames, rows, _, run, _ = verified or capture(root, uid)
    manifest = read(root / f"meta/teacher_episodes/{uid}.json")
    out.mkdir(parents=True, exist_ok=True)
    existing = out / "view.json"
    if existing.exists():
        prev = read(existing)
        require(
            prev.get("episode_uid") == uid and prev.get("role") == role and prev.get("trial_id") == trial_id,
            "output already identifies another trial/role",
        )
    elif (out / "frames.parquet").exists():
        raise ValueError("existing frames without matching view provenance")
    records = []
    for f, r in zip(frames, rows, strict=True):
        leader_stamp = (r.get("arm_intent_metadata") or {}).get("leader_response_completed_ns")
        leader = (r.get("arm_intent") or {}).get("gripper.pos")
        has_intent = (
            leader is not None
            and isinstance(leader_stamp, int)
            and leader_stamp <= f["decision_anchor_ns"]
            and np.isfinite(leader)
        )
        valid_delta = (
            r["gripper_action_source"] == "teacher"
            and r["label_valid"]
            and r["action_label_valid"]
            and r["send_status"] == "submitted"
            and not r["safety_override"]
            and r["prev_successful_tick_id"] == r["tick_id"] - 1
        )
        records.append(
            {
                "frame_index": f["frame_index"],
                "control_tick_id": r["tick_id"],
                "source_ns": f["decision_anchor_ns"],
                "state_deg": f["state_deg"],
                "submitted_deg": f["action_deg"],
                "current_tactile_N": f["tactile_N"],
                "gripper_source": r["gripper_action_source"],
                "phase": r["feedback_stage"],
                "human_gripper_intent_deg": float(leader) if has_intent else None,
                "human_gripper_source_ns": leader_stamp if has_intent else None,
                "follow_label_valid": bool(
                    has_intent
                    and r["gripper_action_source"] == "teleop"
                    and r["send_status"] == "submitted"
                    and r["action_label_valid"]
                ),
                "submitted_valid": r["send_status"] == "submitted" and f["action_valid"],
                "feedback_delta_close_deg": r["close_sign"] * (r["q_sent_deg"] - r["q_prev_sent_deg"])
                if valid_delta
                else None,
                "feedback_label_valid": bool(valid_delta),
                "effective_target_N": r["force_target_effective_N"],
                "teacher_i_deg": r.get("delta_i_deg") if valid_delta else None,
                "teacher_p_deg": r.get("delta_p_deg") if valid_delta else None,
                "front_capture_ns": f["cameras"]["front"]["timestamp_ns"],
                "wrist_capture_ns": f["cameras"]["wrist"]["timestamp_ns"],
            }
        )
    table = out / "frames.parquet"
    pd.DataFrame(records).to_parquet(table, index=False)
    journal = read(root / f"meta/sensor_transactions/{uid}.json")
    meta = {
        "schema": "stage8_vla_view_v1",
        "portable_version": PORTABLE_VERSION,
        "force_definition": FORCE_DEFINITION,
        "trial_id": trial_id,
        "role": role,
        "run_uid": info["run_uid"],
        "episode_uid": uid,
        "episode_index": manifest["episode_index"],
        "root": str(root),
        "repo_id": manifest["config"]["repo_id"],
        "raw_instruction": manifest["config"]["task"],
        "frame_count": len(records),
        "joint_order": JOINTS,
        "native_force_stream": manifest["force_instance"],
        "sidecar_schema": 2,
        "original_frame_sha256": info["frames_sha256"],
        "original_control_sha256": info["control_sha256"],
        "frame_index_sha256": sha256_file(table),
        "original_videos": journal["main_evidence"]["videos"],
        "physical_units": "B601 motor-side joint degrees",
        "modeled_gripper_position_intent": "absent in Teacher demonstrations",
        "position_intent_supervision": "independent mapped human leader reference in eligible follow frames only",
        "arm_label": "latest successful Owner-submitted absolute joint targets, not model outputs",
        "source_period_ms": 20,
        "views": {
            "V0": "source-relative 6 physical arm angles; apply frozen model processor separately",
            "V1": "absolute 6 arm angles plus separately masked follow-position supervision; 32 native slots belong to the checkpoint processor",
        },
    }
    if companion_path:
        labels = read(companion_path)
        require(
            all(
                labels[k] == v
                for k, v in (
                    ("episode_uid", uid),
                    ("trial_id", trial_id),
                    ("role", role),
                    ("frames_sha256", info["frames_sha256"]),
                    ("control_sha256", info["control_sha256"]),
                )
            ),
            "unrelated companion",
        )
        meta["companion"] = {"path": str(companion_path.resolve()), "sha256": sha256_file(companion_path)}
    write(existing, meta, replace=existing.exists())
    return meta


class VLAView:
    def __init__(self, folder):
        self.meta = read(folder / "view.json")
        table = folder / "frames.parquet"
        require(sha256_file(table) == self.meta["frame_index_sha256"], "view index changed")
        self.frames = pd.read_parquet(table)
        self.supervision = {}
        if source := self.meta.get("companion"):
            path = Path(source["path"])
            require(
                sha256_file(path) == source["sha256"], "semantic companion changed; rebuild the checked view"
            )
            self.supervision = read(path)
        self.dataset = LeRobotDataset(
            self.meta["repo_id"],
            root=Path(self.meta["root"]),
            episodes=[self.meta["episode_index"]],
            video_backend="pyav",
        )
        require(
            len(self.dataset) == len(self.frames) == self.meta["frame_count"],
            "source/view frame count differs",
        )

    def language_at(self, i, anchor_ns):
        prior = [
            e
            for e in self.supervision.get("instruction_events", [])
            if e["frame"] <= i and e["source_ns"] <= anchor_ns
        ]
        return "\n".join([self.meta["raw_instruction"], *(e["verbatim"] for e in prior)]), prior

    def observation(self, i):
        require(type(i) is int and 0 <= i < len(self.frames), "invalid source index")
        data = self.dataset[i]
        row = self.frames.iloc[i]
        q = data["observation.state"].numpy()
        require(
            int(data["frame_index"]) == i
            and data["task"] == self.meta["raw_instruction"]
            and np.allclose(q, row.state_deg, atol=2e-5, rtol=0),
            "source observation differs from indexed evidence",
        )
        images = {
            k: np.rint(np.moveaxis(data["observation.images." + k].numpy(), 0, -1) * 255).astype(np.uint8)
            for k in ("front", "wrist")
        }
        # Offline source key. This view never creates a grasp/release permission.
        attempt = Attempt(self.meta["trial_id"], 0, self.meta["episode_uid"], 0, "view-only")
        return AdapterObservation(
            Observation(attempt, i, int(row.source_ns), tuple(q[:6])),
            float(q[6]),
            images,
            self.language_at(i, row.source_ns)[0],
        )

    def item(self, i, view, *, horizon=50, use="evaluate"):
        require(
            use in {"train", "evaluate"} and (use != "train" or self.meta["role"] == "train"),
            "development and sealed data cannot be consumed as formal training",
        )
        require(
            view in {"V0", "V1"} and type(horizon) is int and horizon > 0, "unknown backbone view/horizon"
        )
        obs = self.observation(i)
        block = self.frames.iloc[i : i + horizon]
        absolute = np.stack(block.submitted_deg.to_numpy()).astype(np.float32)
        physical = np.zeros((horizon, 6 if view == "V0" else 7), np.float32)
        mask = np.zeros(physical.shape, dtype=bool)
        n = len(block)
        physical[:n, :6] = absolute[:, :6] - (obs.state[:6] if view == "V0" else 0)
        mask[:n, :6] = block.submitted_valid.to_numpy(dtype=bool)[:, None]
        if view == "V1":
            valid = block.follow_label_valid.to_numpy(dtype=bool)
            physical[:n, 6] = np.where(valid, block.human_gripper_intent_deg.to_numpy(dtype=float), 0)
            mask[:n, 6] = valid
        next_instruction = min(
            (e["frame"] for e in self.supervision.get("instruction_events", []) if e["frame"] > i),
            default=i + horizon,
        )
        mask[next_instruction - i :] = False
        return {
            "observation": obs,
            "original_instruction": self.meta["raw_instruction"],
            "known_instruction_updates": self.language_at(i, obs.source.captured_ns)[1],
            "action_physical_deg": physical,
            "action_mask": mask,
            "source_frame": i,
            "Teacher_submitted_absolute7_deg": absolute,
            "feedback_delta_close_deg": block.feedback_delta_close_deg.to_numpy(dtype=float),
            "feedback_label_valid": block.feedback_label_valid.to_numpy(dtype=bool),
            "teacher_auxiliary_i_p_deg": block[["teacher_i_deg", "teacher_p_deg"]].to_numpy(dtype=float),
            "semantic_supervision": {
                key: next((r for r in self.supervision.get(key, []) if r["start"] <= i < r["stop"]), None)
                for key in ("bindings", "stages", "authorization", "release")
            },
            "instruction_supervision": self.supervision.get("instruction_review"),
        }


def exposures():
    source = ROOT / "outputs/b601_algorithm_stage3/force_exposure.json"
    ancestry = ROOT / "outputs/b601_system_stage4/collection/counterexample_4N_registry.json"
    archive = read(ancestry)
    previous = {}
    other_development = set()
    for digest, node in archive["weights"].items():
        require(sha256_file(Path(node["weight_path"])) == digest, "GRU lineage weight hash mismatch")
        values = {}
        for ref in node["exposure"]:
            fp = Path(ref["path"])
            require(sha256_file(fp) == ref["sha256"], "GRU exposure file changed")
            obj = read(fp)
            for key in ref["json_keys"]:
                obj = obj[key]
            if ref["json_keys"] == ["development_effective_targets_N"]:
                other_development.update(map(float, obj))
                continue
            values.setdefault(ref["stage"], set()).update(map(float, obj))
        previous[digest] = {
            "path": node["weight_path"],
            "parents": node["parents"],
            "source_complete_per_registry": node["source_complete"],
            "effective_target_N_by_stage": {k: sorted(v) for k, v in values.items()},
        }
    episodes = load_pilot_data(ROOT)
    split = {}
    for group in ("train", "dev"):
        used = [e for e in episodes if e.split == group]
        vals = {
            float(x)
            for e in used
            for x in e.ticks.loc[e.ticks.valid_feedback_label, "force_target_effective_N"].unique()
        }
        split[group] = {"run_uids": [e.run_uid for e in used], "valid_feedback_input_N": sorted(vals)}
    b2 = ROOT / "outputs/b601_algorithm_stage7/small_brain/weights/B2_s42.pt"
    check = read(b2.parents[1] / "verification.json")
    digest = sha256_file(b2)
    require(
        any(v["model"] == "B2_s42" and v["sha256"] == digest for v in check["models"]), "B2 identity mismatch"
    )
    multi = ROOT / "outputs/b601_stage8_algorithm/multiscale"
    real_candidates = []
    for record in pd.read_csv(multi / "weight_sources.csv").itertuples(index=False):
        if record.model not in {"S2", "S4"} or record.seed != 42:
            continue
        weight = ROOT / record.checkpoint
        require(sha256_file(weight) == record.sha256, "additional frozen MLP identity mismatch")
        real_candidates.append(
            {
                "id": f"{record.model}_s42",
                "path": str(weight),
                "sha256": record.sha256,
                "reused_stage7": bool(record.reused_stage7),
                "protocol": read(multi / "protocol.json")["real_data"],
                "effective_targets_for_this_input_contract": split,
            }
        )
    return {
        "schema": "stage8_force_exposure_ledgers_v1",
        "GRU_legacy_and_multicontact": previous,
        "GRU_provenance": {"registry_sha256": sha256_file(ancestry), "source_sha256": sha256_file(source)},
        "B2_s42": {
            "sha256": digest,
            "initialization": "seed 42, randomly initialized action MLP",
            "parent_weights": [],
            "effective_target_inputs": split,
            "normalization_from": "train only",
            "extra_B2_input_exposure": "unknown outside the verified frozen runs",
        },
        "separate_language_head_project_development_prompts_N": read(source)[
            "numeric_head_development_challenge_targets_N"
        ],
        "other_project_development_effective_targets_N_not_proven_model_inputs": sorted(other_development),
        "stage8_real_C0_MLP_candidates": real_candidates,
        "stage8_simulation_force_sets_separate": read(
            ROOT / "outputs/b601_stage8_algorithm/closed_loop/protocol.json"
        )["target_sets"],
        "future_formal_model": {
            "frozen_sha256": None,
            "parent_hashes": None,
            "train_input_N_including_ramps": None,
            "normalization_N": None,
            "dev_or_selection_input_N": None,
            "language_train_and_test_exposures": None,
            "sealed_sessions_and_objects": None,
            "strict_unseen_status": "unknown until independently audited",
        },
        "project_prior_physical_targets_other_weight_N": read(source)[
            "physical_pilot_separate_weight_sequence_N"
        ],
    }


def _snapshot(root):
    return {
        str(p.relative_to(root)): (p.stat().st_mtime_ns, sha256_file(p))
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def teacher_evidence():
    table = ROOT / "outputs/b601_stage8_algorithm/closed_loop/closed_loop_trials.csv"
    data = pd.read_csv(table)
    hold = data[data.contact_set.eq("novel") & data.force_set.eq("novel")]
    reference = hold[hold.regime.eq("reference")]
    candidates = hold[hold.regime.isin(["family_selected", "mixed_AB"]) & hold.variant.eq("S2")]
    summary = []
    for (regime, variant, seed), g in pd.concat([reference, candidates]).groupby(
        ["regime", "variant", "fit_seed"]
    ):
        require(len(g) == g.trial_index.nunique() == 72, "changed joint-holdout denominator")
        summary.append(
            {
                "regime": regime,
                "variant": variant,
                "fit_seed": int(seed),
                "hypothetical_scenarios": len(g),
                "mean_planned_mae_N": float(g.mae_planned_N.mean()),
            }
        )
    return {
        "source": str(table),
        "sha256": sha256_file(table),
        "scope": "synthetic contact response",
        "comparison": summary,
        "primary_supervision": "signed total increment of successful gripper submission",
        "auxiliary_existing_fields": ["delta_i_deg", "delta_p_deg"],
        "additional_I_P_demonstration_quota": 0,
    }


def verify(out):
    outside_dataset(out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path.home() / "work/force-vla/data/b601_demos/teacher_bottle_transfer_20261119"
    uid = "0ac3c9de-f15f-4f0c-8520-23629c73c002"
    original = _snapshot(root)
    verified = capture(root, uid)
    info = verified[0]
    meta = export(root, uid, "development", out / "legacy_view", "historical-59db3149", verified=verified)
    view = VLAView(out / "legacy_view")
    prior = read(ROOT / "outputs/pi05_offline_bottle_20261120/receipt.json")
    ref = {r["frame"]: r for r in prior["frames"]}
    examples = []
    for i in (0, 456, 457, 922):
        a, b = (view.item(i, name) for name in ("V0", "V1"))
        o = a["observation"]
        require(
            o.instruction == b["observation"].instruction and np.array_equal(o.state, b["observation"].state),
            "shared VLA input differs",
        )
        hashes = {}
        for k in ("front", "wrist"):
            rgb = o.images[k]
            require(np.array_equal(rgb, b["observation"].images[k]), "VLA camera pixels differ")
            hashes[k] = hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()
            if i in ref:
                official = hashlib.sha256(
                    np.ascontiguousarray(np.moveaxis(rgb, -1, 0).astype(np.float32) / 255)
                ).hexdigest()
                require(
                    official == ref[i]["image_rgb01_float32_sha256"]["observation.images." + k],
                    "recorded Pi0.5 reference differs",
                )
        np.testing.assert_allclose(
            a["action_physical_deg"][:, :6] + o.state[:6], b["action_physical_deg"][:, :6], atol=2e-5, rtol=0
        )
        examples.append(
            {
                "frame": i,
                "source_ns": o.source.captured_ns,
                "camera_rgb8_sha256": hashes,
                "V0_shape": a["action_physical_deg"].shape,
                "V1_shape": b["action_physical_deg"].shape,
                "gripper_source": view.frames.iloc[i].gripper_source,
                "human_follow_supervision_valid": bool(b["action_mask"][0, 6]),
                "feedback_increment_valid": bool(b["feedback_label_valid"][0]),
            }
        )
    tail = view.item(len(view.frames) - 1, "V0")
    require(not tail["action_mask"][1:].any(), "tail padding incorrectly supervises future frames")
    final = _snapshot(root)
    require(original == final, "source files or nanosecond mtimes changed during collection acceptance")
    from .collection_fixture import simulate

    write(out / "synthetic_acceptance.json", simulate(), replace=True)
    write(out / "model_exposures.json", exposures(), replace=True)
    write(out / "teacher_selection_evidence.json", teacher_evidence(), replace=True)
    write(
        out / "legacy_receipt.json",
        {
            "origin": "historical development only",
            "source": str(root),
            "run_uid": meta["run_uid"],
            "episode_uid": uid,
            "frames": info["frames"],
            "native_pairs": info["native_pairs"],
            "independent_stamped_external_events": 0,
            "evaluation_trial": {
                "schema": "stage8_collection_trial_v1",
                "trial_id": meta["trial_id"],
                "session_id": "historical-20261119-campaign",
                "role": "development",
                "state": "saved",
                "dataset": str(root),
                "module": "historical_teacher_transfer",
                "run_uid": info["run_uid"],
                "episode_uid": uid,
                "control_sha256": info["control_sha256"],
                "frames_sha256": info["frames_sha256"],
                "technical_valid": True,
                "raw_instruction": meta["raw_instruction"],
                "recorded_task_outcome": info["recorded_task_outcome"],
                "object_id": info["object_id"],
                "contact_condition_id": info["contact_condition_id"],
                "observed_effective_targets_N": info["observed_effective_targets_N"],
                "native_peak_left_right_N": info["native_peak_left_right_N"],
                "source_anchors_ns": [
                    verified[1][0]["decision_anchor_ns"],
                    verified[1][-1]["decision_anchor_ns"],
                ],
                "teacher_initial": verified[4]["teacher"],
                "source_frames": str(root / f"teacher/{uid}/frames.jsonl"),
                "source_control": str(root / f"teacher/{uid}/control.jsonl"),
                "source_sidecar": str(root / f"meta/sensor_episodes/{uid}.json"),
                "events": [],
                "recovery": [],
                "model_force_prediction_N": None,
                "inference_latency_ms": None,
                "physical_outcome_evidence": None,
                "gaps": [
                    "retrospective diagnostic record; no independently timed external perturbation/intent journal"
                ],
            },
            "window_A_shared_interface": PORTABLE_VERSION,
            "files_verified_content_and_mtime": len(original),
            "four_same_inputs": examples,
            "final_chunk_valid_steps": int(tail["action_mask"][:, 0].sum()),
            "formal_admissions": 0,
        },
        replace=True,
    )
