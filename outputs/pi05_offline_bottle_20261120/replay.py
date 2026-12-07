"""Replay recorded RGB/state/text through the pinned PI05 base and a memory-only Owner mailbox."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import numpy as np
import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors import safe_open

from lerobot.async_inference.helpers import TimedAction
from lerobot.configs import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.force_control.owner import OwnerService
from lerobot.force_control.policy_bridge import OwnerPolicyBridge
from lerobot.force_control.runtime import ArmMailbox
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

ROOT = Path(__file__).resolve().parents[2]
RECORDING = ROOT / "outputs/teacher_bottle_transfer_20261119"
CALIBRATION = ROOT / "outputs/ip_crossover_round1_20261119/T01"
MODEL = "lerobot/pi05_base"
REV = "b211f3d44c36b6acfcf7ae94a64e8e96f75a64ba"
WEIGHTS_SHA = "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f"
TOKENIZER = "google/paligemma-3b-pt-224"
TOK_REV = "35e4f46485b4d07967e7e9935bc3786aad50687c"
VIEWS = {"observation.images.front": "observation.images.base_0_rgb",
         "observation.images.wrist": "observation.images.left_wrist_0_rgb"}
ANCHORS = (0, 456, 922)
SEED = 42


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_policy():
    snapshot = Path(snapshot_download(MODEL, revision=REV, local_files_only=True,
                                      allow_patterns=["config.json", "model.safetensors"]))
    weights = snapshot / "model.safetensors"
    if digest(weights) != WEIGHTS_SHA:
        raise ValueError("Checkpoint SHA-256 differs from the pinned Hugging Face LFS object")
    cfg = PreTrainedConfig.from_pretrained(snapshot, cli_overrides=["--device=cpu"], local_files_only=True)
    # Allocate derived buffers on CPU. Assign all persistent parameters from the verified file.
    cfg.device = None
    with init_empty_weights(include_buffers=False):
        policy = PI05Policy(cfg)
    cfg.device = "cpu"
    with safe_open(weights, framework="pt", device="cpu") as f:
        state = {key: f.get_tensor(key) for key in f.keys()}
        stored_count = len(state)
        aliases = f.metadata()
        for alias, stored_key in aliases.items():
            assert alias not in state
            state[alias] = state[stored_key]
        loaded = policy.model.load_state_dict(state, strict=True, assign=True)
    assert not loaded.missing_keys and not loaded.unexpected_keys
    assert all(t.device.type == "cpu" for t in [*policy.parameters(), *policy.buffers()])
    return policy.eval(), dict(repo=MODEL, revision=REV, path=str(weights), size=weights.stat().st_size,
                               sha256=WEIGHTS_SHA, config_sha256=digest(snapshot / "config.json"),
                               stored_tensors=stored_count, declared_aliases=aliases,
                               strict_state_entries=len(state), missing_keys=[], unexpected_keys=[])


def processors(config, names):
    info = read(CALIBRATION / "meta/info.json")
    stats_file = CALIBRATION / "meta/stats.json"
    stats = read(stats_file)
    for key in (OBS_STATE, ACTION):
        assert info["features"][key]["names"] == names
        assert all(a < b for a, b in zip(stats[key]["q01"], stats[key]["q99"], strict=True))
    stats = {k: {q: torch.tensor(stats[k][q], dtype=torch.float32) for q in ("q01", "q99")}
             for k in (OBS_STATE, ACTION)}
    tok = Path(snapshot_download(TOKENIZER, revision=TOK_REV, local_files_only=True,
                                 allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
                                                 "added_tokens.json", "special_tokens_map.json"]))
    config.text_tokenizer_name = str(tok)
    pre, post = make_pi05_pre_post_processors(config, stats)
    return pre, post, dict(root=str(CALIBRATION.relative_to(ROOT)), stats_sha256=digest(stats_file),
                           episode_uid=read(next((CALIBRATION/"meta/teacher_episodes").glob("*.json")))["episode_uid"],
                           joint_names=names, mode="absolute degrees, no delta or clipping",
                           quantiles={k: {q: t.tolist() for q, t in v.items()} for k, v in stats.items()},
                           tokenizer=TOKENIZER, tokenizer_revision=TOK_REV, tokenizer_sha256=digest(tok/"tokenizer.json"))


def infer_frame(policy, pre, post, sample, evidence, bridge, mailbox, fps, out):
    ix = int(sample["frame_index"])
    task = sample["task"]
    state = sample[OBS_STATE]
    np.testing.assert_array_equal(state.numpy(), np.float32(evidence["state_deg"]))
    inputs = {model_key: sample[data_key] for data_key, model_key in VIEWS.items()}
    inputs.update({OBS_STATE: state, "task": task})
    # Re-anchor an already decoded observation. This measures local replay, excluding disk and model loading.
    anchor = time.perf_counter_ns()
    stamp = time.time()
    batch = pre(inputs)
    torch.manual_seed(SEED)
    start = time.perf_counter_ns()
    with torch.inference_mode():
        raw = policy.predict_action_chunk(batch)
        done = time.perf_counter_ns()
        assert tuple(raw.shape) == (1, 50, 32) and torch.isfinite(raw).all()
        mapped = post(raw[:, :, :7]).squeeze(0)
        assert tuple(mapped.shape) == (50, 7) and torch.isfinite(mapped).all()
    queue_ns = time.perf_counter_ns()
    receipts = []
    for step, action in enumerate(mapped):
        due = queue_ns + round(step * 1e9 / fps)
        if step:
            time.sleep(max(0, (due - time.perf_counter_ns()) / 1e9))
        timed = TimedAction(timestamp=stamp + (due-anchor)/1e9, timestep=ix + step, action=action,
                            metadata={"source_capture_ns": anchor, "owner_epoch": evidence["epoch"],
                                      "recorded_decision_anchor_ns": evidence["decision_anchor_ns"],
                                      "observation_id": ix, "action_step": step})
        bridge.consume(timed)
        intent = mailbox.latest()
        assert intent.captured_ns == anchor and intent.epoch == evidence["epoch"]
        meta = json.loads(intent.metadata_json)
        assert meta["action_step"] == step and meta["source"] == "policy"
        names = list(bridge.action_features)
        goals = dict(intent.goals)
        assert list(goals) == names and list(goals.values()) == action.tolist()
        age_ns = meta["client_consume_ns"] - intent.captured_ns
        receipts.append({"step": step, "version": intent.version, "age_ms": age_ns / 1e6,
                         "within_recorded_ttl": 0 <= age_ns <= intent.ttl_ns})
    stem = f"frame_{ix:04d}"
    raw_file, mapped_file = out / f"{stem}_raw.npy", out / f"{stem}_degrees.npy"
    np.save(raw_file, raw.numpy(), allow_pickle=False)
    np.save(mapped_file, mapped.numpy(), allow_pickle=False)
    assert np.array_equal(np.load(raw_file), raw.numpy()) and np.array_equal(np.load(mapped_file), mapped.numpy())
    fields = re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)\s*N\b", task)
    assert len(fields) == 1
    return dict(frame=ix, episode_time_s=float(sample["timestamp"]), tick=evidence["control_tick_id"],
                recorded_anchor_ns=evidence["decision_anchor_ns"], replay_anchor_ns=anchor, task=task,
                state_deg=state.tolist(), image_rgb01_float32_sha256={
                    k: hashlib.sha256(sample[k].contiguous().numpy().tobytes()).hexdigest() for k in VIEWS},
                image_age_at_recorded_anchor_ms={
                    k: (evidence["decision_anchor_ns"] - v["timestamp_ns"]) / 1e6 for k,v in evidence["cameras"].items()},
                model_input_ids=batch[OBS_LANGUAGE_TOKENS][batch[OBS_LANGUAGE_ATTENTION_MASK].bool()].tolist(),
                normalized_state=batch[OBS_STATE].flatten().tolist(),
                raw=dict(file=raw_file.name, shape=list(raw.shape), dtype=str(raw.dtype), sha256=digest(raw_file)),
                degrees=dict(file=mapped_file.name, shape=list(mapped.shape), sha256=digest(mapped_file)),
                first_arm_intent_deg=dict(zip(names[:6], mapped[0, :6].tolist(), strict=True)),
                first_gripper_intent_deg=mapped[0, 6].item(), first_raw_all_channels=raw[0, 0].tolist(),
                forward_ms=(done-start)/1e6, first_step=receipts[0], last_step=receipts[-1],
                steps_within_ttl=sum(r["within_recorded_ttl"] for r in receipts), scheduling=receipts,
                replay_rule_target_N=float(fields[0]), recorded_teacher_target_N=evidence["force_target_N"],
                recorded_teacher_phase=evidence["teacher_phase"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/"receipt.json").exists() or any(out.glob("frame_*.npy")):
        raise FileExistsError("Choose an empty result destination to preserve the original run")
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    policy, checkpoint = load_policy()
    print("Strictly loaded pinned checkpoint", flush=True)
    manifest = read(next((RECORDING/"meta/teacher_episodes").glob("*.json")))
    names = [f"{j}.pos" for j in manifest["joint_names"]]
    features = read(RECORDING/"meta/info.json")["features"]
    assert all(features[k]["names"] == names for k in (OBS_STATE, ACTION))
    pre, post, mapping = processors(policy.config, names)
    assert mapping["episode_uid"] != manifest["episode_uid"]
    ds = LeRobotDataset(manifest["config"]["repo_id"], root=RECORDING, episodes=[0], video_backend="pyav")
    frame_file = RECORDING / manifest["files"]["frames"]["path"]
    assert digest(frame_file) == manifest["files"]["frames"]["sha256"]
    with frame_file.open(encoding="utf-8") as stream:
        frames = {i: json.loads(line) for i, line in enumerate(stream) if i in ANCHORS}
    ttl = manifest["provenance"]["communication_policy"]["command_ttl_ms"]
    mailbox = ArmMailbox()
    runtime = SimpleNamespace(config=SimpleNamespace(command_ttl_ms=ttl), post_arm_intent=mailbox.put)
    bridge = OwnerPolicyBridge(OwnerService(runtime), {}, None, checkpoint=f"{MODEL}@{REV}")
    assert list(bridge.action_features) == names
    report = dict(checkpoint=checkpoint, dataset_root=str(RECORDING.relative_to(ROOT)), episode_uid=manifest["episode_uid"],
                  source_frames_sha256=digest(frame_file), mapping=mapping, view_map=VIEWS,
                  absent_masked_view="observation.images.right_wrist_0_rgb", seed_per_anchor=SEED,
                  inference_steps=policy.config.num_inference_steps, backend="CPU FP32 eager",
                  threads=torch.get_num_threads(), torch=torch.__version__, transformers=version("transformers"),
                  lerobot_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  model_source_sha256=digest(ROOT/"src/lerobot/policies/pi05/modeling_pi05.py"),
                  fps=ds.fps, recorded_ttl_ms=ttl, hardware_commands=0, learned_semantic_fields={
                      "object": None, "target_force_N": None, "follow_or_hold_request": None},
                  rule="Single number followed by N in the unchanged task, parsed after inference for attribution only",
                  frames=[])
    for ix in ANCHORS:
        sample = ds[ix]
        assert int(sample["frame_index"]) == frames[ix]["frame_index"] == ix
        assert int(sample["episode_index"]) == 0 and sample["task"] == manifest["config"]["task"]
        mailbox.invalidate(frames[ix]["epoch"])
        result = infer_frame(policy, pre, post, sample, frames[ix], bridge, mailbox, ds.fps, out)
        report["frames"].append(result)
        report["complete"] = len(report["frames"]) == len(ANCHORS)
        tmp = out / "receipt.tmp"
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(out/"receipt.json")
        print("frame", ix, "forward_ms", result["forward_ms"], "first", result["first_arm_intent_deg"], flush=True)


if __name__ == "__main__":
    main()
