"""One observation, one shared frozen multimodal PI0 prefix, separate arm and current task outputs."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from comparison import setup
from history_tools import NativeWindows
from load_b601_arm_candidate import B601ArmCandidate
from safetensors.torch import load_file

from lerobot.policies.common.flow_matching import euler_integrate
from lerobot.policies.pi0.task_permissions import (
    NumericForceHead,
    ObservedForceHistory,
    TaskPermissionHeads,
    encode_task_prefix,
    predict_task_now,
)
from lerobot.utils.collate import lerobot_collate_fn
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


class B601JointBrain:
    def __init__(self, arm_folder, intent_folder, config, train_stats):
        self.arm = B601ArmCandidate(arm_folder, config, train_stats)
        if not self.arm.uses_history or not self.arm.receipt["relative"]:
            raise ValueError("This joint candidate requires the history-conditioned relative arm checkpoint.")
        event = load_file(intent_folder / "task_order/history_permissions.safetensors")
        numeric = load_file(intent_folder / "numeric_force.safetensors")
        device = next(self.arm.policy.parameters()).device
        self.permissions = TaskPermissionHeads(event["center"].numel()).to(device).eval()
        self.numeric = NumericForceHead(numeric["attend.weight"].shape[1]).to(device).eval()
        self.permissions.load_state_dict(event)
        self.numeric.load_state_dict(numeric)
        self.arm.policy.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"

    @torch.inference_mode()
    def predict(self, raw, processor, source_ns, *, native_window, episode_start_ns, num_steps=2, noise=None):
        anchor, batch, feature = self.arm.prepare_observation(raw, processor, source_ns, native_window)
        history = ObservedForceHistory.from_encoded_window(
            native_window, feature, source_ns, episode_start_ns
        )
        policy = self.arm.policy
        model = policy.model
        ids, mask = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK].bool()
        scene, pad, cache = encode_task_prefix(policy, batch, ids, mask, use_cache=True)
        state = policy.prepare_state(batch)
        if noise is None:
            noise = model.sample_noise(
                (1, model.config.chunk_size, model.config.max_action_dim), state.device
            )
        if num_steps <= 0:
            raise ValueError("num_steps must be positive")
        plan = euler_integrate(
            lambda x, t: model.denoise_step(
                state=state, prefix_pad_masks=pad, past_key_values=cache, x_t=x, timestep=t
            ),
            noise,
            num_steps,
            rtc_processor=model.rtc_processor,
            rtc_enabled=model._rtc_enabled(),
        )
        arm = self.arm.decode(plan[:, :, : len(self.arm.scale)], anchor, source_ns)
        task = predict_task_now(
            policy,
            batch,
            [history],
            self.permissions,
            self.numeric,
            source_observation_ns=[source_ns],
            prefix_scene=scene,
        )
        return {
            "arm": arm,
            "current": task,
            "source_observation_ns": int(source_ns),
            "valid_history_samples": history.valid_samples,
            "history_available": history.available,
        }


def verify(arm_folder, intent_folder, output):
    top, train, held, processor = setup()
    brain = B601JointBrain(arm_folder, intent_folder, top.policy, train.meta.stats)
    windows = NativeWindows(held.run_uids)
    frame = 450
    predictions = {}
    for part, uid in enumerate(held.run_uids):
        offset = held.ends[part - 1] if part else 0
        raw = lerobot_collate_fn([held[offset + frame]])
        window, stamp = windows.get(uid, frame, raw["observation.tactile"][0].numpy())
        start = int(windows.readers[uid].frame_anchor(windows.entries[uid]["episode_index"], 0))
        noise = torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(417)).cuda()
        prediction = brain.predict(
            raw, processor, int(stamp), native_window=window, episode_start_ns=start, noise=noise
        )
        prediction["arm"] = {
            key: v.tolist() if isinstance(v, torch.Tensor) else v for key, v in prediction["arm"].items()
        }
        prediction["current"] = {key: float(v.item()) for key, v in vars(prediction["current"]).items()}
        predictions[uid] = prediction
    # Open independent per-branch predictions only after inference for both source observations.
    with (intent_folder / "task_order/held_predictions.csv").open(newline="") as stream:
        task_refs = {(r["run_uid"], int(r["frame_index"])): r for r in csv.DictReader(stream)}
    for uid, prediction in predictions.items():
        with np.load(arm_folder / f"held_{uid[:8]}.npz") as reference:
            i = list(reference["frame"]).index(frame)
            assert int(reference["timestamp_ns"][i]) == prediction["source_observation_ns"]
            np.testing.assert_array_equal(reference["anchor"][i, :6], prediction["arm"]["source_joints_deg"])
            diffs = {}
            for key, ref in (
                ("delta_arm_deg", reference["delta_2"][i]),
                ("absolute_arm_deg", reference["pred_2"][i, :, :6]),
            ):
                v = np.asarray(prediction["arm"][key])
                assert v.shape == (50, 6)
                np.testing.assert_allclose(v, ref, rtol=0, atol=0.005)
                diffs[key] = float(abs(v - ref).max())
        task_reference = task_refs[uid, frame]
        assert int(task_reference["source_observation_ns"]) == prediction["source_observation_ns"]
        for key, value in prediction["current"].items():
            np.testing.assert_allclose(value, float(task_reference[key]), rtol=0, atol=0.0002)
            diffs[key] = abs(value - float(task_reference[key]))
        prediction["max_abs_error_against_separate_archives"] = diffs
    report = {
        "job": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(),
        "frame": frame,
        "steps": 2,
        "noise_seed": 417,
        "arm_weights_sha256": brain.arm.receipt["weights_sha256"],
        "history_encoder_sha": brain.arm.receipt["history_encoder_sha"],
        "inference": "One shared PI0 instance; one native-window encoding and multimodal prefix per source; one additional text-only pass for the scalar force head.",
        "predictions": predictions,
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-folder", type=Path, required=True)
    parser.add_argument("--intent-folder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.arm_folder, args.intent_folder, args.output)
