"""Replay select_action's synchronous queue on recorded observations and return joint goals in degrees."""

import argparse
import gc
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from comparison import (
    CORPUS,
    HELD,
    INDEX,
    OUT as CONTROL,
    PROCESSORS,
    apply_tensors,
    load_base,
    sample_table,
    setup,
    tensor_hash,
)
from evaluate import observed_inputs
from history_tools import NativeWindows, open_model
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.collate import lerobot_collate_fn
from no_tactile import load_no_tactile, no_tactile_inputs
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
HISTORY = CONTROL.parent / "pi0-b601-history-learning-20261201"
BLIND = CONTROL.parent / "pi0-b601-no-tactile-20261201"


@torch.inference_mode()
def run(which):
    uid = next(x for x in HELD if x.startswith(which))
    top, train, ds, pre = setup()
    cfg = top.policy
    shape = (1, cfg.chunk_size, cfg.max_action_dim)
    assert (
        cfg.chunk_size == cfg.n_action_steps == 50
        and cfg.num_inference_steps == 10
        and cfg.rtc_config is None
    )
    _, post = make_pre_post_processors(cfg, pretrained_path=PROCESSORS)
    noise = torch.randn(*shape, generator=torch.Generator().manual_seed(417)).cuda()
    e = next(v for v in sample_table(INDEX) if v["run_uid"] == uid)
    names = json.loads((CORPUS / e["root"] / "meta/info.json").read_text())["features"][
        "action"
    ]["names"]
    assert names == [
        a + ".pos"
        for a in (
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_yaw",
            "wrist_roll",
            "gripper",
        )
    ]
    n = e["frames"]
    part = ds.run_uids.index(uid)
    offset = ds.ends[part - 1] if part else 0
    windows = NativeWindows([uid])
    reports = {}
    results = {}
    for arm in ("current", "history", "no_tactile"):
        if arm == "history":
            policy, _ = open_model(cfg, train.meta.stats)
            fp = HISTORY / "history_heads.safetensors"
            sig = json.loads((HISTORY / "training.json").read_text())["head_signature"]
            archived = np.load(HISTORY / f"history_{which}.npz")["probabilities"]
        elif arm == "current":
            policy = load_base(cfg)
            fp = CONTROL / "new_heads.safetensors"
            sig = json.loads((CONTROL / "new_train.json").read_text())[
                "final_parameter_sha"
            ]
            archived = np.load(CONTROL / f"mode_{which}.npz")["probabilities"][1]
        else:
            policy = load_no_tactile(cfg)
            fp = BLIND / "no_tactile_heads.safetensors"
            sig = json.loads((BLIND / "training.json").read_text())["head_signature"]
            archived = np.load(BLIND / f"no_tactile_{which}.npz")["probabilities"]
        heads = load_file(fp)
        assert sig == tensor_hash(heads)
        apply_tensors(policy, heads)
        policy.eval()
        policy.reset()
        native = policy.predict_action_chunk
        sampled = []
        checkpoints = {0, 500, 650}
        sampled_kwargs = {}
        current_frame = 0

        def predict_fixed(batch):
            sampled.append(current_frame)
            return native(batch, **sampled_kwargs)

        chunks = []
        checks = []
        with patch.object(policy, "predict_action_chunk", side_effect=predict_fixed):
            for anchor in range(0, n, cfg.n_action_steps):
                raw = lerobot_collate_fn([ds[offset + anchor]])
                assert (
                    int(raw["frame_index"][0]) == anchor
                    and int(raw["episode_index"][0]) == part
                )
                obs = (
                    no_tactile_inputs(raw, pre)
                    if arm == "no_tactile"
                    else observed_inputs(raw, pre)
                )
                sampled_kwargs = {"noise": noise.clone(), "num_steps": 10}
                if arm == "history":
                    w, ns = windows.get(
                        uid, anchor, raw["observation.tactile"][0].numpy()
                    )
                    token = policy.history_encoder(w, ns)
                    if token is not None:
                        sampled_kwargs["tactile_history_token"] = token
                block = []
                assert not policy._action_queue
                for current_frame in range(anchor, min(anchor + cfg.n_action_steps, n)):
                    # A non-refill select_action never reads the observation, even if the scene changes.
                    block.append(
                        policy.select_action(obs if current_frame == anchor else {})
                    )
                normalized = torch.stack(block, dim=1)
                assert normalized.shape == (1, len(block), 7)
                if anchor in checkpoints:
                    direct, mode = policy.predict_action_and_mode_chunk(
                        obs, **sampled_kwargs
                    )
                    torch.testing.assert_close(
                        normalized, direct[:, : len(block)], rtol=1e-5, atol=1e-5
                    )
                    diff = float(
                        (mode[0].cpu() - torch.as_tensor(archived[anchor])).abs().max()
                    )
                    assert diff < 5e-5
                    checks.append(
                        {"anchor": anchor, "archive_probability_max_difference": diff}
                    )
                # The saved action postprocessor is the same conversion used by standard policy execution.
                degrees = post(normalized).detach().cpu()
                assert torch.isfinite(degrees).all()
                chunks.append(degrees[0].numpy())
        assert sampled == list(range(0, n, 50))
        results[arm] = np.concatenate(chunks)
        reports[arm] = {"signature": sig, "refill_frames": sampled, "checks": checks}
        print(
            which, arm, "frames", len(results[arm]), "refills", len(sampled), flush=True
        )
        del policy, native, heads
        gc.collect()
        torch.cuda.empty_cache()
    np.savez_compressed(
        HERE / f"joint_{which}.npz",
        **results,
        source_frame=np.arange(n) // 50 * 50,
        joint_names=np.array(names),
        run_uid=np.array(uid),
    )
    (HERE / f"joint_{which}.json").write_text(
        json.dumps(
            {
                "run_uid": uid,
                "job": os.environ.get("SLURM_JOB_ID"),
                "gpu": torch.cuda.get_device_name(),
                "queue_steps": cfg.n_action_steps,
                "horizon": cfg.chunk_size,
                "denoise_steps": cfg.num_inference_steps,
                "noise_seed_per_refill": 417,
                "actual_observation_replay": "recorded feedback, no simulated physics",
                "models": reports,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trial", choices=[k[:8] for k in HELD])
    run(p.parse_args().trial)
