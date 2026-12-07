"""Replay every held-out frame with both learned policies and verify the shared-prefix mode readout."""

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
from lerobot.policies.common.vla_utils import (
    make_att_2d_masks,
    prepare_attention_masks_4d,
)
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.collate import lerobot_collate_fn
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from comparison import (
    ARMS,
    BASE,
    HELD,
    HORIZON,
    INDEX,
    OUT,
    PROCESSORS,
    RENAME,
    STEPS,
    apply_tensors,
    boundaries,
    learned_tensors,
    load_base,
    sample_table,
    save_csv,
    save_json,
    setup,
    tensor_hash,
)


def observed_inputs(raw, pre):
    # Ground truth and recorded actions stay available to the scorer only.
    keys = (*RENAME, "task", "observation.state", "observation.tactile")
    return _preprocess_dataset_batch(
        {k: raw[k] for k in keys}, list(RENAME), RENAME, pre
    )


def paired_modes(policy, batch, heads, noise_template):
    # The original policy takes its mode logits on the first denoising call. Its frozen image/language
    # prefix is identical for these two checkpoints. Cache it only within the current observation batch.
    model = policy.model
    imgs, img_mask = policy._preprocess_images(batch)
    prefix, pad, groups = model.embed_prefix(
        imgs, img_mask, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    )
    mask = prepare_attention_masks_4d(make_att_2d_masks(pad, groups))
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, cache = model.paligemma_with_expert.forward(
        attention_mask=mask,
        position_ids=pad.cumsum(dim=1) - 1,
        past_key_values=None,
        inputs_embeds=[prefix, None],
        use_cache=True,
    )
    state = policy.prepare_state(batch)
    count = state.shape[0]
    noise = noise_template.expand(count, -1, -1).contiguous()
    clock = torch.ones(count, device=state.device, dtype=torch.float32)
    values = []
    for arm in ARMS:
        apply_tensors(policy, heads[arm])
        logits = []
        model.denoise_step(
            state=state,
            prefix_pad_masks=pad,
            past_key_values=cache,
            x_t=noise,
            timestep=clock,
            mode_output=logits,
        )
        assert len(logits) == 1
        values.append(logits[0].sigmoid().cpu().numpy())
    pred = np.stack(values, axis=0)
    assert pred.shape == (2, count, HORIZON) and np.isfinite(pred).all()
    return pred


def write_work(path, pred, true, signature):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f, probabilities=pred, truth=true, signature=np.array(signature)
        )
    os.replace(tmp, path)


def reference_check(policy, pre, ds, prefix_offset, anchor, noise, heads, fast, uid):
    raw = lerobot_collate_fn([ds[prefix_offset + anchor]])
    assert int(raw["frame_index"][0]) == anchor
    batch = observed_inputs(raw, pre)
    rows = []
    for j, arm in enumerate(ARMS):
        apply_tensors(policy, heads[arm])
        _, probs = policy.predict_action_and_mode_chunk(
            batch, num_steps=10, noise=noise.clone()
        )
        real = probs[0].cpu().numpy()
        err = float(np.abs(real - fast[j]).max())
        if err > 5e-5:
            raise AssertionError(f"Mode path disagrees at {uid}/{anchor}/{arm}: {err}")
        rows.append(
            {
                "run_uid": uid,
                "frame": anchor,
                "arm": arm,
                "max_abs_all_50": err,
                "first_fast": float(fast[j, 0]),
                "first_reference": float(real[0]),
                "decision_changed": bool((fast[j, 0] >= 0.5) != (real[0] >= 0.5)),
            }
        )
        fast[j] = real
    return rows


@torch.inference_mode()
def replay(batch_size, workers):
    top, _, ds, pre = setup()
    policy = load_base(top.policy).eval()
    initial = tensor_hash(learned_tensors(policy))
    heads, hashes = {}, []
    for arm in ARMS:
        record = json.loads((OUT / f"{arm}_train.json").read_text())
        assert record["updates"] == STEPS and record["initial_parameter_sha"] == initial
        loaded = load_file(OUT / f"{arm}_heads.safetensors")
        assert tensor_hash(loaded) == record["final_parameter_sha"]
        heads[arm] = {k: v.to("cuda") for k, v in loaded.items()}
        hashes.append(record["final_parameter_sha"])
    signature = "/".join(hashes)
    noise = torch.randn(
        1,
        HORIZON,
        top.policy.max_action_dim,
        generator=torch.Generator().manual_seed(417),
    ).cuda()
    entries = {e["run_uid"]: e for e in sample_table(INDEX)}
    comparisons = []
    resumed_frames = {}
    resume_differences = {}
    frame_rows = []
    model_start = time.monotonic()
    for part, uid in enumerate(ds.run_uids):
        assert uid in HELD
        entry = entries[uid]
        start, exit_frame = boundaries(entry)
        offset = ds.ends[part - 1] if part else 0
        n = entry["frames"]
        path = OUT / f"mode_{uid[:8]}.npz"
        probs = np.empty((2, n, HORIZON), dtype=np.float32)
        true = np.empty(n, dtype=np.bool_)
        offset_in_run = 0
        if path.exists():
            with np.load(path) as saved:
                assert str(saved["signature"]) == signature
                finished = saved["truth"].size
                probs[:, :finished] = saved["probabilities"]
                true[:finished] = saved["truth"]
                offset_in_run = finished
        ranges = range(offset + offset_in_run, offset + n)
        resumed_frames[uid] = offset_in_run
        extra = (
            {"multiprocessing_context": "spawn", "prefetch_factor": 2}
            if workers
            else {}
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            sampler=ranges,
            collate_fn=lerobot_collate_fn,
            num_workers=workers,
            **extra,
        )
        last_saved = offset_in_run
        checked_early = set()
        if offset_in_run:
            # Recompute checkpoints from the previous allocation using this GPU, then compare to
            # the full public inference API before continuing from the first unsaved frame.
            checkpoints = sorted(
                {
                    i
                    for i in (0, start, exit_frame, offset_in_run - 1)
                    if i < offset_in_run
                }
            )
            raw = lerobot_collate_fn([ds[offset + k] for k in checkpoints])
            again = paired_modes(policy, observed_inputs(raw, pre), heads, noise)
            cached = probs[:, checkpoints, :]
            resume_differences[uid] = float(np.abs(again - cached).max())
            np.testing.assert_allclose(again, cached, atol=5e-5, rtol=0)
            for j, k in enumerate(checkpoints):
                comparisons.extend(
                    reference_check(
                        policy, pre, ds, offset, k, noise, heads, again[:, j], uid
                    )
                )
                probs[:, k] = again[:, j]
                checked_early.add(k)
            print(
                "Verified saved frames, continuing",
                uid[:8],
                "at",
                offset_in_run,
                flush=True,
            )
            if not len(ranges):
                loader = ()
        for raw in loader:
            ids = raw["frame_index"].numpy().astype(int)
            batch_ids = np.arange(offset_in_run, offset_in_run + len(ids))
            np.testing.assert_array_equal(ids, batch_ids)
            assert np.all(raw["episode_index"].numpy() == part) and set(
                raw["task"]
            ) == {entry["task"]}
            target = raw["gripper_hold"][:, 0].numpy()
            np.testing.assert_array_equal(target, (ids >= start) & (ids < exit_frame))
            probabilities = paired_modes(
                policy, observed_inputs(raw, pre), heads, noise
            )
            if offset_in_run == 0:
                comparisons.extend(
                    reference_check(
                        policy,
                        pre,
                        ds,
                        offset,
                        0,
                        noise,
                        heads,
                        probabilities[:, 0],
                        uid,
                    )
                )
                checked_early.add(0)
                print(
                    "Verified batched mode against single-frame 10-step inference",
                    uid[:8],
                    flush=True,
                )
            probs[:, offset_in_run : offset_in_run + len(ids)] = probabilities
            true[ids] = target
            offset_in_run += len(ids)
            if offset_in_run - last_saved >= 128 or offset_in_run == n:
                write_work(
                    path, probs[:, :offset_in_run], true[:offset_in_run], signature
                )
                last_saved = offset_in_run
                print(
                    "evaluated",
                    uid[:8],
                    offset_in_run,
                    "/",
                    n,
                    "elapsed",
                    round(time.monotonic() - model_start, 1),
                    flush=True,
                )
        assert offset_in_run == n
        # Reference-check both complete 50-step mode chunks, including the exact events and any close decisions.
        anchors = {0, start, max(0, exit_frame - 1), exit_frame, n - 1}
        anchors.update(
            np.where(np.any(np.abs(probs[:, :, 0] - 0.5) <= 5e-5, axis=0))[0].tolist()
        )
        for frame in sorted(anchors - checked_early):
            comparisons.extend(
                reference_check(
                    policy, pre, ds, offset, frame, noise, heads, probs[:, frame], uid
                )
            )
        np.testing.assert_array_equal(
            true, (np.arange(n) >= start) & (np.arange(n) < exit_frame)
        )
        write_work(path, probs, true, signature)
        for frame in range(n):
            frame_rows.append(
                {
                    "object": entry["object_id"],
                    "run_uid": uid,
                    "frame": frame,
                    "t_s": frame / 50,
                    "teacher_hold": int(true[frame]),
                    "old_p_hold": float(probs[0, frame, 0]),
                    "new_p_hold": float(probs[1, frame, 0]),
                    "old_hold": int(probs[0, frame, 0] >= 0.5),
                    "new_hold": int(probs[1, frame, 0] >= 0.5),
                }
            )
    assert len(frame_rows) == len(ds) == 2667
    save_csv(OUT / "frame_predictions.csv", frame_rows)
    save_csv(OUT / "inference_equivalence.csv", comparisons)
    save_json(
        OUT / "evaluation.json",
        {
            "frames_per_arm": len(frame_rows),
            "starting_saved_frames": resumed_frames,
            "max_cached_probability_differences": resume_differences,
            "checkpoint_signatures": hashes,
            "threshold": 0.5,
            "smoothing": False,
            "full_10_step_checks": len(comparisons),
            "maximum_verified_error": max(x["max_abs_all_50"] for x in comparisons),
            "borderline_decisions_replaced": sum(
                x["decision_changed"] for x in comparisons
            ),
            "model_batch_size": batch_size,
            "gpu": torch.cuda.get_device_name(),
            "job": os.environ.get("SLURM_JOB_ID"),
            "method": "frozen prefix shared between arms for the same current observation, native first denoise mode logits, single-frame full-path border checks",
        },
    )
    sources = [
        BASE / "model.safetensors",
        BASE / "config.json",
        PROCESSORS / "config.json",
    ]
    sources.extend(sorted(PROCESSORS.glob("policy*")))
    sources.extend(
        sorted(p for p in (PROCESSORS / "tokenizer").glob("*") if p.is_file())
    )
    identity = {}
    for file in sources:
        with file.open("rb") as stream:
            identity[str(file)] = {
                "size": file.stat().st_size,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            }
    save_json(OUT / "base_and_processors.json", identity)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    replay(args.batch, args.workers)
