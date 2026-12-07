"""Frozen current-force pi0 evaluation at prespecified origins; no optimizer or model writes."""

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader

OUTDIR = Path(__file__).resolve().parent
RUNS = Path.home() / "work/force-vla/runs"
CONTROL = RUNS / "pi0-b601-release-sampling-20261201"
sys.path.insert(0, str(CONTROL))
from comparison import apply_tensors, boundaries, CORPUS, INDEX, load_base, sample_table, setup, tensor_hash
from evaluate import (
    observed_inputs,
    make_att_2d_masks,
    prepare_attention_masks_4d,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    lerobot_collate_fn,
)

SIGNATURE = "1fce24be1bb2d0fbe0a0f7e3b0d3fb8b14c611c4d90095c096d39b57b15bce89"


def origins(c):
    assert c > 100
    return [*range(0, 30), *range(c - 50, c + 50)]


def accelerated(policy, batch, noise):
    model = policy.model
    images, masks = policy._preprocess_images(batch)
    pref, pad, groups = model.embed_prefix(
        images, masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    )
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, cache = model.paligemma_with_expert.forward(
        attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, groups)),
        position_ids=pad.cumsum(dim=1) - 1,
        past_key_values=None,
        inputs_embeds=[pref, None],
        use_cache=True,
    )
    state = policy.prepare_state(batch)
    pred = []
    model.denoise_step(
        state=state,
        prefix_pad_masks=pad,
        past_key_values=cache,
        x_t=noise,
        timestep=torch.ones(len(state), device=state.device),
        mode_output=pred,
    )
    assert len(pred) == 1
    return pred[0].sigmoid().cpu().numpy()


def jsonout(name, data):
    out = OUTDIR / name
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temp, out)


@torch.inference_mode()
def run():
    top, train, held, pre = setup()
    cfg = top.policy
    policy = load_base(cfg).eval()
    heads = load_file(CONTROL / "new_heads.safetensors")
    assert tensor_hash(heads) == SIGNATURE
    apply_tensors(policy, heads)
    assert cfg.num_inference_steps == 10 and cfg.n_action_steps == cfg.chunk_size == 50
    cpu_noise = torch.randn(1, 50, cfg.max_action_dim, generator=torch.Generator().manual_seed(417))
    noise = cpu_noise.cuda()
    table = {v["run_uid"]: v for v in sample_table(INDEX)}
    split = json.loads((CONTROL / "protocol.json").read_text())["run_split"]
    run_record = {
        "job": os.environ["SLURM_JOB_ID"],
        "gpu": torch.cuda.get_device_name(),
        "head_sha": SIGNATURE,
        "num_inference_steps_reference": 10,
        "batch_size": 4,
        "threshold": 0.5,
        "noise_seed": 417,
        "noise_sha256": hashlib.sha256(cpu_noise.numpy().tobytes()).hexdigest(),
        "episodes": {},
    }
    start = time.monotonic()
    for role, ds in (("held_out_validation", held), ("training_diagnostic", train)):
        assert set(ds.run_uids) == set(split["evaluation" if role == "held_out_validation" else "train"])
        for part, uid in enumerate(ds.run_uids):
            e = table[uid]
            c, release = boundaries(e)
            frame_ids = np.array(origins(c), dtype=np.int64)
            offset = ds.ends[part - 1] if part else 0
            loader = DataLoader(
                ds,
                batch_size=4,
                num_workers=2,
                prefetch_factor=2,
                multiprocessing_context="spawn",
                sampler=(offset + frame_ids).tolist(),
                collate_fn=lerobot_collate_fn,
            )
            pred = []
            total_direct_error = 0.0
            total_archive_error = 0.0
            full_steps = 0
            single_err = 0.0
            if role == "held_out_validation":
                with np.load(CONTROL / f"mode_{uid[:8]}.npz") as z:
                    assert str(z["signature"]).split("/")[1] == SIGNATURE
                    archived = z["probabilities"][1]
            cursor = 0
            for raw in loader:
                ids = raw["frame_index"].numpy()
                np.testing.assert_array_equal(ids, frame_ids[cursor : cursor + len(ids)])
                cursor += len(ids)
                assert (raw["episode_index"].numpy() == part).all() and set(raw["task"]) == {e["task"]}
                np.testing.assert_array_equal(raw["gripper_hold"][:, 0].numpy(), (ids >= c) & (ids < release))
                b = observed_inputs(raw, pre)
                n = noise.expand(len(ids), -1, -1).contiguous()
                prob = accelerated(policy, b, n)
                assert prob.shape == (len(ids), 50) and np.isfinite(prob).all()
                if role == "held_out_validation":
                    _, ref = policy.predict_action_and_mode_chunk(b, num_steps=10, noise=n.clone())
                    ref = ref.cpu().numpy()
                    total_direct_error = max(total_direct_error, float(np.abs(prob - ref).max()))
                    total_archive_error = max(total_archive_error, float(np.abs(prob - archived[ids]).max()))
                    full_steps += len(ids)
                    np.testing.assert_allclose(prob, ref, rtol=0, atol=5e-5)
                    np.testing.assert_allclose(prob, archived[ids], rtol=0, atol=5e-5)
                    np.testing.assert_array_equal(prob >= 0.5, ref >= 0.5)
                    np.testing.assert_array_equal(prob >= 0.5, archived[ids] >= 0.5)
                else:
                    # Verify any numerically ambiguous cell at the original scalar 10-step API.
                    for j in np.flatnonzero((np.abs(prob - 0.5) <= 5e-5).any(axis=1)):
                        one = observed_inputs(lerobot_collate_fn([ds[offset + int(ids[j])]]), pre)
                        _, ref = policy.predict_action_and_mode_chunk(one, num_steps=10, noise=noise.clone())
                        ref = ref[0].cpu().numpy()
                        single_err = max(single_err, float(np.abs(prob[j] - ref).max()))
                        np.testing.assert_allclose(prob[j], ref, rtol=0, atol=5e-5)
                        prob[j] = ref
                        full_steps += 1
                pred.extend(prob)
            assert cursor == len(frame_ids) == 130
            frame_log = CORPUS / e["root"] / "teacher" / e["episode_uid"] / "frames.jsonl"
            stamps = np.array(
                [json.loads(l)["decision_anchor_ns"] for l in frame_log.read_text().splitlines()],
                dtype=np.int64,
            )
            assert len(stamps) == e["frames"] and np.all(np.diff(stamps) > 0)
            file = OUTDIR / f"scores_{uid[:8]}.npz"
            np.savez_compressed(
                file,
                frame=frame_ids,
                prob=np.array(pred),
                timestamp_ns=stamps,
                signature=np.array(SIGNATURE),
                uid=np.array(uid),
            )
            run_record["episodes"][uid] = {
                "split": role,
                "contact": c,
                "release": release,
                "object": e["object_id"],
                "task": e["task"],
                "origin_count": len(frame_ids),
                "full_10step_origins_checked": full_steps,
                "full_10step_batch_maxerr": total_direct_error,
                "archive_maxerr": total_archive_error,
                "scalar_border_maxerr": single_err,
                "file_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                "wall_elapsed_s": round(time.monotonic() - start, 1),
            }
            jsonout("receipt.json", run_record)
            print(
                role,
                uid[:8],
                "sources",
                len(frame_ids),
                "elapsed_s",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    assert len(run_record["episodes"]) == 10
    print("complete", flush=True)


if __name__ == "__main__":
    run()
