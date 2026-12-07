"""Replay the state-concatenated history arm at every held-out frame and on the 50-step queue."""

import argparse
import gc
import json
import os
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from comparison import (
    CORPUS,
    HELD,
    HORIZON,
    INDEX,
    PROCESSORS,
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
from comparison import (
    OUT as CONTROL,
)
from evaluate import observed_inputs
from history_tools import NativeWindows
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.collate import lerobot_collate_fn
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from concat_model import open_concat_model, with_concat_history

HERE = Path(__file__).resolve().parent
HISTORY = CONTROL.parent / "pi0-b601-history-learning-20261201"
JOINT = CONTROL.parent / "b601-execution-replay-20261201"
TOL = 5e-5
JOINT_NAMES = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_yaw.pos",
    "wrist_roll.pos",
    "gripper.pos",
]


def save_npz(path, **data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **data)
    os.replace(tmp, path)


def full_prediction(policy, obs, noise, steps):
    count = len(obs["observation.state"])
    actions, modes = policy.predict_action_and_mode_chunk(
        obs, noise=noise.expand(count, -1, -1).contiguous().clone(), num_steps=steps
    )
    assert actions.shape == (count, HORIZON, 7) and modes.shape == (count, HORIZON)
    assert torch.isfinite(actions).all() and torch.isfinite(modes).all()
    return actions, modes.cpu().numpy()


def prepare(policy, uid, windows, raw, pre):
    obs = observed_inputs(raw, pre)
    pieces, nvalid, enabled = [], [], []
    for j, i in enumerate(raw["frame_index"].tolist()):
        window, anchor = windows.get(uid, int(i), raw["observation.tactile"][j].numpy())
        encoded = policy.history_encoder(window, anchor)
        pieces.append(encoded)
        nvalid.append(int(window.valid_mask.sum()))
        enabled.append(encoded is not None)
    return with_concat_history(obs, pieces), nvalid, enabled


def get_frame(ds, offset, part, task, i):
    raw = lerobot_collate_fn([ds[offset + i]])
    assert int(raw["frame_index"][0]) == i and int(raw["episode_index"][0]) == part
    assert list(raw["task"]) == [task]
    return raw


def archived_check(cfg, frame, anchors, uid8, control, noise, pre, post, receipt):
    # Actual saved A weights pass through the same images, stats, ten-step predictor and degree conversion.
    policy = load_base(cfg).eval()
    base_sig = tensor_hash(learned_tensors(policy))
    info = json.loads((CONTROL / "new_train.json").read_text())
    assert base_sig == info["initial_parameter_sha"]
    weights = load_file(CONTROL / "new_heads.safetensors")
    assert tensor_hash(weights) == info["final_parameter_sha"]
    apply_tensors(policy, weights)
    with np.load(JOINT / f"joint_{uid8}.npz", allow_pickle=False) as old:
        q_saved = old["current"]
        assert list(old["joint_names"]) == JOINT_NAMES
        np.testing.assert_array_equal(
            old["source_frame"], np.arange(len(q_saved)) // HORIZON * HORIZON
        )
    max_degree_error = 0.0
    for i in sorted(anchors.union({0, 500, 650})):
        a, p = full_prediction(policy, observed_inputs(frame(i), pre), noise, 10)
        delta = float(np.abs(p[0] - control[i]).max())
        assert delta < TOL
        receipt.append(
            {"arm": "archived_A_vs_public", "frame": i, "max_abs_all_50": delta}
        )
        if i in (0, 500, 650):
            q = post(a).detach().cpu().numpy()[0]
            length = min(HORIZON, len(q_saved) - i)
            error = float(np.abs(q[:length] - q_saved[i : i + length]).max())
            assert error < 2e-3, (i, error)
            max_degree_error = max(max_degree_error, error)
    return base_sig, max_degree_error


def verify_queue(policy, obs, noise, expected):
    # Re-run the actual action-only synchronous API with the same flow noise.
    policy.reset()
    fixed = partial(policy.predict_action_chunk, noise=noise.clone(), num_steps=10)
    with patch.object(policy, "predict_action_chunk", side_effect=fixed) as refill:
        block = [policy.select_action(obs)]
        for _ in range(1, HORIZON):
            block.append(policy.select_action({}))
        assert refill.call_count == 1
    torch.testing.assert_close(
        torch.stack(block, dim=1), expected, rtol=1e-5, atol=1e-5
    )


@torch.inference_mode()
def replay(uid8, batch_size, workers):
    assert batch_size > 0 and workers >= 0
    uid = next(x for x in HELD if x.startswith(uid8))
    top, train, ds, pre = setup()
    cfg = top.policy
    assert cfg.chunk_size == cfg.n_action_steps == HORIZON == 50
    assert cfg.rtc_config is None and cfg.num_inference_steps == 10
    _, post = make_pre_post_processors(cfg, pretrained_path=PROCESSORS)
    noise = torch.randn(
        1, HORIZON, cfg.max_action_dim, generator=torch.Generator().manual_seed(417)
    ).cuda()
    entry = next(e for e in sample_table(INDEX) if e["run_uid"] == uid)
    names = json.loads((CORPUS / entry["root"] / "meta/info.json").read_text())[
        "features"
    ]["action"]["names"]
    assert names == JOINT_NAMES
    before, release = boundaries(entry)
    n = entry["frames"]
    truth = (np.arange(n) >= before) & (np.arange(n) < release)
    part = ds.run_uids.index(uid)
    frame = partial(
        get_frame, ds, ds.ends[part - 1] if part else 0, part, entry["task"]
    )
    offset = ds.ends[part - 1] if part else 0
    anchors = {0, before, (before + release) // 2, release - 1, release, n - 1}
    checks = []
    with np.load(CONTROL / f"mode_{uid8}.npz", allow_pickle=False) as a:
        current = a["probabilities"][1]
        np.testing.assert_array_equal(truth, a["truth"])
    with np.load(HISTORY / f"history_{uid8}.npz", allow_pickle=False) as c:
        valid_ref = c["valid_samples"]
        active_ref = c["history_active"]
        np.testing.assert_array_equal(truth, c["truth"])
    base, degree_error = archived_check(
        cfg, frame, anchors, uid8, current, noise, pre, post, checks
    )
    gc.collect()
    torch.cuda.empty_cache()
    policy, common = open_concat_model(cfg, train.meta.stats)
    assert common == base
    record = json.loads((HERE / "training.json").read_text())
    assert record["updates"] == STEPS and record["common_base_initial_sha"] == base
    params = load_file(HERE / "b_heads.safetensors")
    sig = tensor_hash(params)
    assert sig == record["head_signature"]
    apply_tensors(policy, params)
    policy.eval()
    wins = NativeWindows([uid])
    path = HERE / f"concat_{uid8}.npz"
    preds = np.empty((n, HORIZON), np.float32)
    valid = np.zeros(n, np.int32)
    active = np.zeros(n, bool)
    done = 0
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            assert str(z["signature"]) == sig and str(z["run_uid"]) == uid
            done = len(z["truth"])
            assert 0 <= done <= n
            np.testing.assert_array_equal(z["truth"], truth[:done])
            preds[:done] = z["probabilities"]
            valid[:done] = z["valid_samples"]
            active[:done] = z["history_active"]
            assert np.isfinite(preds[:done]).all()
            np.testing.assert_array_equal(valid[:done], valid_ref[:done])
            np.testing.assert_array_equal(active[:done], active_ref[:done])

    def snapshot(count):
        save_npz(
            path,
            probabilities=preds[:count],
            truth=truth[:count],
            run_uid=np.array(uid),
            signature=np.array(sig),
            valid_samples=valid[:count],
            history_active=active[:count],
        )

    resumed = last_saved = done
    if resumed:
        anchors.add(resumed - 1)
    print(
        "Concat replay",
        uid8,
        "from",
        done,
        "on",
        torch.cuda.get_device_name(),
        flush=True,
    )
    if done < n:
        extra = (
            {"multiprocessing_context": "spawn", "prefetch_factor": 1}
            if workers
            else {}
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            sampler=range(offset + done, offset + n),
            collate_fn=lerobot_collate_fn,
            num_workers=workers,
            **extra,
        )
        start_time = time.monotonic()
        for raw in loader:
            ids = raw["frame_index"].numpy().astype(int)
            np.testing.assert_array_equal(ids, np.arange(done, done + len(ids)))
            assert np.all(raw["episode_index"].numpy() == part) and set(
                raw["task"]
            ) == {entry["task"]}
            np.testing.assert_array_equal(raw["gripper_hold"][:, 0].numpy(), truth[ids])
            obs, counts, enabled = prepare(policy, uid, wins, raw, pre)
            valid[ids] = counts
            active[ids] = enabled
            np.testing.assert_array_equal(valid[ids], valid_ref[ids])
            np.testing.assert_array_equal(active[ids], active_ref[ids])
            _, prob = full_prediction(policy, obs, noise, 1)
            preds[ids] = prob
            done += len(ids)
            if done - last_saved >= 128 or done == n:
                snapshot(done)
                print(
                    uid8,
                    "frames",
                    done,
                    "/",
                    n,
                    "elapsed",
                    round(time.monotonic() - start_time, 1),
                    flush=True,
                )
                last_saved = done
    assert done == n and np.isfinite(preds).all()
    # The mode logits are read at the first denoise step. Verify all ambiguous horizons at native ten-step inference.
    anchors.update(np.flatnonzero(np.min(np.abs(preds - 0.5), axis=1) <= TOL).tolist())
    refills = set(range(0, n, HORIZON))
    anchors.update(refills)
    queued = np.empty((n, 7), np.float32)
    for i in sorted(anchors):
        obs, count, enabled = prepare(policy, uid, wins, frame(i), pre)
        assert count == [valid[i]] and enabled == [active[i]]
        a, p = full_prediction(policy, obs, noise, 10)
        if i in (0, 500, 650):
            verify_queue(policy, obs, noise, a)
        delta = float(np.abs(preds[i] - p[0]).max())
        assert delta < TOL, (i, delta)
        checks.append({"arm": "concat_ten_vs_one", "frame": i, "max_abs_all_50": delta})
        preds[i] = p[0]
        if i in refills:
            stop = min(n, i + HORIZON)
            q = post(a).detach().cpu().numpy()[0]
            queued[i:stop] = q[: stop - i]
    assert np.isfinite(queued).all() and len(refills) == 27
    snapshot(n)
    save_npz(
        HERE / f"joint_concat_{uid8}.npz",
        concat=queued,
        source_frame=np.arange(n) // HORIZON * HORIZON,
        joint_names=np.array(names),
        run_uid=np.array(uid),
        signature=np.array(sig),
    )
    save_csv(HERE / f"numerical_checks_{uid8}.csv", checks)
    save_json(
        HERE / f"evaluation_{uid8}.json",
        {
            "frames": n,
            "run_uid": uid,
            "head_signature": sig,
            "common_base_initial_sha": base,
            "resumed_from": resumed,
            "max_reference_delta": max(c["max_abs_all_50"] for c in checks),
            "archived_control_max_abs_joint_degrees": degree_error,
            "checks": len(checks),
            "active": int(active.sum()),
            "batch": batch_size,
            "workers": workers,
            "threshold": 0.5,
            "denoise_steps": 10,
            "noise_seed": 417,
            "full_joint_refills": len(refills),
            "select_action_equivalence_anchors": [0, 500, 650],
            "refill_frames": sorted(refills),
            "archive_history_sample_counts_and_masks_exact": True,
            "compute_gpu": torch.cuda.get_device_name(),
            "node": os.uname().nodename,
            "job": os.getenv("SLURM_JOB_ID"),
        },
    )
    print(
        "Completed",
        uid8,
        n,
        "frames and",
        len(refills),
        "full joint blocks",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("uid", choices=[u[:8] for u in HELD])
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    replay(args.uid, args.batch, args.workers)
