"""Replay one unseen B601 run with the freshly trained seven-joint, no-touch policy."""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from comparison import (
    HELD,
    HORIZON,
    INDEX,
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
from lerobot.utils.collate import lerobot_collate_fn
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from no_tactile import load_no_tactile, no_tactile_inputs

HERE = Path(__file__).resolve().parent
TOL = 5e-5


def predict(policy, obs, noise, steps):
    count = obs["observation.state"].shape[0]
    action, mode = policy.predict_action_and_mode_chunk(
        obs, noise=noise.expand(count, -1, -1).contiguous().clone(), num_steps=steps
    )
    assert mode.shape == (count, HORIZON) and torch.isfinite(mode).all()
    return action, mode.cpu().numpy()


def blind_inputs(policy, raw, pre):
    obs = no_tactile_inputs(raw, pre)
    assert "observation.tactile" not in obs and "tactile_history_token" not in obs
    norm_state = obs["observation.state"]
    assert norm_state.ndim == 2 and norm_state.shape[-1] == 7
    padded = policy.prepare_state(obs)
    assert padded.shape == (len(norm_state), policy.config.max_state_dim)
    torch.testing.assert_close(padded[:, :7], norm_state, rtol=0, atol=0)
    assert torch.count_nonzero(padded[:, 7:]).item() == 0
    return obs


def verify_force_invariance(policy, raw, pre, noise, reference):
    # Keep images, seven joints, language, and noise fixed. Poison the two real
    # tactile values and introduce a fake history at the raw-data boundary.
    altered = dict(raw)
    altered["observation.tactile"] = torch.full_like(
        raw["observation.tactile"], float("nan")
    )
    altered["tactile_history_token"] = torch.full((1, 1024), float("nan"))
    altered["sensor_windows"] = {"poison": float("nan")}
    obs = blind_inputs(policy, altered, pre)
    changed_action, changed_mode = predict(policy, obs, noise, 10)
    original_action, original_mode = reference
    torch.testing.assert_close(changed_action, original_action, rtol=0, atol=0)
    np.testing.assert_array_equal(changed_mode, original_mode)
    return float(np.max(np.abs(changed_mode - original_mode)))


def save_progress(path, uid, signature, probabilities, truth):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(
            stream,
            probabilities=probabilities,
            truth=truth,
            run_uid=np.array(uid),
            signature=np.array(signature),
        )
    os.replace(tmp, path)


def load_progress(path, uid, signature, pred, truth, expected_truth):
    if not path.exists():
        return 0
    with np.load(path) as saved:
        assert str(saved["run_uid"]) == uid and str(saved["signature"]) == signature
        p, labels = saved["probabilities"], saved["truth"]
        n = len(labels)
        assert n <= len(truth) and p.shape == (n, HORIZON)
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        np.testing.assert_array_equal(labels, expected_truth[:n])
        pred[:n], truth[:n] = p, labels
    return n


@torch.inference_mode()
def replay(which, batch_size, workers):
    assert batch_size > 0 and workers >= 0
    uid = next(x for x in HELD if x.startswith(which))
    top, _, ds, pre = setup()
    part = ds.run_uids.index(uid)
    offset = int(ds.ends[part - 1]) if part else 0
    entry = next(e for e in sample_table(INDEX) if e["run_uid"] == uid)
    n = entry["frames"]
    start, release = boundaries(entry)
    expected_truth = (np.arange(n) >= start) & (np.arange(n) < release)

    noise = torch.randn(
        1,
        HORIZON,
        top.policy.max_action_dim,
        generator=torch.Generator().manual_seed(417),
    ).cuda()
    anchors = {0, start, (start + release) // 2, release - 1, release, n - 1}
    checks = []

    def one_frame(i):
        raw = lerobot_collate_fn([ds[offset + i]])
        assert int(raw["frame_index"][0]) == i and int(raw["episode_index"][0]) == part
        assert raw["task"][0] == entry["task"]
        return raw

    # Verify the shared visual/state preprocessing, normalization and weights on
    # the archived current-force arm BEFORE loading the separate no-touch policy.
    with np.load(CONTROL / f"mode_{which}.npz") as old:
        control = old["probabilities"][1]
        np.testing.assert_array_equal(old["truth"], expected_truth)
    original = json.loads((CONTROL / "new_train.json").read_text())
    baseline = load_base(top.policy).eval()
    initial = tensor_hash(learned_tensors(baseline))
    assert initial == original["initial_parameter_sha"]
    base_params = load_file(CONTROL / "new_heads.safetensors")
    assert tensor_hash(base_params) == original["final_parameter_sha"]
    apply_tensors(baseline, base_params)
    for i in sorted(anchors):
        raw = one_frame(i)
        _, p = predict(baseline, observed_inputs(raw, pre), noise, 10)
        delta = float(np.max(abs(p[0] - control[i])))
        assert delta < TOL and (p[0, 0] >= 0.5) == (control[i, 0] >= 0.5), (i, delta)
        checks.append(
            {"arm": "archived_current_force", "frame": i, "max_abs_all_50": delta}
        )
    del baseline, base_params, control
    gc.collect()
    torch.cuda.empty_cache()

    policy = load_no_tactile(top.policy).eval()
    record = json.loads((HERE / "training.json").read_text())
    assert record["updates"] == STEPS and record["common_base_initial_sha"] == initial
    assert tensor_hash(learned_tensors(policy)) == initial
    heads = load_file(HERE / "no_tactile_heads.safetensors")
    signature = tensor_hash(heads)
    assert record["head_signature"] == signature
    apply_tensors(policy, heads)

    path = HERE / f"no_tactile_{which}.npz"
    pred = np.empty((n, HORIZON), np.float32)
    truth = np.empty(n, bool)
    done = load_progress(path, uid, signature, pred, truth, expected_truth)
    resumed = last_save = done
    if resumed:
        anchors.add(resumed - 1)
    started = time.monotonic()
    print(
        "No-touch replay",
        which,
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
        for raw in loader:
            ids = raw["frame_index"].numpy().astype(int)
            np.testing.assert_array_equal(ids, np.arange(done, done + len(ids)))
            assert np.all(raw["episode_index"].numpy() == part) and set(
                raw["task"]
            ) == {entry["task"]}
            target = raw["gripper_hold"][:, 0].numpy()
            np.testing.assert_array_equal(target, expected_truth[ids])
            _, p = predict(policy, blind_inputs(policy, raw, pre), noise, 1)
            pred[ids], truth[ids] = p, target
            done += len(ids)
            if done - last_save >= 128 or done == n:
                save_progress(path, uid, signature, pred[:done], truth[:done])
                print(
                    which,
                    "frames",
                    done,
                    "/",
                    n,
                    "elapsed_s",
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
                last_save = done

    # Refine each threshold-near horizon at the original public single-observation
    # ten-denoise decision, including any at which only a future forecast is close.
    anchors.update(np.where(np.min(abs(pred - 0.5), axis=1) <= TOL)[0].tolist())
    poison_checks = []
    for i in sorted(anchors):
        raw = one_frame(i)
        result = predict(policy, blind_inputs(policy, raw, pre), noise, 10)
        p = result[1][0]
        delta = float(np.abs(p - pred[i]).max())
        assert delta < TOL, (i, delta)
        checks.append(
            {"arm": "no_tactile_full_ten_steps", "frame": i, "max_abs_all_50": delta}
        )
        pred[i] = p
        if i in {start, (start + release) // 2, release}:
            poison_checks.append(
                verify_force_invariance(policy, raw, pre, noise, result)
            )

    assert done == n and len(poison_checks) == 3
    np.testing.assert_array_equal(truth, expected_truth)
    save_progress(path, uid, signature, pred, truth)
    save_csv(HERE / f"numerical_checks_{which}.csv", checks)
    save_json(
        HERE / f"evaluation_{which}.json",
        {
            "frames": n,
            "run_uid": uid,
            "head_signature": signature,
            "resumed_from": resumed,
            "max_reference_delta": max(q["max_abs_all_50"] for q in checks),
            "checks": len(checks),
            "force_invariance_checks": len(poison_checks),
            "force_invariance_max_abs": max(poison_checks),
            "force_invariance_scope": "all seven predicted actions across 50 steps and all 50 modes bitwise unchanged",
            "force_invariance_frames": [start, (start + release) // 2, release],
            "threshold": 0.5,
            "batch": batch_size,
            "workers": workers,
            "compute_gpu": torch.cuda.get_device_name(),
            "job": os.environ.get("SLURM_JOB_ID"),
            "node": os.uname().nodename,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uid", choices=[u[:8] for u in HELD])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    replay(args.uid, args.batch, args.workers)
