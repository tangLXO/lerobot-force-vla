"""Whole-run replay of the trained history model against archived current-force predictions."""

import argparse
import json
import os
import time

import numpy as np
import torch
from comparison import (
    HELD,
    HORIZON,
    INDEX,
    apply_tensors,
    boundaries,
    learned_tensors,
    sample_table,
    save_csv,
    save_json,
    setup,
    tensor_hash,
)
from evaluate import observed_inputs
from lerobot.utils.collate import lerobot_collate_fn
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from history_tools import CONTROL, HERE, NativeWindows, open_model


def predict(policy, batch, tokens, noise, steps):
    count = len(tokens)
    result = np.empty((count, HORIZON), dtype=np.float32)
    for active in (False, True):
        selected = [j for j, z in enumerate(tokens) if (z is not None) == active]
        if not selected:
            continue
        if len(selected) == count:
            subset = batch
        else:
            subset = {
                k: (
                    v[selected]
                    if isinstance(v, torch.Tensor) and v.ndim and v.shape[0] == count
                    else v
                )
                for k, v in batch.items()
            }
        args = {
            "noise": noise.expand(len(selected), -1, -1).contiguous().clone(),
            "num_steps": steps,
        }
        if active:
            args["tactile_history_token"] = torch.cat(
                [tokens[j] for j in selected], dim=0
            )
        _, prob = policy.predict_action_and_mode_chunk(subset, **args)
        result[selected] = prob.cpu().numpy()
    assert np.isfinite(result).all()
    return result


def save_work(path, probs, truth, counts, active, signature):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(
            f,
            probabilities=probs,
            truth=truth,
            valid_samples=counts,
            history_active=active,
            signature=np.array(signature),
        )
    os.replace(temp, path)


@torch.inference_mode()
def replay(which, batch_size):
    uid = next(x for x in HELD if x.startswith(which))
    top, train, ds, pre = setup()
    policy, _ = open_model(top.policy, train.meta.stats)
    policy.eval()
    baseline = load_file(CONTROL / "new_heads.safetensors")
    previous = json.loads((CONTROL / "new_train.json").read_text())
    assert tensor_hash(baseline) == previous["final_parameter_sha"]
    baseline_with_encoder = learned_tensors(policy)
    baseline_with_encoder.update(baseline)
    apply_tensors(policy, baseline_with_encoder)
    archive = np.load(CONTROL / f"mode_{which}.npz")
    control = archive["probabilities"][1]
    model_file = HERE / "history_heads.safetensors"
    params = load_file(model_file)
    signature = tensor_hash(params)
    assert (
        signature == json.loads((HERE / "training.json").read_text())["head_signature"]
    )
    part = ds.run_uids.index(uid)
    offset = ds.ends[part - 1] if part else 0
    entry = next(e for e in sample_table(INDEX) if e["run_uid"] == uid)
    n = entry["frames"]
    start, release = boundaries(entry)
    noise = torch.randn(
        1,
        HORIZON,
        top.policy.max_action_dim,
        generator=torch.Generator().manual_seed(417),
    ).cuda()
    checks = []
    for k in (0, start, (start + release) // 2, release - 1, release, n - 1):
        raw = lerobot_collate_fn([ds[offset + k]])
        assert int(raw["frame_index"][0]) == k
        p = predict(policy, observed_inputs(raw, pre), [None], noise, 10)[0]
        delta = float(np.max(abs(p - control[k])))
        assert delta < 5e-5 and (p[0] >= 0.5) == (control[k, 0] >= 0.5), (k, delta)
        checks.append({"arm": "current-only", "frame": k, "max_abs_all_50": delta})
    apply_tensors(policy, params)
    wins = NativeWindows([uid])
    path = HERE / f"history_{which}.npz"
    pred = np.empty((n, HORIZON), np.float32)
    truth = np.empty(n, bool)
    samples = np.empty(n, np.int32)
    used = np.empty(n, bool)
    done = 0
    if path.exists():
        with np.load(path) as saved:
            assert str(saved["signature"]) == signature
            done = len(saved["truth"])
            pred[:done] = saved["probabilities"]
            truth[:done] = saved["truth"]
            samples[:done] = saved["valid_samples"]
            used[:done] = saved["history_active"]
    resumed = done
    print(
        "History replay",
        which,
        "starting at",
        done,
        "on",
        torch.cuda.get_device_name(),
        flush=True,
    )
    if done < n:
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            sampler=range(offset + done, offset + n),
            collate_fn=lerobot_collate_fn,
            num_workers=0,
        )
        saved_at = done
        start_time = time.monotonic()
        for raw in loader:
            ids = raw["frame_index"].numpy().astype(int)
            count = len(ids)
            np.testing.assert_array_equal(ids, np.arange(done, done + count))
            assert np.all(raw["episode_index"].numpy() == part) and set(
                raw["task"]
            ) == {entry["task"]}
            obs = observed_inputs(raw, pre)
            tokens = []
            for j, k in enumerate(ids):
                w, anchor = wins.get(uid, int(k), raw["observation.tactile"][j].numpy())
                tok = policy.history_encoder(w, anchor)
                tokens.append(tok)
                samples[k] = int(w.valid_mask.sum())
                used[k] = tok is not None
            target = raw["gripper_hold"][:, 0].numpy()
            np.testing.assert_array_equal(target, (ids >= start) & (ids < release))
            result = predict(policy, obs, tokens, noise, 1)
            pred[ids] = result
            truth[ids] = target
            if done == resumed:
                # Reloading a scalar frame also checks the startup mixed-mask grouping in a real batch.
                rr = lerobot_collate_fn([ds[offset + done]])
                single = predict(
                    policy, observed_inputs(rr, pre), [tokens[0]], noise, 10
                )[0]
                delta = float(np.max(abs(single - pred[done])))
                assert delta < 5e-5, (done, delta)
                checks.append(
                    {"arm": "history", "frame": done, "max_abs_all_50": delta}
                )
                pred[done] = single
            done += count
            if done - saved_at >= 128 or done == n:
                save_work(
                    path,
                    pred[:done],
                    truth[:done],
                    samples[:done],
                    used[:done],
                    signature,
                )
                saved_at = done
                print(
                    which,
                    "frames",
                    done,
                    "/",
                    n,
                    "elapsed",
                    round(time.monotonic() - start_time, 1),
                    flush=True,
                )
    anchors = {0, start, (start + release) // 2, release - 1, release, n - 1}
    # Use the full public path for any threshold-near current or future prediction.
    anchors.update(np.where(np.min(abs(pred - 0.5), axis=1) <= 5e-5)[0].tolist())
    for k in sorted(anchors):
        raw = lerobot_collate_fn([ds[offset + k]])
        w, a = wins.get(uid, k, raw["observation.tactile"][0].numpy())
        tok = policy.history_encoder(w, a)
        p = predict(policy, observed_inputs(raw, pre), [tok], noise, 10)[0]
        delta = float(abs(p - pred[k]).max())
        assert delta < 5e-5, (k, delta)
        checks.append({"arm": "history", "frame": k, "max_abs_all_50": delta})
        pred[k] = p
    np.testing.assert_array_equal(truth, archive["truth"])
    assert done == n
    save_work(path, pred, truth, samples, used, signature)
    save_csv(HERE / f"numerical_checks_{which}.csv", checks)
    save_json(
        HERE / f"evaluation_{which}.json",
        dict(
            frames=n,
            run_uid=uid,
            active=int(used.sum()),
            resumed_from=resumed,
            head_signature=signature,
            max_reference_delta=max(r["max_abs_all_50"] for r in checks),
            checks=len(checks),
            batch=batch_size,
            compute_gpu=torch.cuda.get_device_name(),
            job=os.environ.get("SLURM_JOB_ID"),
            node=os.uname().nodename,
            standard="same public predictor with first denoise mode readout; checked against ten denoise steps and original current-only checkpoint",
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("uid", choices=[u[:8] for u in HELD])
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()
    replay(args.uid, args.batch)
