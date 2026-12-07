"""Exchange 580 early bilateral samples between force-matched air and settled bottle frames."""

import gc
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from comparison import HELD, PROCESSORS, apply_tensors, setup, tensor_hash
from concat_model import open_concat_model
from evaluate import observed_inputs
from history_tools import NativeWindows, open_model
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.collate import lerobot_collate_fn
from safetensors.torch import load_file
from trained_history_probe import infer

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "mode_evidence.json"
MATCH = "pairs_air_frame_settled_frame_max_per_finger_delta_N"
BOTTLE = "7816e7b8"
OLDER = slice(-600, -20)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_follow(scores):
    indices = np.flatnonzero(scores < 0.5)
    return int(indices[0]) if len(indices) else None


@torch.inference_mode()
def run():
    frozen = json.loads(FROZEN.read_text())
    pairs = frozen["episodes"][BOTTLE][MATCH]["strict_before_master"]
    uid = next(u for u in HELD if u.startswith(BOTTLE))
    assert len(pairs) == 6 and len({a for a, _, _ in pairs}) == 6
    assert [b for _, b, _ in pairs] == list(range(628, 634))
    cfg, train, ds, pre = setup()
    _, post = make_pre_post_processors(cfg.policy, pretrained_path=PROCESSORS)
    assert cfg.policy.num_inference_steps == 10
    noise = torch.randn(
        1, 50, cfg.policy.max_action_dim, generator=torch.Generator().manual_seed(417)
    ).cuda()
    windows = NativeWindows([uid])
    part = ds.run_uids.index(uid)
    offset = ds.ends[part - 1] if part else 0
    data = {}
    for a, b, _ in pairs:
        for frame in (a, b):
            raw = lerobot_collate_fn([ds[offset + frame]])
            assert raw["frame_index"].item() == frame
            win, ns = windows.get(uid, frame, raw["observation.tactile"][0].numpy())
            assert len(win.values) >= 600 and win.valid_mask.all()
            data[frame] = win, ns, observed_inputs(raw, pre)
    out = {
        "job": os.getenv("SLURM_JOB_ID"),
        "node": os.uname().nodename,
        "device": torch.cuda.get_device_name(),
        "run_uid": uid,
        "noise_seed": 417,
        "threshold": 0.5,
        "denoise_steps": 10,
        "native_intervention_indices": "[-600:-20]",
        "selection_sha256": file_sha(FROZEN),
        "arms": {},
        "rows": [],
    }
    for arm, factory, path, prefix in [
        ("B", open_concat_model, "pi0-b601-history-concat-20261201", "concat"),
        ("C", open_model, "pi0-b601-history-learning-20261201", "history"),
    ]:
        info = frozen["frozen_weights_and_forecasts"][arm]
        folder = HERE.parent / path
        pred = folder / f"{prefix}_{BOTTLE}.npz"
        assert file_sha(pred) == info["predictions"][BOTTLE]
        with np.load(pred, allow_pickle=False) as archive:
            saved = archive["probabilities"]
        model, base = factory(cfg.policy, train.meta.stats)
        wpath = folder / info["file"]
        assert file_sha(wpath) == info["weight_file_sha256"]
        weights = load_file(wpath)
        assert tensor_hash(weights) == info["tensor_signature"]
        apply_tensors(model, weights)
        model.eval()
        out["arms"][arm] = {"base_signature": base, **info}
        for air, settled, max_force_difference in pairs:
            for source, donor in ((air, settled), (settled, air)):
                w, ns, obs = data[source]
                other = data[donor][0]
                delta = abs(w.values[-1] - other.values[-1])
                np.testing.assert_allclose(max(delta), max_force_difference, atol=2e-6)
                _, original = infer(model, obs, w, ns, noise, arm, post)
                _, repeat = infer(model, obs, w, ns, noise, arm, post)
                np.testing.assert_array_equal(repeat, original)
                np.testing.assert_allclose(original, saved[source], atol=5e-5, rtol=0)
                np.testing.assert_array_equal(original >= 0.5, saved[source] >= 0.5)
                v = w.values.copy()
                v[OLDER] = other.values[OLDER]
                np.testing.assert_array_equal(v[-20:], w.values[-20:])
                np.testing.assert_array_equal(v[:-600], w.values[:-600])
                assert not np.array_equal(v, w.values)
                _, swapped = infer(
                    model, obs, replace(w, values=v), ns, noise, arm, post
                )
                assert np.isfinite(swapped).all() and len(swapped) == 50
                diff = swapped - original
                out["rows"].append(
                    {
                        "arm": arm,
                        "source": source,
                        "donor": donor,
                        "source_phase": "air" if source == air else "visually_settled",
                        "source_native_samples": len(v),
                        "donor_native_samples": len(other.values),
                        "pair_current_LR_max_diff_N": float(max(delta)),
                        "older_580_mean_abs_force_difference_by_finger_N": abs(
                            w.values[OLDER] - other.values[OLDER]
                        )
                        .mean(axis=0)
                        .tolist(),
                        "max_archive_error": float(abs(original - saved[source]).max()),
                        "max_same_input_repeat_error": float(
                            abs(original - repeat).max()
                        ),
                        "original_FOLLOW_first": first_follow(original),
                        "swapped_FOLLOW_first": first_follow(swapped),
                        "flipped_offsets": np.flatnonzero(
                            (original >= 0.5) != (swapped >= 0.5)
                        ).tolist(),
                        "P_HOLD_original": original.tolist(),
                        "P_HOLD_swapped": swapped.tolist(),
                        "P_HOLD_repeat": repeat.tolist(),
                        "delta0": float(diff[0]),
                        "delta14": float(diff[14]),
                        "max_abs_50_delta": float(abs(diff).max()),
                    }
                )
        print(arm, "finished", flush=True)
        del model, weights
        gc.collect()
        torch.cuda.empty_cache()
    assert len(out["rows"]) == 24
    path = HERE / "history_intervention.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


if __name__ == "__main__":
    run()
