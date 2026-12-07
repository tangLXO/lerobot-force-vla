"""Repeat the frozen four-frame history intervention on trained B/C, leaving sample times and the latest 20 pairs intact."""

import gc
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from comparison import HELD, PROCESSORS, apply_tensors, setup, tensor_hash
from evaluate import observed_inputs
from history_tools import NativeWindows, open_model
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.collate import lerobot_collate_fn
from safetensors.torch import load_file

from check_mode_freshness import FRAMES, HISTORY
from concat_model import open_concat_model, with_concat_history

HERE = Path(__file__).resolve().parent


def infer(policy, original_obs, win, ns, noise, arm, post):
    feature = policy.history_encoder(win, ns)
    assert feature is not None
    kwargs = {"noise": noise.clone(), "num_steps": 10}
    obs = original_obs
    if arm == "B":
        obs = with_concat_history(obs, feature)
    else:
        kwargs["tactile_history_token"] = feature
    act, prob = policy.predict_action_and_mode_chunk(obs, **kwargs)
    return post(act).detach().cpu().numpy()[0], prob.detach().cpu().numpy()[0]


@torch.inference_mode()
def run():
    cfg, train, ds, pre = setup()
    _, post = make_pre_post_processors(cfg.policy, pretrained_path=PROCESSORS)
    noise = torch.randn(
        1, 50, cfg.policy.max_action_dim, generator=torch.Generator().manual_seed(417)
    ).cuda()
    windows = NativeWindows(HELD)
    data = {}
    timing = json.loads((HERE / "timed_mode_freshness.json").read_text())
    for uid in HELD:
        idx = ds.run_uids.index(uid)
        offset = ds.ends[idx - 1] if idx else 0
        for frame in FRAMES[uid[:8]]:
            raw = lerobot_collate_fn([ds[offset + frame]])
            assert raw["frame_index"].item() == frame
            win, ns = windows.get(uid, frame, raw["observation.tactile"][0].numpy())
            assert len(win.values) == 600 and win.valid_mask.all()
            data[uid, frame] = (win, ns, observed_inputs(raw, pre))
    records = []
    for arm, factory, folder, filename in (
        ("B", open_concat_model, HERE, "b_heads.safetensors"),
        ("C", open_model, HISTORY, "history_heads.safetensors"),
    ):
        policy, _ = factory(cfg.policy, train.meta.stats)
        policy.eval()
        weights = load_file(folder / filename)
        assert (
            tensor_hash(weights)
            == json.loads((folder / "training.json").read_text())["head_signature"]
        )
        apply_tensors(policy, weights)
        for (uid, frame), (win, ns, obs) in data.items():
            other = next(
                o for (u, f), (o, _, _) in data.items() if u == uid and f != frame
            )
            orig, hold = infer(policy, obs, win, ns, noise, arm, post)
            ref = next(
                r
                for r in timing["outputs"]
                if r["arm"] == arm and r["run_uid"] == uid and r["frame"] == frame
            )
            np.testing.assert_allclose(orig, ref["joint_goals_deg"], atol=2e-3, rtol=0)
            np.testing.assert_allclose(hold, ref["p_hold"], atol=5e-5, rtol=0)
            for condition, prefix in (
                ("repeat", win.values[:-20]),
                ("exchange", other.values[:-20]),
                ("reverse", win.values[:-20][::-1]),
            ):
                v = win.values.copy()
                v[:-20] = prefix
                np.testing.assert_array_equal(v[-20:], win.values[-20:])
                assert np.array_equal(v, win.values) == (condition == "repeat")
                new, q = infer(
                    policy, obs, replace(win, values=v), ns, noise, arm, post
                )
                if condition == "repeat":
                    np.testing.assert_array_equal(new, orig)
                    np.testing.assert_array_equal(q, hold)
                records.append(
                    {
                        "arm": arm,
                        "run_uid": uid,
                        "frame": frame,
                        "condition": condition,
                        "max_abs_six_arm_deg": float(
                            abs(new[:, :6] - orig[:, :6]).max()
                        ),
                        "max_abs_gripper_deg": float(abs(new[:, 6] - orig[:, 6]).max()),
                        "max_abs_p_hold": float(abs(q - hold).max()),
                        "n_mode_threshold_flips": int(
                            np.count_nonzero((q >= 0.5) != (hold >= 0.5))
                        ),
                        "current_mode_flipped": bool((q[0] >= 0.5) != (hold[0] >= 0.5)),
                    }
                )
        del policy, weights
        gc.collect()
        torch.cuda.empty_cache()
    (HERE / "trained_history_probe.json").write_text(
        json.dumps(
            {
                "job": os.getenv("SLURM_JOB_ID"),
                "fixed_noise": 417,
                "n_early_pairs": 580,
                "n_recent_pairs_held_fixed": 20,
                "records": records,
            },
            indent=2,
        )
        + "\n"
    )
    for arm in ("B", "C"):
        changed = [
            r for r in records if r["condition"] == "exchange" and r["arm"] == arm
        ]
        print(
            arm,
            "mode readout changed",
            sum(r["max_abs_p_hold"] > 0 for r in changed),
            "/ 4",
            "threshold flips current",
            sum(r["current_mode_flipped"] for r in changed),
            flush=True,
        )


if __name__ == "__main__":
    run()
