"""Time original-stamped joint-and-mode responses for trained A/B/C on four held-out B601 observations."""

import argparse
import csv
import gc
import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / "pi0-b601-release-sampling-20261201"
HISTORY = HERE.parent / "pi0-b601-history-learning-20261201"
OUTPUT = HERE / "timed_mode_freshness.json"
FRAMES = {"7816e7b8": (522, 656), "9d6d8602": (567, 682)}
NFRAMES = {"7816e7b8": 1328, "9d6d8602": 1339}
NREPEATS = 2
HORIZON = 50


def save(report):
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temp, OUTPUT)


def check_archives(report, *, allow_pending_b=False):
    checks = []
    cache = {}
    for rec in report["outputs"]:
        arm, uid, frame = rec["arm"], rec["run_uid"][:8], rec["frame"]
        path = {
            "A": CONTROL / f"mode_{uid}.npz",
            "B": HERE / f"concat_{uid}.npz",
            "C": HISTORY / f"history_{uid}.npz",
        }[arm]
        if (arm, uid) not in cache:
            if not path.is_file() and allow_pending_b and arm == "B":
                cache[arm, uid] = None
            else:
                with np.load(path, allow_pickle=False) as z:
                    p = z["probabilities"][1] if arm == "A" else z["probabilities"]
                    if len(p) < NFRAMES[uid] and allow_pending_b and arm == "B":
                        cache[arm, uid] = None
                    else:
                        assert p.shape == (NFRAMES[uid], HORIZON)
                        cache[arm, uid] = (p, z["truth"])
        entry = {"arm": arm, "run_uid": rec["run_uid"], "frame": frame}
        if cache[arm, uid] is None:
            checks.append(entry | {"status": "awaiting_full_B_replay"})
            continue
        pred, truth = cache[arm, uid]
        actual = np.asarray(rec["p_hold"], dtype=np.float32)
        error = float(np.max(abs(actual - pred[frame])))
        assert bool(truth[frame]) == rec["teacher_hold_now"] and error < 5e-5
        np.testing.assert_array_equal(actual >= 0.5, pred[frame] >= 0.5)
        checks.append(entry | {"status": "verified", "max_abs_over_50": error})
    assert len(checks) == 12
    report["archive_validation"] = checks
    report["all_full_replays_verified"] = all(r["status"] == "verified" for r in checks)
    return report


def schedule_at_response(offsets_ns, elapsed_ns, ttl_ms):
    """Earliest future tick on the actual decision grid compatible with response arrival and source age."""
    limit_ns = round(ttl_ms * 1e6)
    slot = int(np.searchsorted(offsets_ns, elapsed_ns, side="left"))
    valid = slot < len(offsets_ns) and offsets_ns[slot] <= limit_ns
    return elapsed_ns <= limit_ns, slot if valid else None


def run():
    import torch
    from comparison import (
        CORPUS,
        HELD,
        INDEX,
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
    from safetensors.torch import load_file

    from concat_model import open_concat_model, with_concat_history

    top, train, held, pre = setup()
    cfg = top.policy
    assert (
        cfg.num_inference_steps == 10
        and cfg.chunk_size == cfg.n_action_steps == HORIZON
    )
    _, post = make_pre_post_processors(cfg, pretrained_path=PROCESSORS)
    noise = torch.randn(
        1, HORIZON, cfg.max_action_dim, generator=torch.Generator().manual_seed(417)
    ).cuda()
    windows = NativeWindows(HELD)
    entries = {e["run_uid"]: e for e in sample_table(INDEX)}
    with (CONTROL / "timelines.csv").open(encoding="utf-8-sig", newline="") as f:
        raw_times = list(csv.DictReader(f))
    samples = []
    for uid in HELD:
        e = entries[uid]
        part = held.run_uids.index(uid)
        data_offset = held.ends[part - 1] if part else 0
        rows = [row for row in raw_times if row["run_uid"] == uid]
        anchors = np.array([int(r["anchor_ns"]) for r in rows], dtype=np.int64)
        assert len(rows) == NFRAMES[uid[:8]] and np.all(np.diff(anchors) > 0)
        meta_path = (
            CORPUS / e["root"] / "meta/teacher_episodes" / f"{e['episode_uid']}.json"
        )
        runtime = json.loads(meta_path.read_text(encoding="utf-8-sig"))["provenance"][
            "run_config"
        ]["runtime"]
        ttl_ms = float(runtime["command_ttl_ms"])
        assert ttl_ms == 200 and float(runtime["control_hz"]) == 50
        for frame in FRAMES[uid[:8]]:
            raw = lerobot_collate_fn([held[data_offset + frame]])
            assert int(raw["frame_index"][0]) == frame and raw["task"] == [e["task"]]
            assert all(
                not val.is_cuda for val in raw.values() if isinstance(val, torch.Tensor)
            )
            window, anchor = windows.get(
                uid, frame, raw["observation.tactile"][0].numpy()
            )
            assert anchor == anchors[frame]
            offsets = anchors[frame : frame + HORIZON] - anchor
            samples.append((uid, frame, raw, window, anchor, offsets, ttl_ms))
    requests = []
    outputs = []
    summary = {}
    signatures = {}
    for arm in ("A", "B", "C"):
        if arm == "A":
            policy = load_base(cfg)
            sig = json.loads((CONTROL / "new_train.json").read_text())[
                "final_parameter_sha"
            ]
            path = CONTROL / "new_heads.safetensors"
        elif arm == "B":
            policy, _ = open_concat_model(cfg, train.meta.stats)
            sig = json.loads((HERE / "training.json").read_text())["head_signature"]
            path = HERE / "b_heads.safetensors"
        else:
            policy, _ = open_model(cfg, train.meta.stats)
            sig = json.loads((HISTORY / "training.json").read_text())["head_signature"]
            path = HISTORY / "history_heads.safetensors"
        heads = load_file(path)
        assert tensor_hash(heads) == sig
        apply_tensors(policy, heads)
        policy.eval()
        signatures[arm] = sig
        reference = {}
        timerows = []
        print("Warming", arm, flush=True)
        with torch.inference_mode():
            for repeat in range(NREPEATS + 1):
                # Warm each of the four observations once; reverse second pass to balance within-arm order.
                ordered = samples if repeat < 2 else list(reversed(samples))
                for uid, frame, raw, window, anchor, offsets, ttl_ms in ordered:
                    torch.cuda.synchronize()
                    before = time.perf_counter_ns()
                    batch = observed_inputs(raw, pre)
                    kwargs = {"num_steps": 10, "noise": noise.clone()}
                    if arm != "A":
                        features = policy.history_encoder(window, anchor)
                        assert features is not None
                        if arm == "B":
                            batch = with_concat_history(batch, features)
                        else:
                            kwargs["tactile_history_token"] = features
                    actions, modes = policy.predict_action_and_mode_chunk(
                        batch, **kwargs
                    )
                    degrees = post(actions).detach().cpu()
                    prob = modes.detach().cpu()
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter_ns() - before
                    if not repeat:
                        continue
                    goals = degrees[0].numpy()
                    p = prob[0].numpy()
                    assert goals.shape == (HORIZON, 7) and p.shape == (HORIZON,)
                    assert np.isfinite(goals).all() and np.isfinite(p).all()
                    is_hold = p >= 0.5
                    follow = np.flatnonzero(~is_hold)
                    exits = (np.flatnonzero(is_hold[:-1] & ~is_hold[1:]) + 1).tolist()
                    arrived, slot = schedule_at_response(offsets, elapsed, ttl_ms)
                    common = {
                        "arm": arm,
                        "run_uid": uid,
                        "frame": frame,
                        "ttl_ms": ttl_ms,
                        "teacher_hold_now": bool(int(raw["gripper_hold"][0, 0])),
                        "p_hold_now": float(p[0]),
                        "mode_now": "hold" if is_hold[0] else "follow",
                        "first_forecast_follow_offset": int(follow[0])
                        if len(follow)
                        else None,
                        "forecast_hold_to_follow_offsets": exits,
                    }
                    if repeat == 1:
                        reference[uid, frame] = (goals.copy(), p.copy())
                        outputs.append(
                            common
                            | {
                                "origin_anchor_ns": int(anchor),
                                "joint_goals_deg": goals.tolist(),
                                "p_hold": p.tolist(),
                            }
                        )
                    else:
                        old_actions, old_modes = reference[uid, frame]
                        np.testing.assert_array_equal(goals, old_actions)
                        np.testing.assert_array_equal(p, old_modes)
                    timerows.append(
                        common
                        | {
                            "repeat": repeat,
                            "duration_ms": elapsed / 1e6,
                            "response_within_ttl": bool(arrived),
                            "first_eligible_action_slot": slot,
                            "eligible_slot_mode": (
                                "hold" if is_hold[slot] else "follow"
                            )
                            if slot is not None
                            else None,
                            "eligible_slot_gripper_deg": float(goals[slot, 6])
                            if slot is not None
                            else None,
                        }
                    )
        assert len(timerows) == NREPEATS * len(samples)
        requests.extend(timerows)
        tt = np.array([r["duration_ms"] for r in timerows])
        summary[arm] = {
            "requests": len(tt),
            "min_ms": float(tt.min()),
            "median_ms": float(np.median(tt)),
            "max_ms": float(tt.max()),
            "within_200ms": sum(r["response_within_ttl"] for r in timerows),
            "with_usable_original_slot": sum(
                r["first_eligible_action_slot"] is not None for r in timerows
            ),
        }
        print(arm, summary[arm], flush=True)
        del policy, heads, actions, modes, kwargs, batch
        gc.collect()
        torch.cuda.empty_cache()
    report = {
        "job": os.environ.get("SLURM_JOB_ID"),
        "node": os.uname().nodename,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "ttl_ms": 200.0,
        "num_inference_steps": 10,
        "horizon": HORIZON,
        "seed": 417,
        "signatures": signatures,
        "warmup_requests_per_arm": len(samples),
        "measured_repeats": NREPEATS,
        "timer": "One request; CUDA synchronized; CPU decoded inputs and native CPU windows already available to CPU joint targets (degrees) and CPU 50-mode probabilities. Includes preprocessing, window normalization/encoding and model/postprocessor. Excludes transport, disk, recording/decoding and device response; origin is still the observation, never response arrival.",
        "eligibility": "Optimistic zero other delays: count elapsed server time against recorded 200ms policy TTL, then locate the first original action-grid tick at/after arrival whose original-observation age is <=TTL. Slot 0 is the observation frame, 49 is the final predicted slot.",
        "summary": summary,
        "requests": requests,
        "outputs": outputs,
    }
    save(check_archives(report, allow_pending_b=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-archives", action="store_true")
    args = parser.parse_args()
    if args.verify_archives:
        receipt = check_archives(json.loads(OUTPUT.read_text(encoding="utf-8")))
        assert receipt["all_full_replays_verified"]
        save(receipt)
        print("All 12 arm/frame captures match the complete 50-mode archives.")
    else:
        run()
