"""Matched B601 trajectory experiments with the archived current-force π0 and its loader.

Run from the SEU experiment directory with the archived source and release-sampling
modules on PYTHONPATH (see run_b601_arm_plan.sbatch). Only numerical candidates are
written. No hardware or motor interface is imported.
"""

import argparse
import csv
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from arm_plan_encoding import decode_plan, encode_plan, signed_excursion_loss
from comparison import (
    BASE,
    CORPUS,
    INDEX,
    OUT as CONTROL,
    RENAME,
    apply_tensors,
    learned_tensors,
    load_base,
    sample_table,
    setup,
    tensor_hash,
)
from evaluate import observed_inputs
from safetensors.torch import load_file, save_file

from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.collate import lerobot_collate_fn
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

SINGLE_RUN = "59db3149-aa21-4f5c-bcf7-ed3586188990"
ORIGINAL_SHA = "1fce24be1bb2d0fbe0a0f7e3b0d3fb8b14c611c4d90095c096d39b57b15bce89"


def frame_keys(dataset, entries, stride, single):
    return [
        (uid, frame)
        for uid in dataset.run_uids
        if not single or uid == SINGLE_RUN
        for frame in range(0, entries[uid]["frames"], stride)
    ]


class DatasetView:
    def __init__(self, dataset, history_b=False):
        self.dataset = dataset
        self.offset = dict(zip(dataset.run_uids, [0, *dataset.ends[:-1]], strict=True))
        self.cache = {}
        self.windows = None
        self.history_features = {}
        self.native_counts = {}
        if history_b:
            from history_tools import NativeWindows

            self.windows = NativeWindows(dataset.run_uids)

    @torch.no_grad()
    def add_history(self, policy, keys, raw, batch):
        if self.windows is None:
            return batch
        from concat_model import with_concat_history

        pieces = []
        for i, key in enumerate(keys):
            if key not in self.history_features:
                window, anchor = self.windows.get(*key, raw["observation.tactile"][i].numpy())
                self.history_features[key] = policy.history_encoder(window, anchor)
                self.native_counts[key] = (int(window.valid_mask.sum()), anchor)
            pieces.append(self.history_features[key])
        return with_concat_history(batch, pieces)

    def fetch(self, keys, cache=False):
        samples = []
        for uid, frame in keys:
            key = (uid, frame)
            if key in self.cache:
                sample = self.cache[key]
            else:
                sample = self.dataset[self.offset[uid] + frame]
                assert int(sample["frame_index"]) == frame
                assert self.dataset.run_uids[int(sample["episode_index"])] == uid
                if cache:
                    self.cache[key] = sample
            samples.append(sample)
        return lerobot_collate_fn(samples)


def sample_orders(count, updates, batch_size):
    rng = np.random.default_rng(41821)
    draws = []
    while len(draws) < updates * batch_size:
        draws.extend(rng.permutation(count).tolist())
    return np.array(draws[: updates * batch_size]).reshape(updates, batch_size)


def shape_training_loss(policy, batch, weight):
    model = policy.model
    images, masks = policy._preprocess_images(batch)
    state = policy.prepare_state(batch)
    actions = policy.prepare_action(batch)
    noise = model.sample_noise(actions.shape, actions.device)
    t = model.sample_time(len(actions), actions.device)
    predicted_velocity = []
    # This archived π0 returns squared flow errors. Keep the exact signed velocity of this forward.
    tap = model.action_out_proj.register_forward_hook(
        lambda module, inputs, value: predicted_velocity.append(value)
    )
    try:
        flow, logits = model.forward(
            images,
            masks,
            batch[OBS_LANGUAGE_TOKENS],
            batch[OBS_LANGUAGE_ATTENTION_MASK],
            state,
            actions,
            noise,
            t,
        )
    finally:
        tap.remove()
    assert len(predicted_velocity) == 1
    velocity = predicted_velocity[0]
    valid = ~batch["action_is_pad"].to(logits.device)
    count = valid.sum(1).clamp_min(1)
    motion = (flow[..., :7].mean(-1) * valid).sum(1) / count
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, batch["gripper_hold"].to(logits), reduction="none"
    )
    mode = (bce * valid).sum(1) / count
    xt = (1 - t[:, None, None]) * actions + t[:, None, None] * noise
    clean = xt - t[:, None, None] * velocity
    shape = signed_excursion_loss(clean, actions, valid)
    return (motion + mode).mean() + weight * shape, {
        "motion_loss": float(motion.detach().mean()),
        "mode_bce": float(mode.detach().mean()),
        "shape_loss": float(shape.detach()),
    }


def fit(policy, keys, view, pre, center, scale, args):
    root = Path(args.output)
    orders = sample_orders(len(keys), args.updates, args.batch_size)
    with (root / "draws.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "uid", "frame"])
        for step, order in enumerate(orders):
            writer.writerows((step + 1, *keys[i]) for i in order)

    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    policy.train()
    with (root / "training.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "loss", "motion_loss", "mode_bce", "gradient_norm", "shape_loss"])
        for step, order in enumerate(orders):
            drawn = [keys[i] for i in order]
            raw = view.fetch(drawn, cache=True)
            batch = _preprocess_dataset_batch(raw, list(RENAME), RENAME, pre)
            batch = view.add_history(policy, drawn, raw, batch)
            encoded = encode_plan(
                raw["action"], raw["observation.state"], center, scale, relative=args.relative
            )
            if step == 0:
                absolute = encode_plan(raw["action"], raw["observation.state"], center, scale, relative=False)
                torch.testing.assert_close(absolute, batch["action"].cpu(), rtol=1e-5, atol=2e-5)
                torch.testing.assert_close(
                    decode_plan(encoded, raw["observation.state"], center, scale, relative=args.relative),
                    raw["action"],
                    rtol=1e-5,
                    atol=2e-5,
                )
            batch["action"] = encoded.to(batch["action"])
            torch.manual_seed(4200 + step)
            optimizer.zero_grad(set_to_none=True)
            if args.shape_weight:
                if step == 0:
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.no_grad():
                        _, original_parts = policy(batch)
                loss, parts = shape_training_loss(policy, batch, args.shape_weight)
                if step == 0:
                    for key in ("motion_loss", "mode_bce"):
                        np.testing.assert_allclose(parts[key], original_parts[key], atol=1e-6, rtol=1e-5)
            else:
                loss, parts = policy(batch)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            writer.writerow(
                [
                    step + 1,
                    float(loss.detach()),
                    parts["motion_loss"],
                    parts["mode_bce"],
                    float(grad),
                    parts.get("shape_loss", 0),
                ]
            )
            if (step + 1) % 32 == 0 or step == 0:
                stream.flush()
                print("update", step + 1, "loss", float(loss.detach()), flush=True)
    weights = learned_tensors(policy)
    path = root / "weights.safetensors"
    save_file(weights, str(path.with_suffix(".tmp")))
    os.replace(path.with_suffix(".tmp"), path)
    return tensor_hash(weights)


@torch.inference_mode()
def evaluate(policy, view, origins, pre, center, scale, entries, args, prefix):
    root = Path(args.output)
    noise = torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(417)).cuda()
    policy.eval()
    for uid, frames in origins.items():
        frame_ids = sorted(set(frames))
        path = CORPUS / entries[uid]["root"] / "teacher" / entries[uid]["episode_uid"] / "frames.jsonl"
        times = np.asarray([json.loads(line)["decision_anchor_ns"] for line in path.read_text().splitlines()])
        assert np.all(np.diff(times) > 0) and len(times) == entries[uid]["frames"]
        results = {key: [] for key in ["target", "anchor", "valid", "pred_2", "pred_10"]}
        if args.relative:
            results.update(delta_2=[], delta_10=[])
        for start in range(0, len(frame_ids), 4):
            keys = [(uid, f) for f in frame_ids[start : start + 4]]
            raw = view.fetch(keys)
            batch = observed_inputs(raw, pre)
            batch = view.add_history(policy, keys, raw, batch)
            assert batch.get("action") is None and "gripper_hold" not in batch
            anchor = raw["observation.state"]
            results["target"].append(raw["action"].numpy())
            results["anchor"].append(anchor.numpy())
            results["valid"].append((~raw["action_is_pad"]).numpy())
            for steps in (2, 10):
                plan = policy.predict_action_chunk(
                    batch, num_steps=steps, noise=noise.expand(len(keys), -1, -1).contiguous()
                )
                plan = plan.cpu()
                result = decode_plan(plan, anchor, center, scale, relative=args.relative)
                if not torch.isfinite(result).all():
                    raise ValueError("Nonfinite plan")
                results[f"pred_{steps}"].append(result.numpy())
                if args.relative:
                    delta = plan[..., :6] * scale[:6]
                    torch.testing.assert_close(result[..., :6], delta + anchor[:, None, :6], atol=0, rtol=0)
                    results[f"delta_{steps}"].append(delta.numpy())
        all_arrays = {k: np.concatenate(v) for k, v in results.items()}
        if view.windows is not None:
            native = np.array([view.native_counts[(uid, f)] for f in frame_ids], dtype=np.int64)
            np.testing.assert_array_equal(native[:, 1], times[frame_ids])
            all_arrays["history_valid_samples"] = native[:, 0]
        np.savez_compressed(
            root / f"{prefix}_{uid[:8]}.npz",
            uid=np.array(uid),
            frame=frame_ids,
            timestamp_ns=times[frame_ids],
            **all_arrays,
        )
        print("evaluated", prefix, uid[:8], len(frame_ids), flush=True)


@torch.inference_mode()
def history_countercheck(policy, view, pre, center, scale, args):
    from concat_model import with_concat_history

    # Reuse the previously archived stable-hold and release origins, without changing any current inputs.
    origins = {"7816e7b8": (522, 656), "9d6d8602": (567, 682)}
    rows = []
    for uid in view.dataset.run_uids:
        pairs = []
        for frame in origins[uid[:8]]:
            raw = view.fetch([(uid, frame)])
            win, ns = view.windows.get(uid, frame, raw["observation.tactile"][0].numpy())
            assert len(win.values) == 600 and win.valid_mask.all()
            pairs.append((raw, win, ns))
        for i, (raw, win, ns) in enumerate(pairs):
            swapped = win.values.copy()
            swapped[:-20] = pairs[1 - i][1].values[:-20]
            assert np.array_equal(swapped[-20:], win.values[-20:])
            assert not np.array_equal(swapped, win.values)
            clean = observed_inputs(raw, pre)
            obs = [
                with_concat_history(clean, policy.history_encoder(w, ns))
                for w in (win, replace(win, values=swapped))
            ]
            for seed in (417, 13, 1403):
                noise = torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(seed)).cuda()
                for steps in (2, 10):
                    values = [
                        decode_plan(
                            policy.predict_action_chunk(b, num_steps=steps, noise=noise.clone()).cpu(),
                            raw["observation.state"],
                            center,
                            scale,
                            relative=args.relative,
                        )[..., :6]
                        for b in obs
                    ]
                    delta = (values[0] - values[1]).abs()
                    target = raw["action"][..., :6]
                    rows.append(
                        {
                            "uid": uid,
                            "frame": origins[uid[:8]][i],
                            "steps": steps,
                            "noise_seed": seed,
                            "history_swap_max_deg": float(delta.max()),
                            "history_swap_mean_deg": float(delta.mean()),
                            "original_mae_deg": float((values[0] - target).abs().mean()),
                            "swap_mae_deg": float((values[1] - target).abs().mean()),
                        }
                    )
    with (Path(args.output) / "history_countercheck.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name(0)
    if "H100" not in device and args.scope != "frozen":
        raise RuntimeError(f"Candidate training requires H100; allocated {device}")
    top, train, held, pre = setup()
    entries = {row["run_uid"]: row for row in sample_table(INDEX)}
    assert set(train.run_uids).isdisjoint(held.run_uids)
    center = torch.as_tensor(train.meta.stats["action"]["mean"], dtype=torch.float32)
    scale = torch.as_tensor(train.meta.stats["action"]["std"], dtype=torch.float32).clamp_min(1e-8)
    history_record = {}
    if args.history_b:
        from concat_model import open_concat_model

        policy, _ = open_concat_model(top.policy, train.meta.stats)
        history_directory = CONTROL.parent / "pi0-b601-history-concat-20261201"
        prior_record = json.loads((history_directory / "training.json").read_text())
        assert set(train.run_uids) == set(prior_record["training_release_runs"])
        tensors = load_file(history_directory / "b_heads.safetensors")
        assert tensor_hash(tensors) == prior_record["head_signature"]
        current_parameters = dict(policy.history_encoder.named_parameters())
        with torch.no_grad():
            for name, param in current_parameters.items():
                param.copy_(tensors[f"history_encoder.{name}"])
        encoder_sha = tensor_hash(current_parameters)
        assert encoder_sha == prior_record["encoder_param_final_sha"]
        policy.history_encoder.requires_grad_(False)
        history_record = {
            "history_encoder_sha": encoder_sha,
            "history_checkpoint_sha": prior_record["head_signature"],
            "history_pretraining_updates": prior_record["updates"],
            "history_frozen": True,
            "window_ms": prior_record["native_window_ms"],
            "fusion": prior_record["fusion"],
        }
        frozen = {n: p.detach().cpu().contiguous() for n, p in policy.history_encoder.state_dict().items()}
        save_file(frozen, str(root / "history_encoder.safetensors"))
    else:
        policy = load_base(top.policy)
    original = load_file(CONTROL / "new_heads.safetensors")
    assert tensor_hash(original) == ORIGINAL_SHA
    initial = tensor_hash(learned_tensors(policy))
    if args.scope == "frozen":
        apply_tensors(policy, original)
        initial = ORIGINAL_SHA
    if args.scope == "expert":
        block = policy.model.paligemma_with_expert.gemma_expert.model
        for layer in block.layers[-2:]:
            layer.requires_grad_(True)
        block.norm.requires_grad_(True)

    train_view = DatasetView(train, args.history_b)
    held_view = DatasetView(held, args.history_b)
    train_keys = frame_keys(train, entries, 25, args.single)
    receipt = dict(
        vars(args),
        job=os.environ.get("SLURM_JOB_ID"),
        device=device,
        base=str(BASE),
        initial_heads_sha256=initial,
        frozen_control_sha256=ORIGINAL_SHA,
        action_axes=top.policy.action_feature_names,
        center_deg=center.tolist(),
        scale_deg=scale.tolist(),
        train_runs=sorted({k[0] for k in train_keys}),
        held_runs=held.run_uids,
        trained_parameters={n: list(p.shape) for n, p in policy.named_parameters() if p.requires_grad},
        trainable_count=sum(p.numel() for p in policy.parameters() if p.requires_grad),
        **history_record,
    )
    if args.restore:
        trained = json.loads((root / "receipt.json").read_text())
        if (
            trained.get("history_b", False) != args.history_b
            or trained.get("shape_weight", 0) != args.shape_weight
        ):
            raise ValueError(
                "Checkpoint tactile inputs or training objective do not match requested candidate"
            )
        for field in (
            "scope",
            "relative",
            "single",
            "updates",
            "batch_size",
            "lr",
            "train_runs",
            "trained_parameters",
        ):
            if trained[field] != receipt[field]:
                raise ValueError(f"Checkpoint does not match requested {field}")
        saved = load_file(str(root / "weights.safetensors"))
        if tensor_hash(saved) != trained["weights_sha256"]:
            raise ValueError("Stored candidate weights differ from training receipt")
        apply_tensors(policy, saved)
        receipt = trained
    elif args.scope != "frozen":
        receipt["weights_sha256"] = fit(policy, train_keys, train_view, pre, center, scale, args)
        receipt["draws_sha256"] = hashlib.sha256((root / "draws.csv").read_bytes()).hexdigest()
    else:
        receipt["weights_sha256"] = ORIGINAL_SHA
    (root / "receipt.json").write_text(json.dumps(receipt, indent=2))
    train_view.cache.clear()

    prior_frozen = root.parent / "frozen_v100"
    if args.scope == "frozen" and "H100" in device and (prior_frozen / "complete.json").is_file():
        # Both steps need an output-level cross-card check. Prior timing contains only 10-step angles.
        fixed = {"7816e7b8": [350, 450], "9d6d8602": [400, 550]}
        samples = {uid: fixed[uid[:8]] for uid in held.run_uids}
        evaluate(policy, held_view, samples, pre, center, scale, entries, args, "cross_card")
        errors = {}
        for uid, ids in samples.items():
            with (
                np.load(prior_frozen / f"held_{uid[:8]}.npz") as reference,
                np.load(root / f"cross_card_{uid[:8]}.npz") as current,
            ):
                loc = np.searchsorted(reference["frame"], ids)
                np.testing.assert_array_equal(reference["frame"][loc], ids)
                for steps in (2, 10):
                    actual = current[f"pred_{steps}"]
                    expected = reference[f"pred_{steps}"][loc]
                    err = float(np.max(np.abs(actual - expected)))
                    errors[f"{uid[:8]}_{steps}"] = err
        (root / "cross_card.json").write_text(json.dumps(errors, indent=2))
        if max(errors.values()) > 0.02:
            print(
                "Material cross-card drift; evaluating complete frozen baseline on H100", errors, flush=True
            )
        else:
            (root / "complete.json").write_text(
                json.dumps(
                    {"frozen_reference": str(prior_frozen), "cross_card_max_deg": max(errors.values())}
                )
            )
            return

    selection = json.loads(Path(args.selection).read_text())["entries"]
    for view, partition in [(train_view, "train"), (held_view, "held")]:
        frames = {}
        for uid in view.dataset.run_uids:
            if partition == "train" and args.single and uid != SINGLE_RUN:
                continue
            # The grid covers every step in both development recordings, including the padded tail.
            grid = set(range(0, entries[uid]["frames"], 50))
            grid.update(r["frame"] for r in selection if r["run_uid"] == uid)
            if partition == "held" and args.async_origins:
                async_frames = json.loads(Path(args.async_origins).read_text())[uid[:8]]
                for sequence in async_frames.values():
                    grid.update(sequence)
            frames[uid] = grid
        evaluate(policy, view, frames, pre, center, scale, entries, args, partition)
    if args.history_b:
        history_countercheck(policy, held_view, pre, center, scale, args)
        from load_b601_arm_candidate import verify_published_candidate

        del policy
        torch.cuda.empty_cache()
        folders = [root]
        if args.shape_weight:
            name = "rel" if args.relative else "abs"
            folders += [root.parent / f"all_history_{name}", root.parent / f"all_expert_{name}"]
        for folder in folders:
            verify_published_candidate(folder, top.policy, train.meta.stats, held_view, pre)
    (root / "complete.json").write_text(
        json.dumps({"finished": True, "weights_sha256": receipt["weights_sha256"]})
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scope", choices=["frozen", "projections", "expert"], required=True)
    cli.add_argument("--relative", action="store_true")
    cli.add_argument("--history-b", action="store_true")
    cli.add_argument("--shape-weight", type=float, default=0.0)
    cli.add_argument("--single", action="store_true")
    cli.add_argument("--restore", action="store_true")
    cli.add_argument("--updates", type=int, default=128)
    cli.add_argument("--batch-size", type=int, default=2)
    cli.add_argument("--lr", type=float, default=4e-5)
    cli.add_argument("--output", required=True)
    cli.add_argument("--selection", required=True)
    cli.add_argument("--async-origins")
    main(cli.parse_args())
