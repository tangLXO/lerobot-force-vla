"""Train the independent tactile history token on exactly the existing event-enriched curriculum."""

import argparse
import csv
import hashlib
import os
import time

import torch
from comparison import (
    RENAME,
    SEED,
    STEPS,
    apply_tensors,
    learned_tensors,
    save_csv,
    save_json,
    setup,
    tensor_hash,
)
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.collate import lerobot_collate_fn
from safetensors.torch import save_file

from history_tools import (
    CONTROL,
    HERE,
    INIT_SHA,
    SCHEDULE_SHA,
    NativeWindows,
    open_model,
)


def run(stop):
    schedule_path = CONTROL / "sampling.csv"
    assert hashlib.sha256(schedule_path.read_bytes()).hexdigest() == SCHEDULE_SHA
    with schedule_path.open(newline="") as f:
        draws = [r for r in csv.DictReader(f) if r["arm"] == "new"]
    with (CONTROL / "new_training.csv").open(newline="") as f:
        ref = list(csv.DictReader(f))
    assert len(draws) == len(ref) == STEPS == 512
    top, train, _, pre = setup()
    policy, base_hash = open_model(top.policy, train.meta.stats)
    initial = tensor_hash(learned_tensors(policy))
    encoder_initial = tensor_hash(dict(policy.history_encoder.named_parameters()))
    optimizer, lr = make_optimizer_and_scheduler(top, policy)
    policy.train()
    params = [p for p in policy.parameters() if p.requires_grad]
    windows = NativeWindows(train.run_uids)
    recovery = HERE / "progress.pt"
    rows = []
    if recovery.exists():
        state = torch.load(recovery, map_location="cpu", weights_only=True)
        assert state["initial"] == initial and state["schedule"] == SCHEDULE_SHA
        apply_tensors(policy, state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        lr.load_state_dict(state["scheduler"])
        rows = state["rows"]
    since = time.monotonic()
    print(
        "History training from",
        len(rows),
        "to",
        stop,
        "on",
        torch.cuda.get_device_name(),
        flush=True,
    )
    for i in range(len(rows), stop):
        draw = draws[i]
        step = i + 1
        assert int(draw["step"]) == step
        raw = lerobot_collate_fn([train[int(draw["global_index"])]])
        uid = train.run_uids[int(raw["episode_index"][0])]
        frame = int(raw["frame_index"][0])
        assert uid == draw["run_uid"] and frame == int(draw["frame"])
        valid = ~raw["action_is_pad"]
        assert int(valid.sum()) == int(draw["valid_steps"]) and int(
            (valid * raw["gripper_hold"]).sum()
        ) == int(draw["hold_steps"])
        assert "observation.force_target" not in raw and raw[
            "observation.tactile"
        ].shape == (1, 2)
        h, anchor = windows.get(uid, frame, raw["observation.tactile"][0].numpy())
        batch = _preprocess_dataset_batch(raw, list(RENAME), RENAME, pre)
        torch.manual_seed(SEED + step * 199)
        torch.cuda.manual_seed_all(SEED + step * 199)
        optimizer.zero_grad(set_to_none=True)
        token = policy.history_encoder(h, anchor)
        if token is not None:
            batch["tactile_history_token"] = token
        loss, metrics = policy(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at {step}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            params, top.optimizer.grad_clip_norm, error_if_nonfinite=True
        )
        hist_norm = (
            sum(
                float(p.grad.detach().square().sum())
                for p in policy.history_encoder.parameters()
                if p.grad is not None
            )
            ** 0.5
        )
        rate = float(optimizer.param_groups[0]["lr"])
        assert rate == float(ref[i]["lr"])
        optimizer.step()
        lr.step()
        rows.append(
            dict(
                step=step,
                run_uid=uid,
                frame=frame,
                draw=draw["draw"],
                hold_steps=int(draw["hold_steps"]),
                valid_steps=int(draw["valid_steps"]),
                crosses_release=int(draw["crosses_release"]),
                history_samples=int(h.valid_mask.sum()),
                has_token=int(token is not None),
                encoder_grad_after_clip=hist_norm,
                lr=rate,
                loss=float(loss.detach()),
                mode_bce=float(metrics["mode_bce"]),
                motion_loss=float(metrics["motion_loss"]),
                grad_norm=float(grad),
            )
        )
        if step == 1 or step % 32 == 0:
            print(
                "step",
                step,
                "mode_bce",
                round(rows[-1]["mode_bce"], 4),
                "elapsed",
                round(time.monotonic() - since, 1),
                flush=True,
            )
        if step % 64 == 0 or step == stop:
            state = dict(
                schedule=SCHEDULE_SHA,
                initial=initial,
                weights=learned_tensors(policy),
                optimizer=optimizer.state_dict(),
                scheduler=lr.state_dict(),
                rows=rows,
            )
            torch.save(state, HERE / "progress.tmp")
            os.replace(HERE / "progress.tmp", recovery)
            save_csv(HERE / "history_training.csv", rows)
    if stop != STEPS:
        return
    final = learned_tensors(policy)
    encoder_after = tensor_hash(dict(policy.history_encoder.named_parameters()))
    assert encoder_after != encoder_initial and any(
        r["encoder_grad_after_clip"] > 0 for r in rows
    )
    for x, refrow in zip(rows, ref, strict=True):
        for k in (
            "step",
            "run_uid",
            "frame",
            "draw",
            "hold_steps",
            "valid_steps",
            "crosses_release",
        ):
            assert str(x[k]) == refrow[k]
    save_file(final, HERE / "history_heads.tmp")
    os.replace(HERE / "history_heads.tmp", HERE / "history_heads.safetensors")
    save_json(
        HERE / "training.json",
        dict(
            updates=STEPS,
            schedule_sha=SCHEDULE_SHA,
            common_base_initial_sha=base_hash,
            init_encoder_file_sha=INIT_SHA,
            encoder_param_initial_sha=encoder_initial,
            encoder_param_final_sha=encoder_after,
            head_signature=tensor_hash(final),
            parameters={k: list(v.shape) for k, v in final.items()},
            jobs_final=os.environ.get("SLURM_JOB_ID"),
            gpu=torch.cuda.get_device_name(),
            node=os.uname().nodename,
            torch=str(torch.__version__),
            native_window_ms=1500,
            active_windows=sum(r["has_token"] for r in rows),
            nonzero_encoder_gradient_steps=sum(
                r["encoder_grad_after_clip"] > 0 for r in rows
            ),
            matched_original_frames_and_learning_rates=512,
            training_release_runs=sorted(
                {r["run_uid"] for r in rows if r["crosses_release"]}
            ),
        ),
    )
    print(
        "512 updates complete, checkpoint and matched curriculum verified.", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stop", type=int, default=STEPS)
    args = p.parse_args()
    assert 1 <= args.stop <= STEPS
    run(args.stop)
