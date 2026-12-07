"""Train the same frozen-backbone B601 π0 on a recorded sequence of sample indices."""

import argparse
import csv
import datetime
import hashlib
import os
import time

import torch
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.collate import lerobot_collate_fn
from safetensors.torch import save_file

from comparison import (
    ARMS,
    BASE,
    HORIZON,
    OUT,
    RENAME,
    SEED,
    STEPS,
    apply_tensors,
    learned_tensors,
    load_base,
    save_csv,
    save_json,
    setup,
    tensor_hash,
)


def run(arm):
    schedule_path = OUT / "sampling.csv"
    schedule_sha = hashlib.sha256(schedule_path.read_bytes()).hexdigest()
    with schedule_path.open(encoding="utf-8", newline="") as f:
        draws = [r for r in csv.DictReader(f) if r["arm"] == arm]
    assert len(draws) == STEPS
    top, train, _, pre = setup()
    policy = load_base(top.policy)
    init = tensor_hash(learned_tensors(policy))
    print(
        arm,
        "initial weight hash",
        init,
        "trainable",
        sum(p.numel() for p in policy.parameters() if p.requires_grad),
        flush=True,
    )
    optimizer, lr = make_optimizer_and_scheduler(top, policy)
    assert lr is not None
    policy.train()
    params = [p for p in policy.parameters() if p.requires_grad]
    recovery = OUT / f"{arm}_progress.pt"
    records = []
    if recovery.exists():
        progress = torch.load(recovery, map_location="cpu", weights_only=True)
        assert progress["schedule"] == schedule_sha and progress["initial"] == init
        apply_tensors(policy, progress["weights"])
        optimizer.load_state_dict(progress["optimizer"])
        lr.load_state_dict(progress["scheduler"])
        records = progress["records"]
    initial_time = time.monotonic()
    for index in range(len(records), STEPS):
        draw = draws[index]
        step = index + 1
        assert int(draw["step"]) == step
        raw = lerobot_collate_fn([train[int(draw["global_index"])]])
        assert train.run_uids[int(raw["episode_index"][0])] == draw["run_uid"]
        assert int(raw["frame_index"][0]) == int(draw["frame"])
        valid = ~raw["action_is_pad"]
        assert int(valid.sum()) == int(draw["valid_steps"])
        assert int((raw["gripper_hold"] * valid).sum()) == int(draw["hold_steps"])
        assert raw["action"].shape == (1, HORIZON, 7) and raw[
            "observation.tactile"
        ].shape == (1, 2)
        assert "observation.force_target" not in raw
        batch = _preprocess_dataset_batch(raw, list(RENAME), RENAME, pre)
        # Both arms use the same noise/time draw at the same optimizer step.
        torch.manual_seed(SEED + step * 199)
        torch.cuda.manual_seed_all(SEED + step * 199)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = policy(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{arm} nonfinite loss at {step}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            params, top.optimizer.grad_clip_norm, error_if_nonfinite=True
        )
        rate = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        lr.step()
        records.append(
            {
                "step": step,
                "run_uid": draw["run_uid"],
                "frame": int(draw["frame"]),
                "draw": draw["draw"],
                "crosses_release": int(draw["crosses_release"]),
                "valid_steps": int(valid.sum()),
                "hold_steps": int(draw["hold_steps"]),
                "loss": float(loss.detach()),
                "motion_loss": float(metrics["motion_loss"]),
                "mode_bce": float(metrics["mode_bce"]),
                "lr": rate,
                "grad_norm": float(grad),
            }
        )
        if step % 32 == 0 or step == 1:
            print(
                arm,
                "step",
                step,
                "mode loss",
                round(records[-1]["mode_bce"], 4),
                "elapsed since start",
                round(time.monotonic() - initial_time, 1),
                flush=True,
            )
        if step % 128 == 0:
            tmp = recovery.with_suffix(".tmp")
            state = {
                "initial": init,
                "schedule": schedule_sha,
                "records": records,
                "weights": learned_tensors(policy),
                "optimizer": optimizer.state_dict(),
                "scheduler": lr.state_dict(),
            }
            torch.save(state, tmp)
            os.replace(tmp, recovery)
            save_csv(OUT / f"{arm}_training.csv", records)
    heads = learned_tensors(policy)
    weights_path = OUT / f"{arm}_heads.safetensors"
    save_file(heads, weights_path.with_suffix(".tmp"))
    os.replace(weights_path.with_suffix(".tmp"), weights_path)
    assert tensor_hash(heads) != init
    save_json(
        OUT / f"{arm}_train.json",
        {
            "arm": arm,
            "updates": len(records),
            "seed": SEED,
            "schedule_sha": schedule_sha,
            "initial_parameter_sha": init,
            "final_parameter_sha": tensor_hash(heads),
            "base": str(BASE),
            "trained_parameters": {k: list(v.shape) for k, v in heads.items()},
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "node": os.uname().nodename,
            "job": os.environ.get("SLURM_JOB_ID"),
            "sampled_release_windows": sum(r["crosses_release"] for r in records),
            "distinct_release_runs": sorted(
                {r["run_uid"] for r in records if r["crosses_release"]}
            ),
            "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "optimizer": "AdamW using PI0 policy preset",
            "first_last_lr": [records[0]["lr"], records[-1]["lr"]],
            "finished": True,
        },
    )
    print(arm, "trained", len(records), "updates", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    run(parser.parse_args().arm)
