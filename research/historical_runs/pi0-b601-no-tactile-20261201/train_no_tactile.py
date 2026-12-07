"""Train a fresh tactile-blind B601 π0 on the previously frozen 512-example curriculum."""

import csv
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from comparison import (
    HORIZON,
    SEED,
    STEPS,
    apply_tensors,
    learned_tensors,
    save_csv,
    save_json,
    setup,
    tensor_hash,
)
from comparison import (
    OUT as CONTROL,
)
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.utils.collate import lerobot_collate_fn
from safetensors.torch import save_file

from no_tactile import (
    INITIAL_SHA,
    MODEL_INPUTS,
    load_no_tactile,
    no_tactile_inputs,
    verify_input_invariance,
)

HERE = Path(__file__).resolve().parent
SCHEDULE_SHA = "690e9b955ab08f0d8102ebff9b982e16d7e354a0e738f609f949c880e2870936"
MATCH = ("step", "run_uid", "frame", "draw", "crosses_release", "valid_steps", "hold_steps")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run():
    schedule = CONTROL / "sampling.csv"
    assert hashlib.sha256(schedule.read_bytes()).hexdigest() == SCHEDULE_SHA
    draws = [r for r in read_csv(schedule) if r["arm"] == "new"]
    control = read_csv(CONTROL / "new_training.csv")
    previous = json.loads((CONTROL / "new_train.json").read_text())
    assert len(draws) == len(control) == STEPS == 512
    assert previous["initial_parameter_sha"] == INITIAL_SHA and previous["schedule_sha"] == SCHEDULE_SHA
    for draw, ref in zip(draws, control, strict=True):
        assert all(draw[k] == ref[k] for k in MATCH)

    top, train, held, pre = setup()
    policy = load_no_tactile(top.policy)
    optimizer, lr = make_optimizer_and_scheduler(top, policy)
    policy.train()
    params = [p for p in policy.parameters() if p.requires_grad]
    raw = lerobot_collate_fn([train[int(draws[0]["global_index"])]])
    verify_input_invariance(policy, raw, pre)
    print("Verified blind inputs, baseline initialization and schedule", flush=True)

    recovery = HERE / "progress.pt"
    adapter_sha = hashlib.sha256((HERE / "no_tactile.py").read_bytes()).hexdigest()
    identity = {"schedule": SCHEDULE_SHA, "init": INITIAL_SHA, "adapter": adapter_sha}
    records = []
    if recovery.exists():
        state = torch.load(recovery, map_location="cpu", weights_only=True)
        assert state["identity"] == identity
        apply_tensors(policy, state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        lr.load_state_dict(state["scheduler"])
        records = state["records"]
    start = time.monotonic()
    print("Starting no-tactile training at", len(records), "on", torch.cuda.get_device_name(), flush=True)
    for i in range(len(records), STEPS):
        draw, ref = draws[i], control[i]
        step = i + 1
        assert int(draw["step"]) == step
        raw = lerobot_collate_fn([train[int(draw["global_index"])]])
        uid = train.run_uids[int(raw["episode_index"][0])]
        frame = int(raw["frame_index"][0])
        assert uid == draw["run_uid"] and frame == int(draw["frame"]) and uid not in held.run_uids
        valid = ~raw["action_is_pad"]
        assert raw["action"].shape == (1, HORIZON, 7)
        assert int(valid.sum()) == int(draw["valid_steps"])
        assert int((raw["gripper_hold"] * valid).sum()) == int(draw["hold_steps"])
        batch = no_tactile_inputs(raw, pre, training=True)
        torch.manual_seed(SEED + step * 199)
        torch.cuda.manual_seed_all(SEED + step * 199)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = policy(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at update {step}")
        loss.backward()
        # In this architecture state_proj sees 32 slots, of which the final 25 are constant zero.
        assert not policy.model.state_proj.weight.grad[:, 7:].count_nonzero()
        grad = torch.nn.utils.clip_grad_norm_(params, top.optimizer.grad_clip_norm, error_if_nonfinite=True)
        rate = float(optimizer.param_groups[0]["lr"])
        assert rate == float(ref["lr"])
        optimizer.step()
        lr.step()
        records.append(
            {
                "step": step,
                "run_uid": uid,
                "frame": frame,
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
                "step",
                step,
                "mode loss",
                round(records[-1]["mode_bce"], 4),
                "elapsed",
                round(time.monotonic() - start, 1),
                flush=True,
            )
        if step % 64 == 0:
            state = {
                "identity": identity,
                "records": records,
                "weights": learned_tensors(policy),
                "optimizer": optimizer.state_dict(),
                "scheduler": lr.state_dict(),
            }
            tmp = recovery.with_suffix(".tmp")
            torch.save(state, tmp)
            os.replace(tmp, recovery)
            save_csv(HERE / "no_tactile_training.csv", records)

    for row, ref in zip(records, control, strict=True):
        assert all(str(row[k]) == ref[k] for k in (*MATCH, "lr"))
    covered = sorted({r["run_uid"] for r in records if r["crosses_release"]})
    assert len(covered) == 8 and covered == previous["distinct_release_runs"]
    heads = learned_tensors(policy)
    signature = tensor_hash(heads)
    assert signature != INITIAL_SHA
    dest = HERE / "no_tactile_heads.safetensors"
    tmp = dest.with_suffix(".tmp")
    save_file(heads, tmp)
    os.replace(tmp, dest)
    save_json(
        HERE / "training.json",
        {
            "arm": "no_tactile",
            "updates": len(records),
            "seed": SEED,
            "schedule_sha": SCHEDULE_SHA,
            "common_base_initial_sha": INITIAL_SHA,
            "head_signature": signature,
            "adapter_sha256": adapter_sha,
            "parameters": {k: list(v.shape) for k, v in heads.items()},
            "model_input_keys": list(MODEL_INPUTS),
            "no_tactile_checks": {
                "raw_force_and_history_poison_invariant": True,
                "seven_normalized_joint_coordinates": True,
                "other_state_dimensions_zero": True,
                "updates_with_zero_gradient_in_padding": STEPS,
            },
            "matched_original_frames_and_learning_rates": len(records),
            "training_release_runs": covered,
            "sampled_release_windows": sum(r["crosses_release"] for r in records),
            "gpu": torch.cuda.get_device_name(),
            "node": os.uname().nodename,
            "torch": str(torch.__version__),
            "job": os.environ.get("SLURM_JOB_ID"),
        },
    )
    print("Finished", len(records), "matched no-tactile updates", flush=True)


if __name__ == "__main__":
    run()
