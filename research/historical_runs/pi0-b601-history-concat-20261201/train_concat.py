"""Fit the single-state-token history model on the exact matched A/C curriculum."""

import csv
import hashlib
import json
import os
import time
from pathlib import Path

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
from history_tools import CONTROL, INIT_SHA, SCHEDULE_SHA, NativeWindows
from history_tools import HERE as C_RUN
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.collate import lerobot_collate_fn
from safetensors.torch import save_file

from concat_model import open_concat_model, verify_fusion, with_concat_history

HERE = Path(__file__).resolve().parent
MATCH = (
    "step",
    "run_uid",
    "frame",
    "draw",
    "hold_steps",
    "valid_steps",
    "crosses_release",
)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    schedule = CONTROL / "sampling.csv"
    assert file_hash(schedule) == SCHEDULE_SHA
    draws = [r for r in read_rows(schedule) if r["arm"] == "new"]
    current_rows = read_rows(CONTROL / "new_training.csv")
    history_rows = read_rows(C_RUN / "history_training.csv")
    c_record = json.loads((C_RUN / "training.json").read_text())
    assert len(draws) == len(current_rows) == len(history_rows) == STEPS == 512
    assert all(
        d[k] == a[k] == c[k]
        for d, a, c in zip(draws, current_rows, history_rows, strict=True)
        for k in MATCH
    )
    top, train, held, pre = setup()
    policy, base_hash = open_concat_model(top.policy, train.meta.stats)
    initial = tensor_hash(learned_tensors(policy))
    enc_init = tensor_hash(dict(policy.history_encoder.named_parameters()))
    assert enc_init == c_record["encoder_param_initial_sha"]
    optimizer, scheduler = make_optimizer_and_scheduler(top, policy)
    params = [p for p in policy.parameters() if p.requires_grad]
    policy.train()
    windows = NativeWindows(train.run_uids)
    recovery = HERE / "progress.pt"
    identity = {
        "schedule_sha": SCHEDULE_SHA,
        "initial_sha": initial,
        "encoder_file": INIT_SHA,
        "implementation_sha": file_hash(HERE / "concat_model.py"),
    }
    raw = lerobot_collate_fn([train[int(draws[0]["global_index"])]])
    w, anchor = windows.get(
        draws[0]["run_uid"],
        int(draws[0]["frame"]),
        raw["observation.tactile"][0].numpy(),
    )
    obs = _preprocess_dataset_batch(raw, list(RENAME), RENAME, pre)
    checks = verify_fusion(policy, obs, w, anchor)
    records = []
    if recovery.exists():
        state = torch.load(recovery, map_location="cpu", weights_only=True)
        assert state["identity"] == identity
        apply_tensors(policy, state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        records = state["rows"]
    since = time.monotonic()
    print("Starting B at", len(records), "fusion checks", checks, flush=True)
    for i in range(len(records), STEPS):
        row = draws[i]
        step = i + 1
        assert int(row["step"]) == step
        raw = lerobot_collate_fn([train[int(row["global_index"])]])
        uid = train.run_uids[int(raw["episode_index"][0])]
        frame = int(raw["frame_index"][0])
        assert (
            uid == row["run_uid"]
            and frame == int(row["frame"])
            and uid not in held.run_uids
        )
        assert "observation.force_target" not in raw and raw[
            "observation.tactile"
        ].shape == (1, 2)
        valid = ~raw["action_is_pad"]
        assert int(valid.sum()) == int(row["valid_steps"])
        assert int((valid * raw["gripper_hold"]).sum()) == int(row["hold_steps"])
        w, anchor = windows.get(uid, frame, raw["observation.tactile"][0].numpy())
        clean = _preprocess_dataset_batch(raw, list(RENAME), RENAME, pre)
        torch.manual_seed(SEED + step * 199)
        torch.cuda.manual_seed_all(SEED + step * 199)
        optimizer.zero_grad(set_to_none=True)
        features = policy.history_encoder(w, anchor)
        batch = with_concat_history(clean, features)
        assert "tactile_history_token" not in batch
        loss, metrics = policy(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at {step}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            params, top.optimizer.grad_clip_norm, error_if_nonfinite=True
        )
        encoder_grad = (
            sum(
                float(p.grad.detach().square().sum())
                for p in policy.history_encoder.parameters()
                if p.grad is not None
            )
            ** 0.5
        )
        rate = float(optimizer.param_groups[0]["lr"])
        assert rate == float(current_rows[i]["lr"]) == float(history_rows[i]["lr"])
        count, active = int(w.valid_mask.sum()), int(features is not None)
        assert count == int(history_rows[i]["history_samples"]) and active == int(
            history_rows[i]["has_token"]
        )
        optimizer.step()
        scheduler.step()
        records.append(
            {k: row[k] for k in MATCH}
            | {
                "history_samples": count,
                "has_token": active,
                "encoder_grad_after_clip": encoder_grad,
                "lr": rate,
                "loss": float(loss.detach()),
                "mode_bce": float(metrics["mode_bce"]),
                "motion_loss": float(metrics["motion_loss"]),
                "grad_norm": float(grad),
            }
        )
        if step == 1 or step % 32 == 0:
            print(
                "B step",
                step,
                "mode_bce",
                round(records[-1]["mode_bce"], 4),
                "elapsed",
                round(time.monotonic() - since, 1),
                flush=True,
            )
        if step % 64 == 0:
            state = {
                "identity": identity,
                "weights": learned_tensors(policy),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rows": records,
            }
            torch.save(state, HERE / "progress.tmp")
            os.replace(HERE / "progress.tmp", recovery)
            save_csv(HERE / "b_training.csv", records)
    assert len(records) == STEPS
    for r, a, c in zip(records, current_rows, history_rows, strict=True):
        assert all(str(r[k]) == a[k] == c[k] for k in (*MATCH, "lr"))
    final = learned_tensors(policy)
    enc_final = tensor_hash(dict(policy.history_encoder.named_parameters()))
    grad_steps = sum(r["encoder_grad_after_clip"] > 0 for r in records)
    assert enc_final != enc_init and grad_steps > 0
    covered = sorted({r["run_uid"] for r in records if int(r["crosses_release"])})
    assert len(covered) == 8 and covered == c_record["training_release_runs"]
    save_file(final, HERE / "b_heads.tmp")
    os.replace(HERE / "b_heads.tmp", HERE / "b_heads.safetensors")
    save_json(
        HERE / "training.json",
        {
            "arm": "state_concat",
            "updates": len(records),
            "schedule_sha": SCHEDULE_SHA,
            "seed": SEED,
            "common_base_initial_sha": base_hash,
            "initial_parameter_sha": initial,
            "init_encoder_file_sha": INIT_SHA,
            "encoder_param_initial_sha": enc_init,
            "encoder_param_final_sha": enc_final,
            "head_signature": tensor_hash(final),
            "training_release_runs": covered,
            "sampled_release_windows": sum(int(r["crosses_release"]) for r in records),
            "nonzero_encoder_gradient_steps": grad_steps,
            "active_windows": sum(r["has_token"] for r in records),
            "matched_original_frames_and_learning_rates": len(records),
            "native_window_ms": 1500,
            "parameters": {k: list(v.shape) for k, v in final.items()},
            "trainable_parameter_count": sum(p.numel() for p in params),
            "fusion_checks": checks,
            "fusion": "One state token from linear(cat([padded current state, native pooled history]), cat([W_state,W_native_projection],dim=1), state_bias)",
            "missing_history": "zero 18-feature block",
            "implementation_sha": identity["implementation_sha"],
            "gpu": torch.cuda.get_device_name(),
            "node": os.uname().nodename,
            "torch": str(torch.__version__),
            "job": os.environ.get("SLURM_JOB_ID"),
        },
    )
    print(
        "Finished B, 512 matched updates, 8 releases covered, trained encoder verified",
        flush=True,
    )


if __name__ == "__main__":
    run()
