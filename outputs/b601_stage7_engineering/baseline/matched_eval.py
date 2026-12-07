"""Reload endpoints through the stage-six native trainer, stop before its optimizer and reuse its scorer."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import stage6_observer as stage6
import torch

from lerobot.scripts import lerobot_train

HERE = Path(__file__).resolve().parent
OLD = Path(os.environ["STAGE6_RUN"])
SEEDS = (417, 101, 729, 2027)
STEPS = (2, 10)


def digest(path):
    """Hash the saved bytes actually consumed in this run."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CompletedInferenceError(Exception):
    """Exit the training entry point immediately after pure inference in its setup callback."""


class NativeReader:
    """Use the former trainer observer's exact read, preprocess, predict and decode operation."""

    preds = stage6.Diagnostics.preds

    def __init__(self, cfg, policy, pre, post):
        """Bind the same four fields read by the original observer's preds method."""
        self.cfg, self.p, self.pre, self.post = cfg, policy, pre, post


def difference(pred, ref):
    """Return joint-angle maximum absolute differences across the two denoising budgets."""
    return {str(n): float(np.max(np.abs(pred[n] - ref[n]))) for n in STEPS}


def check_math_mode(reader, dev, references, bank, out):
    """Measure the anchor with original flags first, then isolate each changed backend setting."""
    baseline = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.benchmark)
    assert baseline == (True, True)
    settings = {"trainer": baseline, "tf32_off_only": (False, True), "benchmark_off_only": (True, False)}
    diagnostic = {}
    for name, (tf32, benchmark) in settings.items():
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.benchmark = benchmark
        results = {}
        for uid, (frames, _, _, ref) in references.items():
            _, _, pred = reader.preds(dev, [(uid, int(f)) for f in frames[:4]], bank[417], STEPS)
            results[uid] = difference(pred, {n: v[:4] for n, v in ref.items()})
        diagnostic[name] = {"allow_tf32": tf32, "cudnn_benchmark": benchmark, "max_deg": results}
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.benchmark = baseline
    stage6.write(out / "math_settings.json", diagnostic)
    original = diagnostic["trainer"]["max_deg"]
    assert max(v for run in original.values() for v in run.values()) <= 1e-3, original


def measure(cfg, dev, policy, pre, post, arm):
    """Capture four actual forecasts per window and require the uniform 417 archive to rematch."""
    checkpoint = Path(cfg.checkpoint_path)
    paths = {
        "uniform": OLD / "training/extend/checkpoints/001000",
        "balanced": HERE / "balanced/checkpoints/001000",
        "parent": OLD.parent / "b601-stage5-paired500-20261202/training/A6/checkpoints/000500",
    }
    assert checkpoint.resolve() == paths[arm].resolve()
    assert (
        cfg.cudnn_deterministic is False
        and torch.backends.cuda.matmul.allow_tf32
        and torch.backends.cudnn.benchmark
    )
    bank_file = OLD / "multinoise/noise_bank.npz"
    hashes = json.loads((OLD / "multinoise/noise_bank.json").read_text())
    bank = {}
    with np.load(bank_file) as arrays:
        for seed in SEEDS:
            arr = arrays[str(seed)]
            assert arr.shape == (1, 50, 32) and arr.dtype == np.float32
            assert hashlib.sha256(arr.tobytes()).hexdigest() == hashes[str(seed)]
            bank[seed] = torch.from_numpy(arr).to(cfg.policy.device)
    np.testing.assert_array_equal(bank[417].cpu().numpy(), np.load(OLD / "train/paired_noise.npy"))
    protocol = json.loads((OLD / "train/paired_protocol.json").read_text())
    assert set(dev.run_uids) == set(protocol["held_out_run_uids"])
    original = OLD / "training/extend/diagnostics/step_001000"
    references = {}
    for uid in dev.run_uids:
        with np.load(original / f"dev_{uid}.npz") as archive:
            frames = archive["frame"]
            np.testing.assert_array_equal(frames, protocol["starts_by_run"][uid])
            references[uid] = (
                frames,
                archive["target"],
                archive["anchor"],
                {n: archive[f"pred_{n}"] for n in STEPS},
            )
    out = HERE / "predictions_matched" / arm
    out.mkdir(parents=True, exist_ok=True)
    reader = NativeReader(cfg, policy, pre, post)
    policy.eval()
    if arm == "uniform":
        check_math_mode(reader, dev, references, bank, out)
    weight = checkpoint / "pretrained_model/model.safetensors"
    receipt = {
        "optimizer_updates": 0,
        "checkpoint_sha": digest(weight),
        "noise_bank_sha256": digest(bank_file),
        "device": torch.cuda.get_device_name(),
        "job": os.environ["SLURM_JOB_ID"],
        "seeds": list(SEEDS),
        "denoising_steps": list(STEPS),
        "profile": "stage6_native_trainer_and_observer",
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "runs": {},
    }
    for uid, (frames, target, anchor, reference) in references.items():
        results = {n: [] for n in STEPS}
        anchor_error = {str(n): 0.0 for n in STEPS}
        for seed in SEEDS:
            draws = {n: [] for n in STEPS}
            for i in range(0, len(frames), 4):
                items = [(uid, int(f)) for f in frames[i : i + 4]]
                t, s, pred = reader.preds(dev, items, bank[seed], STEPS)
                np.testing.assert_array_equal(t, target[i : i + len(items)])
                np.testing.assert_array_equal(s, anchor[i : i + len(items)])
                for n in STEPS:
                    draws[n].append(pred[n])
            for n in STEPS:
                values = np.concatenate(draws[n])
                if arm == "uniform" and seed == 417:
                    anchor_error[str(n)] = float(np.max(np.abs(values - reference[n])))
                    assert anchor_error[str(n)] <= 1e-3, (uid, n, anchor_error)
                    values = reference[n]
                results[n].append(values)
        path = out / f"dev_{uid}.npz"
        np.savez_compressed(
            path,
            frame=frames,
            target=target,
            anchor=anchor,
            seeds=SEEDS,
            **{f"pred_{n}": np.stack(draws) for n, draws in results.items()},
        )
        receipt["runs"][uid] = {
            "windows": len(frames),
            "sha256": digest(path),
            "uniform_417_whole_grid_reload_max_deg": anchor_error if arm == "uniform" else None,
        }
    stage6.write(out / "receipt.json", receipt)
    print(json.dumps(receipt), flush=True)


def main():
    """Restore the full native state once, evaluate and prevent any additional optimizer operation."""
    arm = os.environ["S7_MATCHED_ARM"]
    assert arm in {"uniform", "balanced", "parent"}

    def evaluate(cfg, train, dev, policy, optim, sched, budget, pre, post, step):
        assert cfg.steps == step == budget.optimizer_updates == (500 if arm == "parent" else 1000)
        with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            measure(cfg, dev, policy, pre, post, arm)
        raise CompletedInferenceError

    def forbidden_update(*args, **kwargs):
        raise RuntimeError("An inference-only run tried to update the policy")

    stage6.setup = evaluate
    lerobot_train.update_policy = forbidden_update
    try:
        lerobot_train.main()
    except CompletedInferenceError:
        return
    raise RuntimeError("The inference callback did not run")


if __name__ == "__main__":
    main()
