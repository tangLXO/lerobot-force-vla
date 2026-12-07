"""Fixed-budget paired pilot adaptation, preserving the old causal checkpoint."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from lerobot.force_control.trace import validate_trace
from lerobot.force_student import data
from lerobot.force_student.causal import CausalRegressionInference, ObservationHistory, OwnerObservationContext, observation_packet
from check_no_force_inputs import CHECKPOINT, REMOVED, project

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


def load_windows(stream, norm):
    assert validate_trace(stream)["valid"]
    rows = [json.loads(s) for s in (stream / "control.jsonl").read_text().splitlines()]
    observer = ObservationHistory(norm)
    context = OwnerObservationContext(rows[0]["run_uid"], "same_recorded_coordinates", 60_000_000)
    x, y, ticks, dt = [], [], [], []
    for row in rows:
        window, _ = observer.observe(observation_packet(row, context, "fixed_training_checkpoint"))
        if data.student_decision(row) and row.get("label_valid") and row.get("teacher_active"):
            assert window is not None and row["send_status"] == "submitted"
            x.append(window)
            y.append(row["u_label_deg_s"])
            ticks.append(row["tick_id"])
            dt.append(row["dt_control_s"])
        observer.finish(row)
    return torch.from_numpy(np.stack(x)), torch.tensor(y, dtype=torch.float32), ticks, np.asarray(dt)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    target = OUT / "paired_finetune"
    target.mkdir(exist_ok=False)
    original = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    inference = CausalRegressionInference(CHECKPOINT)
    norm = original["normalization"]
    paths = sorted(p for folder in ("bottle_contact_ip_timing_20261117", "bottle_contact_ip_timing_5s_20261117")
                   for p in (ROOT / "outputs" / folder).glob("*_next_tick/run/stream"))
    heldout = OUT / "01_teacher_shadow/run/stream"
    batches = [load_windows(p, norm) for p in paths]
    x = torch.cat([b[0] for b in batches])
    y = torch.cat([b[1] for b in batches])
    vx, vy, vticks, vdt = load_windows(heldout, norm)
    yn = (y - norm["action_mean_deg_s"]) / norm["action_scale_deg_s"]
    protocol = {"seed": 42, "epochs": 20, "batch_size": 128, "optimizer": "AdamW", "lr": .0001,
        "weight_decay": .01, "loss": "mean squared normalized action error", "selection": "fixed final epoch; no validation-based checkpoint selection",
        "initialization": str(CHECKPOINT), "initial_sha256": inference.identity["sha256"], "normalization": "unchanged old checkpoint",
        "training_runs": [str(p) for p in paths], "training_actions": len(x), "validation_run": str(heldout), "validation_actions": len(vx),
        "no_force_removed_all_history": REMOVED, "independence_limit": "Same bottle/day; heldout run is only a pilot validation, not object/session generalization",
        "input_hashes": {str(p / "control.jsonl"): hashlib.sha256((p / "control.jsonl").read_bytes()).hexdigest() for p in [*paths, heldout]}}
    (target / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    results = {}
    for condition in ("force", "no_force"):
        torch.manual_seed(42)
        model = copy.deepcopy(inference.model).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0001, weight_decay=.01)
        train_x = x if condition == "force" else project(x)
        val_x = vx if condition == "force" else project(vx)
        generator = torch.Generator().manual_seed(42)
        epochs = []
        for epoch in range(20):
            order = torch.randperm(len(x), generator=generator)
            for indices in order.split(128):
                optimizer.zero_grad(set_to_none=True)
                loss = (model(train_x[indices]) - yn[indices]).square().mean()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                pred = model(val_x) * norm["action_scale_deg_s"] + norm["action_mean_deg_s"]
                epochs.append({"epoch": epoch + 1, "validation_rate_mae_deg_s": float((pred - vy).abs().mean())})
        model.eval()
        if condition == "no_force":
            with torch.no_grad():
                from lerobot.force_student.causal import FEATURES
                model.gru.weight_ih_l0[:, [FEATURES.index(n) for n in REMOVED]] = 0
        checkpoint = {**original, "state_dict": model.state_dict(),
            "pilot_adaptation": {"condition": condition, "epochs": 20, "seed": 42, "removed_input_features": list(REMOVED) if condition == "no_force" else [],
                                 "initial_sha256": inference.identity["sha256"]}}
        path = target / (condition + ".pt")
        torch.save(checkpoint, path)
        deployed = CausalRegressionInference(path)
        with torch.inference_mode():
            expected = model(val_x) * norm["action_scale_deg_s"] + norm["action_mean_deg_s"]
        # Match production single-window inference, allowing batch BLAS rounding.
        reproduced = np.asarray([deployed._forward(w.numpy())[0] for w in vx])
        np.testing.assert_allclose(reproduced, expected.numpy(), rtol=1e-4, atol=1e-4)
        first = []
        for stream, b in zip(paths, batches, strict=True):
            rate = deployed._forward(b[0][0].numpy())[0]
            first.append({"source": str(stream), "tick": b[2][0], "student_delta_deg": rate * b[3][0], "teacher_delta_deg": float(b[1][0]) * b[3][0]})
        first.append({"source": str(heldout), "tick": vticks[0], "student_delta_deg": reproduced[0] * vdt[0], "teacher_delta_deg": float(vy[0]) * vdt[0]})
        results[condition] = {"checkpoint": str(path), "sha256": deployed.identity["sha256"], "epochs": epochs,
            "first_feedback": first, "validation_delta_mae_deg": float(np.mean(abs(reproduced - vy.numpy()) * vdt)),
            "validation_max_abs_delta_deg": float(np.max(abs(reproduced * vdt))), "production_loaded": True}
        print(json.dumps({"condition": condition, "first_feedback": first, "validation_delta_mae_deg": results[condition]["validation_delta_mae_deg"]}), flush=True)
    (target / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
