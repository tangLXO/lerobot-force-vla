"""Local, CPU-only comparison against the supplied independent experiment."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch

from lerobot.force_student.causal import CONTRACT, CausalRegressionInference
from lerobot.force_student.inference import load_inference


def main():
    root = Path.home() / "Desktop/force-vla-cerebellum-offline-20261111"
    source = root / "cerebellum.py"
    spec = importlib.util.spec_from_file_location("independent_cerebellum", source)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261112)
    windows = rng.normal(size=(32, 20, 10)).astype(np.float32)
    for i, window in enumerate(windows):
        count = min(i + 1, 20)
        window[:-count] = 0
        window[-count:, -1] = 1
    results = []
    for seed in (42, 43, 44):
        path = root / f"run_006_causal_history/regression_causal_seed{seed}.pt"
        before = (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        deployed = CausalRegressionInference(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = reference.Regression().eval()
        model.load_state_dict(checkpoint["state_dict"])
        errors = []
        with torch.inference_mode():
            for window in windows:
                expected = model(torch.from_numpy(window[None])).item()
                expected = expected * checkpoint["normalization"]["action_scale_deg_s"] + checkpoint["normalization"]["action_mean_deg_s"]
                actual, _ = deployed._forward(window)
                errors.append(abs(expected - actual))
        assert max(errors) == 0
        assert before == (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        results.append({"seed": seed, "checkpoint": str(path), "sha256": before[0],
                        "windows": len(windows), "max_abs_rate_difference_deg_s": max(errors)})
    flow = root / "run_006_causal_history/flow_causal_seed42.pt"
    try:
        load_inference(flow, history_contract=CONTRACT)
    except ValueError as exc:
        rejection = str(exc)
    else:
        raise AssertionError("Flow checkpoint unexpectedly accepted")
    baseline_path = Path(os.environ["TEMP"]) / "causal-integration-review-20261112/inference.py"
    spec = importlib.util.spec_from_file_location("lerobot.force_student._review_baseline", baseline_path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    legacy_results = []
    for relative in (
        "mlp_initial_20261103/last.pt", "gru_initial_20261103/last.pt",
        "position_ablation_20261104/gru_relative/last.pt",
        "position_feedback_age_ablation_20261104/gru_relative_no_age/last.pt",
    ):
        path = Path("outputs/force_student") / relative
        before = (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        old, current = baseline.StudentInference(path), load_inference(path)
        errors = []
        for i in range(25):
            anchor = 1_000_000_000 + i * 20_000_000
            row = {
                "tick_id": i, "run_uid": "synthetic-audit", "epoch": int(i >= 15),
                "decision_anchor_ns": anchor, "force_timestamp_ns": anchor - 1_000_000,
                "force_arrival_timestamp_ns": anchor, "feedback_received_ns": anchor,
                "force_valid": True, "feedback_valid": True, "force_max_age_ms": 50,
                "joint_feedback_max_age_ms": 50, "force_left_N": 1.0 + i / 25,
                "force_right_N": 1.2, "force_target_effective_N": 2.0,
                "q_measured_deg": -20.0, "q_prev_sent_deg": -21.0, "close_sign": -1,
                "contact_force_threshold_N": 0.1, "dt_control_s": 0.02,
                "event": "student_episode" if i == 20 else None,
                "gripper_action_source": "teacher" if i < 10 else "student",
            }
            a, b = old.step(row), current.step(row)
            assert a["history_count"] == b["history_count"] and a["history_reset"] == b["history_reset"]
            assert a["candidate_deg"] == b["candidate_deg"]
            errors.append(abs(a["rate_deg_s"] - b["rate_deg_s"]))
        assert max(errors) == 0
        assert before == (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        legacy_results.append({"checkpoint": str(path.resolve()), "sha256": before[0],
                               "ticks": 25, "max_abs_rate_difference_deg_s": max(errors),
                               "candidates_and_history_equal": True})
    report = {"contract": CONTRACT, "device": "cpu", "hardware_connected": False,
              "reference_source": str(source), "reference_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "checkpoints": results, "flow_rejection": rejection, "legacy": legacy_results,
              "claim": "Numerical compatibility only; no hardware, timing or policy-quality claim."}
    Path(__file__).with_name("checkpoint_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
