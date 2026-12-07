"""Audit a force-free input projection; no training, deployment, or hardware."""
import copy
import json
from pathlib import Path

import numpy as np
import torch

from lerobot.force_student.causal import CausalRegressionInference, FEATURES

OUT = Path(__file__).resolve().parent
CHECKPOINT = Path(r"C:\Users\BEAR\Desktop\force-vla-cerebellum-offline-20261111\run_006_causal_history\regression_causal_seed42.pt")
REMOVED = ("force_left_N", "force_right_N", "force_mean_N", "force_error_N", "force_age_s", "contact_estimate")
RETAINED = ("force_target_N", "reference_lead_deg", "dt_control_s")


def project(windows):
    """Erase measured-force information from every normalized history row."""
    result = windows.clone()
    result[..., [FEATURES.index(name) for name in REMOVED]] = 0
    return result


def main():
    torch.set_num_threads(1)
    torch.manual_seed(20261117)
    assert set(REMOVED).isdisjoint(RETAINED)
    assert set(REMOVED) | set(RETAINED) == set(FEATURES)
    student = CausalRegressionInference(CHECKPOINT)
    model = copy.deepcopy(student.model).eval()
    columns = [FEATURES.index(name) for name in REMOVED]
    windows = torch.randn(64, 20, 10)
    windows[..., -1] = 1
    changed = windows.clone()
    changed[..., columns] = torch.randn(64, 20, len(columns)) * 100
    with torch.inference_mode():
        reference = model(project(windows))
        assert torch.equal(reference, model(project(changed)))
        # A compiled zero-column checkpoint implements the same projection in
        # the existing loader, including the whole pre-contact/reset history.
        model.gru.weight_ih_l0[:, columns] = 0
        compiled = model(windows)
        assert torch.equal(reference, compiled)
        assert torch.equal(compiled, model(changed))
    differentiable = windows.clone().requires_grad_(True)
    model(differentiable).sum().backward()
    assert torch.count_nonzero(differentiable.grad[..., columns]).item() == 0
    assert torch.count_nonzero(differentiable.grad[..., [FEATURES.index(n) for n in RETAINED]]).item() > 0
    result = {"checkpoint_sha256": student.identity["sha256"], "removed_from_every_history_row": REMOVED,
        "retained": [*RETAINED, "history_valid"], "window_count": 64,
        "projection_invariance_exact": True, "compiled_gru_invariance_exact": True,
        "removed_input_gradient_exact_zero": True, "retained_input_gradient_nonzero": True,
        "saved_weights": False, "training_executed": False,
        "contract": "For a fair force-free comparison, apply this projection during matched fine-tuning and inference; compile zero GRU input columns only after training. Do not treat this untrained masked clone as the final no-force comparator.",
        "shared_force_paths": "Contact handoff, observation validity, independent Safety and evaluator retain force; ablation is the Student policy input only."}
    (OUT / "no_force_input_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
