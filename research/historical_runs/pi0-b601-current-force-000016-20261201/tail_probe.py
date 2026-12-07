"""Read-only test of the original B601 policy reduction on a real preprocessed tail batch."""
from unittest.mock import patch

import torch
import torch.nn.functional as F


@torch.inference_mode()
def check_tail(policy, batch, seed=417):
    assert not policy.training and policy.config.b601_tactile_mode
    pad = batch["action_is_pad"].bool()
    action = batch["action"]
    hold = batch["gripper_hold"]
    assert len(pad) == 1 and pad.any() and (~pad).any()
    assert pad.shape == hold.shape == action.shape[:2]
    assert torch.all(pad[:, 1:].to(torch.int8) >= pad[:, :-1].to(torch.int8))
    dim = policy.config.output_features["action"].shape[0]
    original_forward = policy.model.forward

    def run(inputs, replay=None):
        captured = []

        def tensor_output(*args, **kwargs):
            outputs = original_forward(*args, **kwargs) if replay is None else replay
            captured.append(outputs)
            return outputs

        device = next(policy.parameters()).device
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), patch.object(policy.model, "forward", tensor_output):
            torch.manual_seed(seed)
            total, metrics = policy.forward(inputs)
        assert len(captured) == 1
        return {"total": total.item(), "motion": metrics["motion_loss"], "mode": metrics["mode_bce"]}, captured[0]

    baseline, (flow, logits) = run(batch)
    pad = pad.to(logits.device)
    valid = ~pad
    hold = hold.to(logits)
    # Independent reference selects just the valid rows, without using implementation's multiply-then-sum.
    motion_ref = flow[:, :, :dim][valid].mean().item()
    mode_ref = F.binary_cross_entropy_with_logits(logits[valid], hold[valid]).item()
    oracle_ok = abs(baseline["motion"] - motion_ref) <= 1e-6 * max(1.0, abs(motion_ref)) and abs(baseline["mode"] - mode_ref) <= 1e-6 * max(1.0, abs(mode_ref))

    def pressure(mask):
        flow2 = flow.clone()
        logits2 = logits.clone()
        flow2[:, :, :dim] += 100 * mask[..., None]
        logits2[mask] = (1 - 2 * hold[mask]) * 100
        return run(batch, (flow2, logits2))[0]

    padded_error = pressure(pad)
    real_error = pressure(valid)
    repeated, _ = run(batch)
    perturbed = dict(batch)
    perturbed["action"] = action.clone()
    # Isolate indirect dependence of valid predictions on padded gripper target tokens.
    perturbed["action"][:, :, dim - 1] += pad.to(action) * 1.0
    via_actions, (flow_alt, logits_alt) = run(perturbed)
    hold_perturbed = dict(batch)
    current_hold = batch["gripper_hold"]
    hold_perturbed["gripper_hold"] = torch.where(pad.to(current_hold.device), 1 - current_hold.float(), current_hold.float()).to(current_hold.dtype)
    via_hold, _ = run(hold_perturbed)
    return {
        "seed": seed,
        "valid_steps": int(valid.sum()),
        "padding_steps": int(pad.sum()),
        "is_pad": pad[0].tolist(),
        "baseline": baseline,
        "same_inputs_repeated": repeated,
        "same_loss_repeat_exact": baseline == repeated,
        "selected_valid_motion_mean": motion_ref,
        "selected_valid_mode_bce": mode_ref,
        "valid_rows_match_actual_reducer": oracle_ok,
        "changed_only_padded_unreduced_errors_and_logits": padded_error,
        "changed_only_valid_unreduced_errors_and_logits": real_error,
        "direct_padded_contribution_zero": baseline == padded_error and real_error["motion"] > baseline["motion"] and real_error["mode"] > baseline["mode"] and oracle_ok,
        "padded_normalized_gripper_target_delta": 1.0,
        "loss_with_only_padded_hold_labels_toggled": via_hold,
        "same_loss_after_only_padded_hold_toggled_exact": baseline == via_hold,
        "loss_with_only_padded_gripper_targets_changed": via_actions,
        "valid_motion_loss_abs_diff_from_padded_targets": abs(via_actions["motion"] - baseline["motion"]),
        "valid_mode_bce_abs_diff_from_padded_targets": abs(via_actions["mode"] - baseline["mode"]),
        "valid_flow_element_max_abs_diff_from_padded_targets": (flow_alt[:, :, :dim][valid] - flow[:, :, :dim][valid]).abs().max().item(),
        "valid_mode_logit_max_abs_diff_from_padded_targets": (logits_alt[valid] - logits[valid]).abs().max().item(),
        "same_loss_after_only_padded_gripper_target_changed_exact": baseline == via_actions,
    }
