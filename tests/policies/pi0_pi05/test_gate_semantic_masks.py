from pathlib import Path

import torch


def test_force_loss_uses_only_grip_requests(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples/force_teacher"))
    from train_gate_semantics import losses

    # One current release, one position request, one grip with a missing target.
    intent_scores = torch.zeros(3, 3, requires_grad=True)
    slot_scores = torch.zeros(3, 2, requires_grad=True)
    labels = torch.tensor([2, 0, 1])
    slot = torch.zeros(3, dtype=torch.long)
    loss, _ = losses(lambda *_: (intent_scores, slot_scores), (None, None, None, labels, slot))
    loss.backward()
    assert torch.equal(slot_scores.grad[:2], torch.zeros(2, 2))
    assert slot_scores.grad[2, 0] < 0 < slot_scores.grad[2, 1]
    assert (intent_scores.grad.abs().sum(1) > 0).all()


def test_zero_force_retains_raw_prediction_and_never_grants_opening(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples/force_teacher"))
    from gate_semantics import SemanticReader

    reader = SemanticReader.__new__(SemanticReader)
    raw = {"intent": "RELEASE"}
    monkeypatch.setattr(
        reader,
        "_read",
        lambda *_: {
            "raw": raw,
            "selected_span": None,
            "intent": None,
            "gripper_intent": "RELEASE",
            "release_probability": 0.99,
            "grasp_probability": 0.0,
            "target_force_N": None,
            "target_valid": False,
        },
    )
    result = reader.predict("B3_after", "Unload the bottle to 0 N.", {})
    assert result["raw"] == raw
    assert result["refusal"] == "unsupported_zero_force"
    assert result["gripper_intent"] == "POSITION"
    assert result["release_probability"] == 0.0
    assert result["target_force_N"] is None and not result["target_valid"]
