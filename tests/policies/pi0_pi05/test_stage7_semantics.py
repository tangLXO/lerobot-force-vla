from types import SimpleNamespace

import pytest
import torch

from lerobot.policies.pi0 import stage7_semantics
from lerobot.policies.pi0.stage7_semantics import (
    LanguageConditionHead,
    parse_bound_force,
    prepare_instruction,
)


def test_readout_ignores_masked_tokens_and_retains_both_object_slots():
    torch.manual_seed(41)
    model = LanguageConditionHead(width=12).eval()
    tokens = torch.randn(2, 5, 12)
    mask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.bool)
    perturbed = tokens.clone()
    perturbed[~mask] = 1000
    with torch.no_grad():
        force, latent, roles = model(tokens, mask)
        for a, b in zip((force, latent, roles), model(perturbed, mask), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert force.shape == (2, 2) and latent.shape == (2, 2, 8) and roles.shape == (2, 2, 5)
        torch.testing.assert_close(model.force(latent).squeeze(-1), force)
    with pytest.raises(ValueError, match="visible token"):
        model(tokens, torch.zeros_like(mask))


def test_shared_c2_payload_only_contains_selected_learned_latent():
    torch.manual_seed(52)
    head = LanguageConditionHead(width=12).eval()
    with torch.no_grad():
        head.force.bias.fill_(4.0)
    tokens = torch.randn(1, 5, 12)
    mask = torch.ones(1, 5, dtype=torch.bool)
    force, z, _ = head(tokens, mask)
    c1, c2 = head.source_conditions(tokens, mask, torch.tensor([0.2, 0.8]))
    assert c1.kind == "C1" and c1.target_force_N == pytest.approx(float(force[0, 1].detach()))
    assert c2.kind == "C2" and c2.target_force_N is None and c2.latent == tuple(z[0, 1].tolist())


def test_unmasked_instruction_respects_number_and_fails_on_truncation(monkeypatch):
    def tokenize(strings, **kwargs):
        ids = [[ord(ch) for ch in text] for text in strings]
        if not kwargs.get("return_tensors"):
            return SimpleNamespace(input_ids=ids)
        encoded = torch.tensor([row + [0] * (48 - len(row)) for row in ids])
        return SimpleNamespace(input_ids=encoded, attention_mask=encoded != 0)

    def frozen_tokens(policy, ids, mask):
        return ids.float()[:, :, None].expand(-1, -1, 4096)

    monkeypatch.setattr(stage7_semantics, "text_token_features", frozen_tokens)
    model = torch.nn.Linear(1, 1)
    encoded, mask = prepare_instruction(model, tokenize, ["Bottle 3 N", "Bottle 5 N"])
    assert not torch.equal(encoded[0], encoded[1]) and torch.equal(mask[0], mask[1])
    with pytest.raises(ValueError, match="complete task instruction"):
        prepare_instruction(model, tokenize, ["word " * 10 + "5 N"])


@pytest.mark.parametrize(
    ("instruction", "expected"),
    [
        ("Use 3 N for the bottle and 5 N for the plush. Wait 4 seconds.", (3, 5)),
        ("Use the toy at .5 newtons, then move the bottle at 3.25 N.", (3.25, 0.5)),
        ("Move the plush toy at 4 N. Hold it for 3 seconds.", (None, 4)),
        ("Move the bottle at 2 N, then hold the bottle at 4 N.", (None, None)),
        ("Move the bottle after 5 seconds.", (None, None)),
    ],
)
def test_rule_readout_respects_units_object_and_ambiguous_assignments(instruction, expected):
    assert tuple(parse_bound_force(instruction, obj) for obj in (0, 1)) == expected
