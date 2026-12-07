import torch

from examples.force_teacher.arm_plan_encoding import decode_plan, encode_plan, signed_excursion_loss


def test_each_chunk_is_bound_to_its_own_observation_and_keeps_gripper_absolute():
    anchor = torch.tensor([[2, 3, 5, 7, 11, 13, -30], [4, 6, 8, 10, 12, 14, -50]]).float()
    mean = torch.arange(7).float() - 5
    scale = torch.arange(1, 8).float()
    target = anchor[:, None, :] + torch.arange(50).float()[None, :, None] / 4
    relative = encode_plan(target, anchor, mean, scale, relative=True)
    absolute = encode_plan(target, anchor, mean, scale, relative=False)
    torch.testing.assert_close(relative[:, :, -1], absolute[:, :, -1])
    torch.testing.assert_close(relative[:, 0, :6], torch.zeros((2, 6)))
    materialized = decode_plan(relative, anchor, mean, scale, relative=True)
    torch.testing.assert_close(materialized, target)
    torch.testing.assert_close(decode_plan(absolute, anchor, mean, scale, relative=False), target)
    # Mutating the observed state after decoding cannot shift an already received plan.
    anchor.add_(90)
    torch.testing.assert_close(materialized, target)


def test_shape_loss_uses_signed_motion_and_ignores_offset_gripper_and_padded_steps():
    target = torch.zeros(2, 4, 7)
    target[:, :, :6] = torch.arange(4)[None, :, None]
    valid = torch.tensor([[True, True, True, False], [True, False, False, False]])
    estimate = target + 13
    estimate[:, :, 6] = -1000
    estimate[:, 3, :] = 950
    assert signed_excursion_loss(estimate, target, valid).item() == 0
    reversed_motion = -target + 13
    # First source has squared excursion errors 4 and 16, second has no usable pair.
    assert signed_excursion_loss(reversed_motion, target, valid).item() == 5
    rng = torch.Generator().manual_seed(300)
    t = torch.tensor([0.7, 0.3])[:, None, None]
    noise = torch.randn(target.shape, generator=rng)
    xt = t * noise + (1 - t) * target
    expected_velocity = noise - target
    assert signed_excursion_loss(xt - t * expected_velocity, target, valid).item() < 1e-12
