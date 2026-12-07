import torch

from lerobot.policies.pi0.grounded_task import B601GroundedSemantics, number_candidates


def test_numbers_are_candidates_in_utterance_order_and_values_are_hidden_from_assignment_network():
    a = number_candidates("Use 3.75 N on the bottle and 2 N on the plush. Wait 8 seconds.")
    b = number_candidates("Use 6 N on the bottle and 9.25 N on the plush. Wait 4 seconds.")
    assert a[0] == b[0] and a[2] == b[2]
    assert a[1] == [3.75, 2.0, 8.0] and b[1] == [6.0, 9.25, 4.0]
    assert [a[0][i] for i in a[2]] == ["0"] * 3


def test_learned_visual_class_changes_pointer_and_cancellation_suppresses_active_force():
    binding = torch.tensor([[4.0, -2, -2], [-2, 4, -2], [-2, -2, 4]])
    role = torch.tensor([[-3.0, 5, -3, -3, -3], [-3, 5, -3, -3, -3]])
    phase = torch.tensor([5.0, -2, -2, -2, -2])
    order = torch.tensor([0.0, 5, 0])
    args = (phase, binding, role, order, [0, 1, 2], [3.5, 5.25, 9])
    assert B601GroundedSemantics.interpret(torch.tensor([3.0, 0]), *args)["active_force_N"] == 3.5
    assert B601GroundedSemantics.interpret(torch.tensor([0.0, 3]), *args)["active_force_N"] == 5.25
    role[0] = torch.tensor([-3.0, -3, -3, -3, 5])
    cancelled = B601GroundedSemantics.interpret(torch.tensor([3.0, 0]), *args)
    assert cancelled["bound_force_N"] == 3.5 and cancelled["active_force_N"] is None
    assert cancelled["grasp_authorization_probability"] < 0.01
