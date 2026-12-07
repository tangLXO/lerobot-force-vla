from dataclasses import replace

import pytest

from lerobot.policies.pi0.stage8_binding import decide, quantities, rule_program
from lerobot.policies.pi0.stage_binding_guard import constrain_stage, explicit_stage_slots

NAMES = {"bottle": ["flask"], "plush": []}


def raw(sentence, phase):
    return decide(rule_program(sentence, NAMES, phase), sentence, "bottle", phase, 0.8, 0.1, producer="L2")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Grasp the bottle with 3 N; hold the bottle with 5 N.", (0, 1)),
        ("Hold the flask with 300 cN and pick up the flask with 3 N.", (1, 0)),
        ("Carry the bottle at 7000 mN. Grip the bottle using 5 N.", (1, 0)),
    ],
)
def test_phase_order_fields_and_exact_unit(text, expected):
    phases = explicit_stage_slots(text, NAMES, "bottle")
    for phase, idx in zip(("grasp", "hold"), expected, strict=True):
        slot = quantities(text)[idx]
        d = replace(raw(text, phase), active_force_N=3.0, refusal=None)
        answer = constrain_stage(d, phases)
        assert answer.slot_index == idx and answer.active_force_N == float(slot.newtons)
        a, b = answer.selected_span["start"], answer.selected_span["end"]
        assert text[a:b] == slot.raw
        assert (answer.grasp_probability, answer.release_probability, answer.intent) == (
            d.grasp_probability,
            d.release_probability,
            d.intent,
        )


@pytest.mark.parametrize(
    "text",
    [
        "Cancel the task. Do not hold the bottle. The old values were 3 N and 5 N.",
        "Grip the bottle. The undecided setting is 3 N or 5 N.",
        "Hold the bottle with 3 N; hold the bottle with 5 N.",
        "Grasp the bottle with 3 N; hold the bottle with 5.",
    ],
)
def test_neither_ambiguous_nor_cancelled_grants_a_new_target(text):
    d = constrain_stage(raw(text, "hold"), explicit_stage_slots(text, NAMES, "bottle"))
    assert d.selected_span is None and d.active_force_N is None
    assert d.release_probability == 0 and d.grasp_probability == 0


def test_out_of_scope_multireference_and_existing_refusal_are_preserved():
    text = "Grasp the bottle with 3 N; hold the plush with 5 N."
    d = raw(text, "grasp")
    assert constrain_stage(d, explicit_stage_slots(text, NAMES, "bottle")) == replace(
        d, producer="L2_explicit_stage_guard"
    )
    text = "Grasp the bottle with 3 N; hold the bottle with 5 N."
    d = replace(raw(text, "hold"), active_force_N=None, refusal="null_or_uncertain_pointer")
    assert constrain_stage(d, explicit_stage_slots(text, NAMES, "bottle")) == replace(
        d, producer="L2_explicit_stage_guard"
    )
