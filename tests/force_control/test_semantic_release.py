"""The held-object adapter may narrow a language proposal, but cannot create an opening permission."""

from dataclasses import replace

import pytest

from examples.force_teacher.semantic_release import held_packet
from lerobot.force_control.async_plan import Attempt
from lerobot.force_student.portable_feedback import SourceStamp
from lerobot.policies.pi0.stage8_binding import decide, mentions, rule_program

VOCAB = {"bottle": [], "plush": ["toy"]}
STAMP = SourceStamp(Attempt("task", 0, "g", 0, "single_track"), 1, 100, 200, "B1_rule")


@pytest.mark.parametrize(
    "sentence",
    [
        "Grip the bottle with 3 N and open once the object is supported.",
        "Grasp the bottle at 3 N, carry it, set it down stably and then release it.",
    ],
)
def test_explicit_held_release_requires_the_existing_positive_permission(sentence):
    program = rule_program(sentence, VOCAB, "hold")
    d = decide(program, sentence, "bottle", "hold", 0, 0.004, producer="L0")
    packet, path = held_packet(d, STAMP, sentence, [m.name for m in mentions(sentence, VOCAB)])
    assert packet.intent == "release" and packet.release_probability == d.release_probability < 0.5
    assert packet.condition.target_force_N == 3 and packet.opening is packet.support is None
    assert sentence[slice(*path["release_clause_span"])] == path["release_clause"]


@pytest.mark.parametrize(
    "sentence",
    [
        "Even after support, maintain the bottle grip at 3 N.",
        "If I signal, grip the bottle with 3 N and open once the object is supported.",
        "Grip the bottle with 3 N and open once the plush is supported.",
        "Grip the bottle with 3 N.",
    ],
)
def test_unexecuted_clause_cannot_release_even_if_the_head_grants_permission(sentence):
    program = rule_program(sentence, VOCAB, "hold")
    d = decide(program, sentence, "bottle", "hold", 0, 1, producer="L0")
    d = replace(d, intent="transfer", release_probability=0.99)
    packet, path = held_packet(d, STAMP, sentence, [m.name for m in mentions(sentence, VOCAB)])
    assert path["raw_release_probability"] == 0.99
    assert packet.intent == "hold" and packet.mode == "force_feedback" and packet.release_probability == 0
