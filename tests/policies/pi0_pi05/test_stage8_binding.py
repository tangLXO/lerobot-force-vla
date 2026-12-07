import re

import pytest
import torch

from lerobot.force_control.async_plan import Attempt
from lerobot.force_student.portable_feedback import PortableTask, SourceStamp
from lerobot.policies.pi0.stage8_binding import (
    SpanBindingPolicy,
    decide,
    masked_sentence,
    quantities,
    reference_features,
    rule_program,
)


def tokens_for_masked(text):
    masked = masked_sentence(text, quantities(text))
    offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", masked)]
    return torch.arange(len(offsets) * 48, dtype=torch.float32).reshape(-1, 48) / 100, offsets


def test_verbatim_spans_normalization_and_ambiguous_units():
    text = "Use 1,250 mN, .25 newtons or 2.5e2 cN. A 5 second wait, −3 N, 2 MN and 4 N/mm have no usable force here."
    slots = quantities(text)
    assert [q.newtons for q in slots] == ["1.25", "0.25", "2.5", None, None, None, None]
    assert all(text[q.start : q.end] == q.raw for q in slots)
    assert quantities("2.123456789012345678901234567891 N")[0].newtons == "2.123456789012345678901234567891"
    assert quantities("1,25 N") == []


def test_reference_geometry_is_invariant_to_number_values_and_vocabulary_order():
    names = {"puck": [], "ring": [], "sponge": [], "block": []}
    a = "Move the puck at 2 N, ring at 3 N, sponge at 4 N and block at 5 N."
    b = "Move the puck at 7.125 N, ring at 13 N, sponge at .25 N and block at 200 N."
    assert masked_sentence(a, quantities(a)) == masked_sentence(b, quantities(b))
    h, t = tokens_for_masked(a)
    for name in names:
        f1 = reference_features(a, names, name, "grasp", h, t)
        f2 = reference_features(b, dict(reversed(list(names.items()))), name, "grasp", h, t)
        assert all(torch.equal(x, y) for x, y in zip(f1, f2, strict=True))
        assert f1[1].shape[0] == 4
    model = SpanBindingPolicy().eval()
    pa = model.program(a, names, "grasp", h, t)
    pb = model.program(b, dict(reversed(list(names.items()))), "grasp", h, t)
    assert pa == pb and len(pa) == 4
    assert len(pa["puck"]["span_probabilities"]) == 5


def test_same_amount_keeps_distinct_spans_and_independent_support():
    task = "Move the ring at 250 cN and the puck at 2.5 N."
    vocab = {"puck": [], "ring": []}
    p = rule_program(task, vocab, "grasp")
    a, b = (decide(p, task, r, "grasp", 1.0, 0.0, producer="L0") for r in ("ring", "puck"))
    assert a.active_force_N == b.active_force_N == 2.5 and a.slot_index != b.slot_index
    identity = Attempt("instructions", 1, "grasp-1", 4, "puck")
    stamp = SourceStamp(identity, 1, 30, 50, "L0")
    portable = b.to_portable(stamp, mode="position_follow")
    assert PortableTask.from_payload(portable.to_payload()) == portable
    start, end = portable.condition.source_span
    assert task[start:end] == "2.5" and portable.support is None and portable.opening is None
    assert portable.release_probability == 0


def test_missing_force_or_object_has_no_proposal():
    s = "Hold the bottle for 5 seconds."
    vocab = {"bottle": [], "ring": []}
    p = rule_program(s, vocab, "hold")
    for name in vocab:
        output = decide(p, s, name, "hold", 1.0, 1.0, producer="L0")
        assert output.active_force_N is None and output.grasp_probability == output.release_probability == 0
    with pytest.raises(ValueError):
        decide(p, s, "bottle", "hold", float("nan"), 1.0, producer="L0")
