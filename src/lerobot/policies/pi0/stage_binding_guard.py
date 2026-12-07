"""Opt-in explicit-phase constraint for the frozen rule and learned force-binding heads."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace

from .stage8_binding import BindingDecision, ForceSlot, mentions, quantities

# Match whole clauses so modifiers, comparisons, negation and references to other objects cannot
# quietly turn an example value into an instruction. This English diagnostic uses no gold annotations.
_SPLIT = re.compile(r"\s*(?:;|\.(?=\s|$)|,?\s+\b(?:and then|and|then)\b)\s*", re.I)
_PHASE_VERB = {"grasp": "grasp", "grip": "grasp", "pick up": "grasp", "hold": "hold", "carry": "hold"}
_CLAUSE = re.compile(
    r"(grasp|grip|pick up|hold|carry)\s+(?:the\s+)?@object\s+(?:with|at|using)\s+@force", re.I
)
_UNCERTAIN = re.compile(r"\b(?:undecided|unassigned|not yet decided|not assigned)\b", re.I)
_PROHIBITED = re.compile(
    r"^\s*(?:cancel|revoke|abort)\s+(?:the\s+)?(?:whole\s+)?task\s*[.!;]",
    re.I,
)


@dataclass(frozen=True)
class StageSlots:
    status: str
    by_stage: dict[str, ForceSlot]


def explicit_stage_slots(sentence, vocabulary, obj) -> StageSlots:
    refs = mentions(sentence, vocabulary)
    if {r.name for r in refs} != {obj}:
        return StageSlots("outside_single_object_grammar", {})
    if _PROHIBITED.search(sentence) or _UNCERTAIN.search(sentence):
        return StageSlots("withheld_negation_or_unresolved_value", {})
    slots = quantities(sentence)
    if len(slots) != 2:
        return StageSlots("outside_two_quantity_grammar", {})
    spans = [(r.start, r.end, "@object") for r in refs] + [(s.start, s.end, "@force") for s in slots]
    masking = sentence
    for start, end, token in sorted(spans, reverse=True):
        masking = masking[:start] + token + masking[end:]
    clauses = [c.strip() for c in _SPLIT.split(masking) if c.strip()]
    if len(clauses) != 2:
        return StageSlots("outside_two_explicit_clauses", {})
    phases = []
    for clause in clauses:
        phrase = _CLAUSE.fullmatch(clause.strip(", "))
        if not phrase:
            return StageSlots("outside_two_explicit_clauses", {})
        phases.append(_PHASE_VERB[phrase[1].lower()])
    if len(set(phases)) != 2 or any(s.newtons is None for s in slots):
        return StageSlots("withheld_conflicting_phase_or_unit", {})
    return StageSlots("explicit_stage_slots", dict(zip(phases, slots, strict=True)))


def constrain_stage(decision: BindingDecision, parsed: StageSlots) -> BindingDecision:
    """Keep learned intent/authority unchanged; an explicit refusal suppresses all numeric proposals."""
    result = replace(decision, producer=decision.producer + "_explicit_stage_guard")
    if parsed.status.startswith("withheld_"):
        return replace(
            result,
            slot_index=None,
            selected_span=None,
            bound_force_N=None,
            active_force_N=None,
            grasp_probability=0.0,
            release_probability=0.0,
            refusal=parsed.status,
        )
    if parsed.status != "explicit_stage_slots" or result.active_force_N is None or result.refusal is not None:
        return result
    selected = parsed.by_stage[result.subtask]
    return replace(
        result,
        slot_index=selected.index,
        selected_span=asdict(selected),
        bound_force_N=float(selected.newtons),
        active_force_N=float(selected.newtons),
    )
