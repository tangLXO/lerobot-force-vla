"""Adapt an already-held object's task role into a scoped, explicit B601 release proposal."""

import math
import re
from dataclasses import replace

from lerobot.force_student.portable_feedback import OpeningReference
from lerobot.policies.pi0.stage8_binding import quantities

# The existing heads emit task roles ("transfer"/"hold"), not a separate opening-action token.
# This deterministic adapter supports explicit post-support directives in the development grammar.
_SUPPORT = r"(?:the (?:object|bottle|plush|item)|it) is (?:supported|stable)"
_OPEN = r"(?:open(?: the gripper)?|release (?:it|the object)|let (?:it|the object) go)"
_AFTER_SUPPORT = re.compile(
    rf"\b(?:{_OPEN} (?:once|after|when) {_SUPPORT}|(?:set|put) (?:it|the object) down (?:stably )?and (?:then )?{_OPEN})\s*[.!]?\s*$",
    re.I,
)
_WITHHOLD = re.compile(
    r"\b(?:not|never|avoid|cancel|revoke|unless|without|keep holding|keep gripping|continue holding|maintain|until further notice)\b|n't\b",
    re.I,
)


def _affirmative_prefix(text, stop, decision):
    """Recognize a direct grasp command with the selected numerical source before the release clause."""
    slots = quantities(text[:stop])
    selected = decision.selected_span
    if len(slots) != 1 or selected is None or slots[0].newtons is None or slots[0].start != selected["start"]:
        return False
    slot = slots[0]
    # Reject quoted instructions, additional unresolved conditions and metalinguistic examples.
    lead = text[: slot.start]
    return bool(
        re.fullmatch(
            r"\s*(?:grip|grasp|hold|pick up)\s+(?:the\s+)?(?:[\w-]+\s+){1,5}(?:with|at|using)\s*", lead, re.I
        )
        and re.fullmatch(r"\s*(?:and\s+|,\s*(?:carry it,\s*)?)", text[slot.end : stop], re.I)
    )


def held_packet(decision, stamp, instruction, object_refs, *, support=None, opening=None):
    """Prepare an Owner proposal for the held state from a binding readout and the original instruction.

    The caller passes all entity classes mentioned in the instruction, not a selected subset. A
    single unambiguous object, affirmative release clause, active force and eligible raw role are
    required. The existing model's release score is kept separately from the deterministic veto.
    """
    packet = decision.to_portable(stamp, mode="force_feedback", support=support, opening=opening)
    scope_ok = set(object_refs) == {decision.object_ref} and decision.object_ref is not None
    clause = _AFTER_SUPPORT.search(instruction)
    if decision.intent == "cancel":
        reason = "cancelled"
    elif decision.subtask != "hold":
        reason = "not_a_held_phase_readout"
    elif not scope_ok:
        reason = "ambiguous_object_scope"
    elif _WITHHOLD.search(instruction) or re.search(r"\b(?:if|whether|might|maybe)\b", instruction, re.I):
        reason = "withholding_or_conditional_language"
    elif not clause or not _affirmative_prefix(instruction, clause.start(), decision):
        reason = "no_supported_release_directive"
    elif (
        decision.intent not in ("transfer", "release") or decision.active_force_N is None or decision.refusal
    ):
        reason = "raw_role_or_binding_does_not_authorize_transfer"
    else:
        reason = "explicit_single_object_post_support_release"
    authorize = reason == "explicit_single_object_post_support_release"
    intent = "release" if authorize else ("cancel" if reason == "cancelled" else "hold")
    # In the held phase the gripper is already owned. Do not grant a second grasp at release.
    packet = replace(
        packet,
        intent=intent,
        mode="position_follow" if authorize else "force_feedback",
        grasp_probability=None,
        release_probability=decision.release_probability if authorize else 0.0,
    )
    return packet, {
        "adapter": "explicit_held_release_clause_v1",
        "raw_role": decision.intent,
        "raw_grasp_probability": decision.grasp_probability,
        "raw_release_probability": decision.release_probability,
        "decision": reason,
        "release_clause_span": [clause.start(), clause.end()] if clause else None,
        "release_clause": clause.group() if clause else None,
        "emitted_intent": intent,
        "emitted_release_probability": packet.release_probability,
    }


def opening_from_stroke(owner, observation, stamp, travel_deg):
    """Anchor the shared planner's opening travel to the last actual submission at this observation."""
    if (
        stamp.attempt != observation.attempt
        or stamp.sequence != observation.sequence
        or stamp.source_ns != observation.captured_ns
    ):
        raise ValueError("An opening action must identify its exact source observation")
    if not math.isfinite(travel_deg) or travel_deg <= 0:
        raise ValueError("Supply a positive opening travel from the frozen shared planner")
    anchor = owner.source_anchor(observation)
    if anchor is None:
        return None
    sign = owner.limits.close_sign
    return OpeningReference(stamp, anchor.gripper_deg, anchor.gripper_deg - sign * travel_deg, sign)
