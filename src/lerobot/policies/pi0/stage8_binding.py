"""B601 pilot variable-reference, source-span force binding with a frozen PI0 text tower."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from decimal import Decimal, DecimalException

import numpy as np
import torch
from torch import Tensor, nn

from .grounded_task import ROLES, LocalLanguageTaskHead
from .task_permissions import text_token_features

NUMBER = re.compile(
    r"(?<![\w.])(?<!\d,)[+−-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?!\d|[.,]\d)"
)
UNIT = re.compile(r"\s*(mN|cN|kN|N|(?i:millinewtons?|centinewtons?|kilonewtons?|newtons?))\b(?!\s*[/·^*])")
CLAUSE = re.compile(r"[,;:]|\.(?=\s|$)|\b(?:and|then|before|after|but|whereas|while)\b", re.I)
REFERENCE_WIDTH = 48 * 4 + 4
PAIR_WIDTH = 48 * 4 + 8


@dataclass(frozen=True)
class ForceSlot:
    index: int
    start: int
    number_end: int
    end: int
    raw: str
    unit: str
    newtons: str | None


@dataclass(frozen=True)
class ReferenceMention:
    name: str
    start: int
    end: int


def quantities(sentence: str) -> list[ForceSlot]:
    """Preserve every numeral and its exact raw character span, including distractors."""
    result = []
    for m in NUMBER.finditer(sentence):
        unit_match = UNIT.match(sentence, m.end())
        unit = unit_match[1] if unit_match else ""
        end = unit_match.end() if unit_match else m.end()
        normalized = None
        if unit:
            prefix = unit.lower()
            power = {"m": -3, "c": -2, "k": 3}.get(prefix[0], 0)
            try:
                numerical = Decimal(m[0].replace(",", "").replace("−", "-"))
                sign, digits, exponent = numerical.as_tuple()
                value = Decimal((sign, digits, exponent + power))
                if (
                    value.is_finite()
                    and value >= 0
                    and np.isfinite(float(value))
                    and (value == 0 or float(value) > 0)
                ):
                    normalized = format(value, "f")
                    if "." in normalized:
                        normalized = normalized.rstrip("0").rstrip(".")
            except (DecimalException, OverflowError, ValueError):
                normalized = None
        result.append(
            ForceSlot(len(result), m.start(), m.end(), end, sentence[m.start() : end], unit, normalized)
        )
    return result


def masked_sentence(sentence: str, slots: list[ForceSlot]) -> str:
    text, start = [], 0
    for s in slots:
        text.extend([sentence[start : s.start], "0"])
        start = s.number_end
    return "".join([*text, sentence[start:]]).rstrip("\n") + "\n"


def masked_offset(offset: int, slots: list[ForceSlot]) -> int:
    return offset - sum(s.number_end - s.start - 1 for s in slots if s.number_end <= offset)


def mentions(sentence: str, vocabulary: dict[str, list[str]]) -> list[ReferenceMention]:
    by_alias = {}
    for name, aliases in vocabulary.items():
        for alias in {name, *aliases}:
            lower = alias.casefold()
            if lower in by_alias and by_alias[lower] != name:
                raise ValueError(f"Ambiguous scene vocabulary alias {alias!r}")
            by_alias[lower] = name
    if not by_alias:
        return []
    pattern = (
        r"(?<!\w)(?:" + "|".join(re.escape(a) for a in sorted(by_alias, key=len, reverse=True)) + r")(?!\w)"
    )
    return [
        ReferenceMention(by_alias[m[0].casefold()], m.start(), m.end())
        for m in re.finditer(pattern, sentence, re.I)
    ]


def _token_range(offsets, start, end):
    keep = [i for i, (a, b) in enumerate(offsets) if b > a and a < end and b > start]
    if not keep:
        raise ValueError("A complete source span must be present in the encoded instruction")
    return keep


def reference_features(sentence, vocabulary, name, phase, encoded, offsets):
    """Construct pairs for one queried object across all numeric slots; no owners are inputs."""
    if phase not in ("grasp", "hold"):
        raise ValueError("The current task phase must be grasp or hold")
    slots = quantities(sentence)
    masked = masked_sentence(sentence, slots)
    spans = [m for m in mentions(sentence, vocabulary) if m.name == name]
    states = encoded.float()
    mean, maximum = states.mean(0), states.amax(0)
    width = max(len(masked), 1)
    encoded_mentions = []
    for m in spans:
        ix = _token_range(offsets, masked_offset(m.start, slots), masked_offset(m.end, slots))
        encoded_mentions.append(states[ix].mean(0))
    local = torch.stack(encoded_mentions).mean(0) if spans else torch.zeros_like(mean)
    extra = [
        float(bool(spans)),
        masked_offset(spans[0].start, slots) / width if spans else -1,
        masked_offset(spans[-1].end, slots) / width if spans else -1,
        float(phase == "hold"),
    ]
    reference = torch.cat([local, mean, maximum, local * mean, states.new_tensor(extra)])
    pairs = []
    for slot in slots:
        point = masked_offset(slot.start, slots)
        numeric = states[_token_range(offsets, point, point + 1)].mean(0)
        if spans:
            j = min(
                range(len(spans)),
                key=lambda k: abs(
                    (masked_offset(spans[k].start, slots) + masked_offset(spans[k].end, slots)) / 2 - point
                ),
            )
            mention = spans[j]
            start, end = masked_offset(mention.start, slots), masked_offset(mention.end, slots)
            delta = (point - (start + end) / 2) / 32
            between = masked[min(end, masked_offset(slot.end, slots)) : max(start, point)]
            geometry = [
                np.clip(delta, -3, 3),
                min(abs(delta), 3),
                min(len(CLAUSE.findall(between)), 4) / 4,
                float(bool(re.search(r"[.;]", between))),
            ]
            nearby = encoded_mentions[j]
        else:
            geometry, nearby = [0, 3, 1, 1], torch.zeros_like(mean)
        geometry += [
            float(phase == "hold"),
            float(slot.newtons is not None),
            point / width,
            float(bool(spans)),
        ]
        pairs.append(torch.cat([numeric, nearby, numeric * nearby, mean, states.new_tensor(geometry)]))
    return reference, torch.stack(pairs) if pairs else states.new_empty((0, PAIR_WIDTH))


class VariableSlotHead(nn.Module):
    """One shared scorer per reference / subtask / source span. Index zero is abstention."""

    def __init__(self):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(PAIR_WIDTH, 48), nn.SiLU(), nn.Linear(48, 1))
        self.reference = nn.Sequential(nn.Linear(REFERENCE_WIDTH, 48), nn.SiLU())
        self.empty = nn.Linear(48, 1)
        self.role = nn.Linear(48, len(ROLES))
        self.first = nn.Linear(48, 1)

    def forward(self, reference: Tensor, pairs: Tensor, mask: Tensor):
        hidden = self.reference(reference)
        scores = self.pair(pairs).squeeze(-1).masked_fill(~mask, -torch.inf)
        return torch.cat([self.empty(hidden), scores], -1), self.role(hidden), self.first(hidden).squeeze(-1)


@dataclass(frozen=True)
class BindingDecision:
    producer: str
    object_ref: str | None
    subtask: str
    intent: str
    slot_index: int | None
    selected_span: dict | None
    bound_force_N: float | None  # noqa: N815
    active_force_N: float | None  # noqa: N815
    first_ref: str | None
    grasp_probability: float
    release_probability: float
    refusal: str | None

    def to_portable(self, stamp, *, mode=None, support=None, opening=None):
        """Export C1 and independent proposals; external support/opening stay separately sourced."""
        from lerobot.force_student.portable_feedback import FORCE_DEFINITION, PortableCondition, PortableTask

        span = (
            None
            if self.selected_span is None
            else (self.selected_span["start"], self.selected_span["number_end"])
        )
        condition = (
            None
            if self.active_force_N is None
            else PortableCondition(
                "C1", self.producer, self.active_force_N, FORCE_DEFINITION, source_span=span
            )
        )
        subtask = None if self.object_ref is None else f"{self.object_ref}/{self.subtask}"
        return PortableTask(
            stamp,
            subtask,
            self.intent,
            mode,
            self.grasp_probability,
            self.release_probability,
            condition,
            support=support,
            opening=opening,
        )


def make_decision(
    producer,
    name,
    phase,
    role,
    slot,
    first,
    ready,
    supported,
    *,
    role_confidence=1.0,
    force_value=None,
    refusal=None,
    completed=(),
):
    value = float(slot.newtons) if slot is not None and slot.newtons is not None else force_value
    if value is None and refusal is None:
        refusal = "no_unambiguous_force_slot"
    selected_task = (
        name is not None and name not in completed and (first is None or first == name or first in completed)
    )
    active = selected_task and role in ("transfer", "hold") and value is not None
    allowed = active and role == "transfer"
    return BindingDecision(
        producer,
        name,
        phase,
        role,
        slot.index if slot else None,
        asdict(slot) if slot else None,
        value,
        value if active else None,
        first,
        float(ready * role_confidence) if allowed else 0.0,
        float(supported * role_confidence) if allowed else 0.0,
        refusal,
    )


class SpanBindingPolicy(nn.Module):
    """PI0-specific encoder and a shared pointer; consumes the observer's current object reference."""

    def __init__(self):
        super().__init__()
        legacy = LocalLanguageTaskHead()
        self.project, self.local = legacy.project, legacy.local
        self.pointer = VariableSlotHead()

    @torch.inference_mode()
    def encode_instruction(self, pi0, tokenizer, sentence):
        text = masked_sentence(sentence, quantities(sentence))
        size = len(tokenizer(text, truncation=False).input_ids)
        if size > 128:
            raise ValueError("Instruction exceeds this frozen encoder's 128-token pilot budget")
        encoded = tokenizer(
            [text],
            padding="max_length",
            max_length=max(48, size),
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        device = next(pi0.parameters()).device
        mask = encoded.attention_mask.to(device).bool()
        tokens = text_token_features(pi0, encoded.input_ids.to(device), mask)
        device = next(self.parameters()).device
        hidden = self.project(tokens.to(device)) * mask.to(device)[..., None]
        context = hidden + self.local(hidden.transpose(1, 2)).transpose(1, 2)
        return context[0, :size].half().float(), encoded.offset_mapping[0, :size].tolist()

    @torch.inference_mode()
    def program(self, sentence, vocabulary, phase, encoded, offsets):
        refs = list(dict.fromkeys(m.name for m in mentions(sentence, vocabulary)))
        numbers = quantities(sentence)
        program = {}
        if not refs:
            return program
        features = [reference_features(sentence, vocabulary, name, phase, encoded, offsets) for name in refs]
        ref = torch.stack([v[0] for v in features])
        pairs = torch.stack([v[1] for v in features])
        device = next(self.pointer.parameters()).device
        eligible = torch.tensor(
            [q.newtons is not None for q in numbers], device=device, dtype=torch.bool
        ).expand(len(refs), -1)
        scores, roles, first = self.pointer(ref.to(device), pairs.to(device), eligible)
        probabilities = scores.softmax(-1).cpu()
        role_probs = roles.softmax(-1).cpu()
        for i, name in enumerate(refs):
            values, indices = probabilities[i].sort(descending=True)
            best = int(indices[0])
            margin = float(values[0] - values[1]) if len(values) > 1 else 1.0
            chosen = best - 1 if best and values[0] >= 0.5 and margin >= 0.1 else None
            role_id = int(role_probs[i].argmax())
            program[name] = {
                "slot": chosen,
                "role": ROLES[role_id],
                "role_confidence": float(role_probs[i, role_id]),
                "first_probability": float(first[i].sigmoid()),
                "role_probabilities": role_probs[i].tolist(),
                "span_probabilities": [float(p) for p in probabilities[i]],
                "refusal": None
                if chosen is not None
                else ("no_force_unit" if not eligible[i].any() else "null_or_uncertain_pointer"),
            }
        return program


def decide(program, sentence, name, phase, ready, supported, *, producer, completed=()):
    if not (0 <= ready <= 1 and 0 <= supported <= 1):
        raise ValueError("Readiness and support must be finite source-time probabilities")
    eligible = {
        k: v
        for k, v in program.items()
        if k not in completed and v["role"] == "transfer" and v["first_probability"] >= 0.5
    }
    first = max(eligible, key=lambda k: eligible[k]["first_probability"]) if eligible else None
    if name not in program:
        return make_decision(
            producer,
            name,
            phase,
            "absent",
            None,
            first,
            ready,
            supported,
            refusal="reference_absent",
            completed=completed,
        )
    output = program[name]
    slot = quantities(sentence)[output["slot"]] if output["slot"] is not None else None
    return make_decision(
        producer,
        name,
        phase,
        output["role"],
        slot,
        first,
        ready,
        supported,
        role_confidence=output["role_confidence"],
        refusal=output["refusal"],
        completed=completed,
    )


def rule_program(sentence, vocabulary, phase):
    """Same candidate inventory and observations as the learned pointer, explicit syntax rules."""
    entities = mentions(sentence, vocabulary)
    refs = list(dict.fromkeys(m.name for m in entities))
    amounts = quantities(sentence)
    separators = [m.span() for m in CLAUSE.finditer(sentence)]

    def clause(pos):
        lo = max((end for _, end in separators if end <= pos), default=0)
        hi = min((start for start, _ in separators if start >= pos), default=len(sentence))
        return lo, hi

    assigned = {r: [] for r in refs}
    for q in amounts:
        if q.newtons is None:
            continue
        lo, hi = clause(q.start)
        local = [e for e in entities if lo <= e.start < hi]
        if len({e.name for e in local}) == 1:
            owner = local[0].name
        elif len(refs) == 1:
            owner = refs[0]
        else:
            continue
        words = sentence[lo:hi].lower()
        when = (
            "hold"
            if re.search(r"\b(hold|holding|carry|carrying|maintain)\b", words)
            else "grasp"
            if re.search(r"\b(grasp|take|pickup|pick|grip)\b", words)
            else None
        )
        assigned[owner].append((q.index, when))
    lowered = sentence.lower()
    first = None
    selected = None
    for expr in (r"\b(?:start|begin)\s+(?:by|with)\b", r"\bfirst\s+(?:take|move|carry|grasp)\b"):
        match = re.search(expr, lowered)
        if match:
            first = next((m.name for m in entities if m.start >= match.end()), None)
            if first:
                break
    if first is None:
        match = re.search(r"\b(first|before|ahead of)\b", lowered)
        if match:
            first = next((m.name for m in reversed(entities) if m.end <= match.start()), None)
    only = re.search(r"\b(only|just)\b", lowered)
    if only:
        selected = next((m.name for m in entities if m.start >= only.end()), None)
    elif "alone" in lowered:
        end = lowered.rfind("alone")
        selected = next((m.name for m in reversed(entities) if m.end <= end), None)
    if selected:
        first = selected
    result = {}
    for ref in refs:
        fragments = [sentence[slice(*clause(m.start))].lower() for m in entities if m.name == ref]
        evidence = lowered if len(refs) == 1 else " ".join(fragments)
        if re.search(
            r"\b(cancel|revoke|abort|never|forbid|prohibit|call off|off limits|must not|do not (?:grasp|pick|seize|move|take)|leave .* alone)\b",
            evidence,
        ):
            role = "cancel"
        elif re.search(
            r"\b(continue holding|keep (?:holding|gripping)|do not (?:let go|release)|maintain the .*grip|until further notice)\b",
            evidence,
        ):
            role = "hold"
        else:
            role = "deferred" if selected and selected != ref else "transfer"
        matches = assigned[ref]
        if len(matches) > 1:
            matches = [m for m in matches if m[1] == phase]
        slot = matches[0][0] if len(matches) == 1 else None
        result[ref] = {
            "slot": slot,
            "role": role,
            "role_confidence": 1.0,
            "first_probability": float(first == ref),
            "refusal": None if slot is not None else "ambiguous_or_missing_rule_assignment",
        }
    return result
