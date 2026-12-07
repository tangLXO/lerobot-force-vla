"""Development candidate for binding sentence numerals to the visually engaged B601 object."""

import math
import re
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional

from .task_permissions import ObservedForceHistory, text_token_features

OBJECTS = ("bottle", "plush")
PHASES = ("approaching", "grasped_at_source", "in_transit", "supported", "completed")
ROLES = ("absent", "transfer", "deferred", "hold", "cancel")
ORDERS = ("unspecified", "bottle_first", "plush_first")
GRID = (12, 16)
# Candidate generation only. The trained language head assigns every numeral to
# an object or to the unused class; signed/decimal spellings are retained.
NUMBER = re.compile(r"(?<![\w.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?![\d.])")


def number_candidates(sentence):
    parts, numbers, positions = [], [], []
    start = 0
    for match in NUMBER.finditer(sentence):
        parts.append(sentence[start : match.start()])
        positions.append(sum(map(len, parts)))
        parts.append("0")
        value = float(match.group())
        if not math.isfinite(value):
            raise ValueError("Numerical force candidates must be finite")
        numbers.append(value)
        start = match.end()
    parts.append(sentence[start:])
    return "".join(parts).rstrip("\n") + "\n", numbers, positions


def image_grid(image):
    """Channel-first float or uint8 RGB, or native channel-last uint8 RGB."""
    x = torch.as_tensor(image)
    if x.ndim == 4:
        if len(x) != 1:
            raise ValueError("Expected one B601 source frame")
        x = x[0]
    if x.ndim != 3:
        raise ValueError("Expected an RGB image")
    if x.shape[0] != 3:
        x = x.permute(2, 0, 1)
    if x.shape[0] != 3:
        raise ValueError("Expected three RGB channels")
    x = x.float().div(255) if x.dtype == torch.uint8 else x.float()
    return functional.adaptive_avg_pool2d(x, GRID).flatten()


class ObservedTaskHead(nn.Module):
    def __init__(self, image_dim=2 * 3 * GRID[0] * GRID[1], physical_dim=27):
        super().__init__()
        self.register_buffer("image_mean", torch.zeros(image_dim))
        self.register_buffer("image_std", torch.ones(image_dim))
        self.register_buffer("physical_mean", torch.zeros(physical_dim))
        self.register_buffer("physical_std", torch.ones(physical_dim))
        self.image = nn.Sequential(nn.Linear(image_dim, 48), nn.SiLU())
        self.object_head = nn.Linear(48, len(OBJECTS))
        self.phase_head = nn.Sequential(
            nn.Linear(48 + physical_dim, 48), nn.SiLU(), nn.Linear(48, len(PHASES))
        )

    def forward(self, images, physical):
        vision = self.image((images - self.image_mean) / self.image_std)
        local = (physical - self.physical_mean) / self.physical_std
        return self.object_head(vision), self.phase_head(torch.cat([vision, local], 1))


class LanguageTaskHead(nn.Module):
    def __init__(self, width=4096):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(width, 48), nn.SiLU())
        self.keys = nn.Linear(48, 3)
        self.roles = nn.Linear(48 * 2, len(OBJECTS) * len(ROLES))
        self.order = nn.Linear(48 * 2, len(ORDERS))

    def forward(self, tokens, mask):
        features = self.project(tokens)
        mean = (features * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        maximum = features.masked_fill(~mask[..., None], float("-inf")).amax(1)
        pooled = torch.cat([mean, maximum], -1)
        return (
            self.keys(features),
            self.roles(pooled).reshape(-1, len(OBJECTS), len(ROLES)),
            self.order(pooled),
        )


class LocalLanguageTaskHead(LanguageTaskHead):
    """Learn order-sensitive context near a numeral and around clause/role markers."""

    def __init__(self, width=4096):
        super().__init__(width)
        self.local = nn.Sequential(nn.Conv1d(48, 48, kernel_size=15, padding=7), nn.SiLU())

    def forward(self, tokens, mask):
        projected = self.project(tokens) * mask[..., None]
        features = projected + self.local(projected.transpose(1, 2)).transpose(1, 2)
        mean = (features * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        maximum = features.masked_fill(~mask[..., None], float("-inf")).amax(1)
        pooled = torch.cat([mean, maximum], -1)
        return (
            self.keys(features),
            self.roles(pooled).reshape(-1, len(OBJECTS), len(ROLES)),
            self.order(pooled),
        )


@torch.inference_mode()
def encode_sentences(policy, tokenizer, sentences):
    prepared = [number_candidates(s) for s in sentences]
    tokenized = tokenizer(
        [v[0] for v in prepared],
        max_length=48,
        truncation=True,
        padding="max_length",
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    positions = []
    for i, (_, _, starts) in enumerate(prepared):
        offsets = tokenized["offset_mapping"][i].tolist()
        row = []
        for start in starts:
            matches = [j for j, (lo, hi) in enumerate(offsets) if lo <= start < hi]
            if len(matches) != 1:
                raise ValueError("A numerical candidate did not survive the task tokenizer's context limit")
            row.append(matches[0])
        positions.append(row)
    device = next(policy.parameters()).device
    ids = tokenized["input_ids"].to(device)
    mask = tokenized["attention_mask"].to(device).bool()
    return text_token_features(policy, ids, mask), mask, positions, [v[1] for v in prepared]


class B601GroundedSemantics:
    def __init__(self, observed_head, language_head, policy, tokenizer):
        self.observed = observed_head.eval()
        self.language = language_head.eval()
        self.policy = policy
        self.tokenizer = tokenizer

    @classmethod
    def load(cls, folder: Path, policy, tokenizer, *, language_variant="initial"):
        device = next(policy.parameters()).device
        obs = ObservedTaskHead().to(device)
        architectures = {
            "initial": LanguageTaskHead,
            "expanded": LanguageTaskHead,
            "local_context": LocalLanguageTaskHead,
        }
        text = architectures[language_variant]().to(device)
        obs.load_state_dict(load_file(folder / "observed.safetensors"))
        language_dir = folder if language_variant == "initial" else folder / language_variant
        text.load_state_dict(load_file(language_dir / "language.safetensors"))
        return cls(obs, text, policy, tokenizer)

    @staticmethod
    def interpret(object_logits, phase_logits, binding, roles, order, positions, values):
        op = object_logits.softmax(-1)
        pp = phase_logits.softmax(-1)
        rp = roles.softmax(-1)
        chosen = int(op.argmax())
        phase = int(pp.argmax())
        role = int(rp[chosen].argmax())
        per_num = binding[positions].softmax(-1)
        # A sentence can contain unrelated numbers. Only a candidate assigned to
        # the observed object by the learned token classifier may be copied.
        possible = [i for i, p in enumerate(per_num) if int(p.argmax()) == chosen]
        selected = max(possible, key=lambda i: float(per_num[i, chosen])) if possible else None
        is_active = phase != PHASES.index("completed") and ROLES[role] in {"transfer", "hold"}
        gated = float(rp[chosen, ROLES.index("transfer")])
        return {
            "observed_object": OBJECTS[chosen],
            "active_object": OBJECTS[chosen] if is_active else None,
            "object_probabilities": op.tolist(),
            "physical_phase": PHASES[phase],
            "task_stage": PHASES[phase] if ROLES[role] == "transfer" else ROLES[role],
            "phase_probabilities": pp.tolist(),
            "language_role": ROLES[role],
            "roles_by_object": [ROLES[i] for i in rp.argmax(-1).tolist()],
            "language_order": ORDERS[int(order.argmax())],
            "candidate_values_N": list(values),
            "candidate_object_predictions": [(*OBJECTS, "unused")[int(p.argmax())] for p in per_num],
            "selected_candidate_index": selected,
            "bound_force_N": values[selected] if selected is not None else None,
            "active_force_N": values[selected] if selected is not None and is_active else None,
            "grasp_authorization_probability": float(pp[PHASES.index("approaching")]) * gated,
            "release_permission_probability": float(pp[PHASES.index("supported")]) * gated,
        }

    @torch.inference_mode()
    def predict(
        self, instruction, front, wrist, state_deg, tactile_n, history: ObservedForceHistory, source_ns
    ):
        if history is None or history.source_observation_ns != int(source_ns) or history.valid_samples <= 0:
            raise ValueError("Grounded semantics requires the source observation's measured tactile history")
        z = history.encoded
        if z is None:
            if history.valid_samples >= 17 or not 0 <= source_ns - history.episode_start_ns < 1_500_000_000:
                raise ValueError("Missing history outside the observed startup window")
            z = torch.zeros(1, 18)
        device = next(self.observed.parameters()).device
        visual = torch.cat([image_grid(front), image_grid(wrist)]).to(device)[None]
        physical = torch.cat(
            [torch.as_tensor(v).to(device).flatten() for v in (state_deg, tactile_n, z)]
        ).float()[None]
        obj, phase = self.observed(visual, physical)
        tokens, mask, positions, numbers = encode_sentences(self.policy, self.tokenizer, [instruction])
        binding, roles, order = self.language(tokens, mask)
        result = self.interpret(obj[0], phase[0], binding[0], roles[0], order[0], positions[0], numbers[0])
        return {
            **result,
            "source_observation_ns": int(source_ns),
            "valid_history_samples": history.valid_samples,
            "history_available": history.available,
        }
