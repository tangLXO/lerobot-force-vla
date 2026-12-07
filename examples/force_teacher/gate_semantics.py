"""Read one source-time semantic request. No actuator, Owner state or score key is an input."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from first_round_semantics import OUT, ROOT, Comparators, choose_track, ensure_features
from safetensors.torch import load_file
from stage8_binding_cases import VOCAB
from torch import nn

from lerobot.policies.pi0.stage8_binding import (
    PAIR_WIDTH,
    REFERENCE_WIDTH,
    masked_sentence,
    quantities,
    reference_features,
)

FOLDER = ROOT / "outputs/b601_gate_20261204/window2"
INTENTS = ("POSITION", "GRIP", "RELEASE")
METHODS = ("B1_rule", "B3_before", "B3_after")


def features(bank, text, obj, phase, support):
    slots = quantities(text)
    states, offsets = bank[masked_sentence(text, slots)]
    ref, pairs = reference_features(text, VOCAB, obj, phase, states, offsets)
    # The last contextual tokens include follow-up clauses. Preserve missing support separately.
    suffix = states[-5:].float().mean(0)
    observation = ref.new_tensor([float(support or 0), float(support is not None)])
    return (
        torch.cat([ref, suffix, observation]),
        pairs,
        torch.tensor([s.newtons is not None for s in slots], dtype=torch.bool),
    )


class GateHeads(nn.Module):
    def __init__(self):
        super().__init__()
        width = REFERENCE_WIDTH + 48 + 2
        self.intent = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 3))
        self.null_slot = nn.Linear(width, 1)
        self.slot = nn.Sequential(nn.Linear(PAIR_WIDTH, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, ref, pairs, eligible):
        # Phase in the actual reference selects a distinct candidate score (grasp / hold).
        phase = ref[:, REFERENCE_WIDTH - 1].long()
        logits = self.slot(pairs).gather(-1, phase[:, None, None].expand(-1, pairs.size(1), 1))
        scores = logits.squeeze(-1).masked_fill(~eligible, -torch.inf)
        return self.intent(ref), torch.cat([self.null_slot(ref), scores], dim=1)


class SemanticReader:
    def __init__(self, folder=FOLDER, *, load_head=True):
        self.engine = Comparators(OUT)
        self.engine.l2.requires_grad_(False)
        self.engine.l1.requires_grad_(False)
        cache = folder / "frozen_features.pt"
        if cache.exists():
            self.engine.features["masked_bank"].update(
                torch.load(cache, weights_only=True, map_location="cpu")
            )
        self.head = None
        if load_head:
            self.head = GateHeads().eval().requires_grad_(False)
            self.head.load_state_dict(load_file(folder / "semantic_head.safetensors"))

    @torch.inference_mode()
    def predict(self, method, text, obs):
        """All tracks must be available at decision time. None denotes a missing observer reading."""
        result = self._read(method, text, obs)
        slots = [q for q in quantities(text) if q.newtons is not None]
        chosen = result["selected_span"]
        selected_zero = chosen is not None and float(chosen["newtons"]) == 0.0
        only_zero = len(slots) == 1 and float(slots[0].newtons) == 0.0
        if result["intent"] != "cancel" and (selected_zero or only_zero):
            # 0 N unloading is unsupported. Keep the lexical evidence and the head's actual logits.
            intent = "POSITION" if result["gripper_intent"] == "RELEASE" else result["gripper_intent"]
            return {
                **result,
                "gripper_intent": intent,
                "intent": None,
                "target_force_N": None,
                "target_valid": False,
                "grasp_probability": 0.0,
                "release_probability": 0.0,
                "refusal": "unsupported_zero_force",
            }
        return result

    def _read(self, method, text, obs):
        if method not in METHODS or not text.strip() or obs["source_ns"] > obs["decision_ns"]:
            raise ValueError("Unknown method, empty instruction or future observation")
        for name in ("p_feedback", "p_ready", "p_support"):
            v = obs[name]
            if v is not None and (not math.isfinite(v) or not 0 <= v <= 1):
                raise ValueError(f"Invalid {name}")
        phase = None if obs["p_feedback"] is None else ("hold" if obs["p_feedback"] >= 0.5 else "grasp")
        result = {
            "producer": method,
            "phase": phase,
            "object_ref": None,
            "track_id": None,
            "subtask_ref": None,
            "gripper_intent": "POSITION",
            "intent": None,
            "target_force_N": None,
            "target_valid": False,
            "selected_span": None,
            "grasp_probability": 0.0,
            "release_probability": 0.0,
            "raw": None,
        }
        if phase is None:
            return {**result, "refusal": "missing_phase_observation"}
        if method != "B1_rule":
            ensure_features(self.engine, [text], "cpu")
        # Select among identical candidate tracks as in the original comparator. Missing readiness
        # cannot grant permission. The new request head sees support's value and validity separately.
        safe_obs = {**obs, "p_ready": obs["p_ready"] or 0.0, "p_support": obs["p_support"] or 0.0}
        (track, old), _ = choose_track(
            self.engine, "L0" if method == "B1_rule" else "L2", text, phase, obs["tracks"], safe_obs
        )
        if track is None:
            return {**result, "refusal": "no_unique_reference"}
        obj = track["class"]
        result.update(object_ref=obj, track_id=track["id"], subtask_ref=f"{obj}/{phase}")
        if method != "B3_after":
            if old.intent in {"absent", "deferred", "cancel"}:
                return {
                    **result,
                    "intent": "cancel" if old.intent == "cancel" else None,
                    "raw": asdict(old),
                    "refusal": "inactive_task_role",
                }
            # There is no legacy three-class head. Keep its raw values and its named held adapter.
            from examples.force_teacher.semantic_release import held_packet
            from lerobot.force_control.async_plan import Attempt
            from lerobot.force_student.portable_feedback import SourceStamp
            from lerobot.policies.pi0.stage8_binding import mentions

            src = obs["source_ns"]
            stamp = SourceStamp(Attempt("semantic_read", 0, "query", 0, track["id"]), 0, src, src, method)
            packet = old.to_portable(stamp, mode="position_follow")
            adapter = None
            if phase == "hold":
                packet, adapter = held_packet(old, stamp, text, [m.name for m in mentions(text, VOCAB)])
            intent = (
                "RELEASE"
                if packet.intent == "release"
                else ("GRIP" if old.intent in ("transfer", "hold") else "POSITION")
            )
            target = old.active_force_N if intent == "GRIP" else None
            if target == 0:
                target = None
            return {
                **result,
                "raw": asdict(old),
                "legacy_adapter": adapter,
                "gripper_intent": intent,
                "intent": packet.intent,
                "selected_span": old.selected_span,
                "target_force_N": target,
                "target_valid": target is not None,
                "grasp_probability": packet.grasp_probability if target is not None else 0.0,
                "release_probability": packet.release_probability,
                "refusal": old.refusal,
            }
        if self.head is None:
            raise ValueError("Load the trained semantic head for B3_after")
        x = features(self.engine.features["masked_bank"], text, obj, phase, obs["p_support"])
        intents, scores = self.head(*(t.unsqueeze(0) for t in x))
        probs = intents[0].softmax(0).tolist()
        pointer = scores[0].softmax(0).tolist()
        selected = int(scores.argmax()) - 1
        slot = quantities(text)[selected] if selected >= 0 else None
        intent = INTENTS[int(intents.argmax())]
        target = float(slot.newtons) if slot is not None and intent == "GRIP" else None
        raw = {
            "intent": intent,
            "intent_probabilities": dict(zip(INTENTS, probs, strict=True)),
            "slot_probabilities_null_first": pointer,
            "slot_index": selected if slot else None,
            "selected_span": asdict(slot) if slot else None,
            "frozen_task_role": old.intent,
        }
        wrong_order = old.first_ref not in (None, obj) and old.first_ref not in obs["completed_classes"]
        if obj in obs["completed_classes"] or wrong_order or old.intent in {"absent", "cancel", "deferred"}:
            return {
                **result,
                "intent": "cancel" if old.intent == "cancel" else None,
                "raw": raw,
                "refusal": "inactive_object_or_task",
            }
        if target == 0:
            target = None  # The public force channel accepts only a positive explicit condition.
        return {
            **result,
            "raw": raw,
            "gripper_intent": intent,
            "selected_span": asdict(slot) if slot else None,
            "target_force_N": target,
            "target_valid": target is not None,
            "grasp_probability": probs[1] * safe_obs["p_ready"]
            if phase == "grasp" and intent == "GRIP" and target is not None
            else 0.0,
            "release_probability": probs[2] if intent == "RELEASE" else 0.0,
            "refusal": "no_selected_target" if intent == "GRIP" and slot is None else None,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSON with instruction and observation")
    parser.add_argument("--method", choices=METHODS, default="B3_after")
    args = parser.parse_args()
    torch.set_num_threads(4)
    query = json.loads(args.input.read_text(encoding="utf-8-sig"))
    reader = SemanticReader(load_head=args.method == "B3_after")
    print(json.dumps(reader.predict(args.method, query["instruction"], query["observation"]), indent=2))
