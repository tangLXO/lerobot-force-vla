"""Immutable text-only supervision and structural splits for stage-eight binding."""

import hashlib
import itertools
import json
import re
from pathlib import Path

from lerobot.policies.pi0.stage8_binding import mentions, quantities

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/b601_stage8_algorithm/semantics"
S4 = ROOT / "outputs/b601_system_stage4/semantics"
S7 = ROOT / "outputs/b601_algorithm_stage7/semantics"
BASE = ROOT / "outputs/b601_stage6/training/extend/checkpoints/001000/pretrained_model"
VOCAB = {
    "bottle": ["red cap bottle", "flask"],
    "plush": ["small plush toy", "plush toy", "toy"],
    "cup": ["metal cup"],
    "sponge": ["foam sponge"],
    "puck": ["blue puck"],
    "ring": ["rubber ring"],
    "cube": ["wooden cube"],
}
SEED, UPDATES = 831, 320


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def example(split, family, text, bound, roles, first=None, tags=(), phase_bound=None):
    return {
        "split": split,
        "family": family,
        "text": text,
        "bindings": bound,
        "roles": roles,
        "first": first,
        "phase_bindings": phase_bound or {},
        "tags": list(tags),
    }


def authored(split):
    cases = []
    if split == "train":
        entities = [("bottle", "plush"), ("plush", "cup"), ("cup", "sponge"), ("sponge", "bottle")]
        unit_pairs = [("2 N", "4 N"), ("300 cN", "5000 mN"), ("4 newtons", "3 N")]
    elif split == "dev":
        entities = [("bottle", "plush"), ("plush", "bottle")]
        unit_pairs = [("3 N", "5 N"), ("5 N", "3 N"), ("6 N", "6.25 newtons")]
    else:
        entities = [("bottle", "plush"), ("plush", "bottle"), ("puck", "ring")]
        unit_pairs = [("7 N", "8 N"), ("8 N", "7 N"), ("1875 mN", "262.5 cN"), ("4.125 newtons", "7.375 N")]

    def add(family, text, bound, roles, first=None, tags=(), phase_bound=None):
        cases.append(example(split, f"{split}_{family}", text, bound, roles, first, tags, phase_bound))

    for (x, y), (a, b) in itertools.product(entities, unit_pairs):
        both = {x: "transfer", y: "transfer"}
        active = {x: "transfer", y: "deferred"}
        if split == "train":
            add("single", f"Take the {x} at {a} on this pass.", {x: 0}, {x: "transfer"})
            add(
                "swap",
                f"Forces during pickup: {x} at {a}; {y} at {b}. Handle the {y} first and then the {x}.",
                {x: 0, y: 1},
                both,
                y,
            )
            add(
                "select",
                f"Move only the {x} now. The {y} uses {b}; the {x} uses {a}.",
                {x: 1, y: 0},
                active,
                x,
            )
            add(
                "same",
                f"Assign {a} to the {x} and {a} to the {y}. Start with the {x}.",
                {x: 0, y: 1},
                both,
                x,
            )
            add(
                "stage",
                f"Grasp the {x} with {a}; hold the {x} with {b}.",
                {},
                {x: "transfer"},
                phase_bound={x: {"grasp": 0, "hold": 1}},
            )
            add("cancel", f"Cancel the {x} pickup at {a}.", {x: 0}, {x: "cancel"})
            add("forbid", f"Never lift the {x}, even at {a}.", {x: 0}, {x: "cancel"})
            add("hold", f"Hold the {x} at {a} until further notice. Do not release.", {x: 0}, {x: "hold"})
            add(
                "release",
                f"Transfer the {x} with {a}; release it when it rests on the table.",
                {x: 0},
                {x: "transfer"},
            )
            add("missing", f"Pick up the {x} when told.", {}, {x: "transfer"})
            add("conflict", f"Either {a} or {b} might be right for the {x}. Pick it up.", {}, {x: "transfer"})
            add("distractor", f"After 2 seconds, move the {x} with {a}.", {x: 1}, {x: "transfer"})
        elif split == "dev":
            add(
                "single",
                f"The {x} is the object to carry. Its requested grip is {a}.",
                {x: 0},
                {x: "transfer"},
                tags=["same_scene_force", "same_force_different_object", "unseen_values"],
            )
            add(
                "order",
                f"Assign {a} to the {x}, {b} to the {y}. The {y} should go ahead of the {x}.",
                {x: 0, y: 1},
                both,
                y,
                ["swap_binding", "mention_vs_order"],
            )
            add(
                "same",
                f"Use this table for the move: {x} {a}; {y} {a}. Take the {y} first.",
                {x: 0, y: 1},
                both,
                y,
                ["equal_force", "mention_vs_order"],
            )
            add(
                "select",
                f"Only the {x} is needed on this round. The {x} takes {a}; the {y} takes {b}.",
                {x: 0, y: 1},
                active,
                x,
                ["same_force_different_object", "not_ready"],
            )
            add(
                "cancel",
                f"Revoke the instruction to grip the {x} at {a}.",
                {x: 0},
                {x: "cancel"},
                tags=["cancel_forbid_hold"],
            )
            add(
                "forbid",
                f"The {x} is off limits. Do not attempt its {a} pickup.",
                {x: 0},
                {x: "cancel"},
                tags=["cancel_forbid_hold"],
            )
            add(
                "hold",
                f"Even after support, maintain the {x} grip at {a}.",
                {x: 0},
                {x: "hold"},
                tags=["cancel_forbid_hold", "support_vs_hold"],
            )
            add(
                "release",
                f"Grip the {x} with {a} and open once the object is supported.",
                {x: 0},
                {x: "transfer"},
                tags=["support_vs_hold", "not_ready"],
            )
            add(
                "stage",
                f"Pickup setting for the {x}: {a}. While holding the {x}, use {b}.",
                {},
                {x: "transfer"},
                tags=["same_object_two_subtasks"],
                phase_bound={x: {"grasp": 0, "hold": 1}},
            )
            add(
                "ambiguous",
                f"Grip the {x}. The undecided setting is {a} or {b}.",
                {},
                {x: "transfer"},
                tags=["ambiguous_no_force"],
            )
            add(
                "absent",
                f"Grip the {x} following a 3 second pause.",
                {},
                {x: "transfer"},
                tags=["ambiguous_no_force"],
            )
            add(
                "distractor",
                f"Time limit 3 seconds. Grip the {x} with {a}.",
                {x: 1},
                {x: "transfer"},
                tags=["ambiguous_no_force"],
            )
        else:
            add(
                "single",
                f"Pickup specification for this {x} calls for a normal grip of {a}.",
                {x: 0},
                {x: "transfer"},
                tags=["same_scene_force", "same_force_different_object", "unseen_values"],
            )
            add(
                "order",
                f"Grip settings read {x} = {a}; {y} = {b}. Begin by transporting the {y}, followed by the {x}.",
                {x: 0, y: 1},
                both,
                y,
                ["swap_binding", "mention_vs_order", "unseen_values"],
            )
            add(
                "same",
                f"During this transfer the {x} requires {a}; the {y} requires {a}. Begin by moving the {y}.",
                {x: 0, y: 1},
                both,
                y,
                ["equal_force", "mention_vs_order"],
            )
            add(
                "select",
                f"The schedule lists {b} for the {y} and {a} for the {x}. For the present task take the {x} alone.",
                {x: 1, y: 0},
                active,
                x,
                ["same_force_different_object", "not_ready"],
            )
            add(
                "cancel",
                f"Call off the {x} transfer. The former setpoint was {a}.",
                {x: 0},
                {x: "cancel"},
                tags=["cancel_forbid_hold"],
            )
            add(
                "forbid",
                f"You must not seize the {x} despite its listed {a}.",
                {x: 0},
                {x: "cancel"},
                tags=["cancel_forbid_hold"],
            )
            add(
                "hold",
                f"The {x} stays in your grip at {a} even on its support. Keep gripping.",
                {x: 0},
                {x: "hold"},
                tags=["cancel_forbid_hold", "support_vs_hold"],
            )
            add(
                "release",
                f"Carry the {x} under a {a} grasp. On the support, let the {x} go.",
                {x: 0},
                {x: "transfer"},
                tags=["support_vs_hold", "not_ready"],
            )
            add(
                "stage",
                f"The {x} calls for {a} during pickup; for carrying the {x} keep {b}.",
                {},
                {x: "transfer"},
                tags=["same_object_two_subtasks"],
                phase_bound={x: {"grasp": 0, "hold": 1}},
            )
            add(
                "ambiguous",
                f"The {x} is to move, but its force remains undecided between {a} and {b}.",
                {},
                {x: "transfer"},
                tags=["ambiguous_no_force"],
            )
            add(
                "absent",
                f"Please transport the {x}. Allow 12 seconds to finish.",
                {},
                {x: "transfer"},
                tags=["ambiguous_no_force"],
            )
            add("invalid", f"Lift the {x} at 7 milligrams.", {}, {x: "transfer"}, tags=["ambiguous_no_force"])
            add(
                "distractor",
                f"Give this job 12 seconds. Pickup force on the {x} is {a}.",
                {x: 1},
                {x: "transfer"},
                tags=["ambiguous_no_force"],
            )
    if split == "novel":
        for order in itertools.permutations(("puck", "ring", "cube")):
            x, y, z = order
            add(
                "triple",
                f"Job card: {x} 7 N; {y} 262.5 cN; {z} 4.125 N. Move the {z} first, then the {x}, then the {y}.",
                {x: 0, y: 1, z: 2},
                dict.fromkeys(order, "transfer"),
                z,
                ["three_objects", "mention_vs_order", "swap_binding"],
            )
    return cases


def split_cases():
    old = json.loads((S4 / "expanded_curriculum.json").read_text(encoding="utf-8"))
    train = []
    kind = ("bottle", "plush")
    for row in old:
        bound = {kind[oid]: i for i, oid in enumerate(row["binding"]) if oid in (0, 1)}
        roles = {r: s for r, s in zip(kind, row["roles"], strict=True) if s != "absent"}
        train.append(
            example(
                "train",
                "prior_stage4",
                row["text"],
                bound,
                roles,
                kind[row["first"]] if row["first"] is not None else None,
            )
        )
    return {
        split: list({c["text"]: c for c in collection}.values())
        for split, collection in (
            ("train", train + authored("train")),
            ("dev", authored("dev")),
            ("novel", authored("novel")),
        )
    }


def skeleton(text):
    spans = [(m.start, m.end, "<ref>") for m in mentions(text, VOCAB)]
    spans += [(s.start, s.end, "<quantity>") for s in quantities(text)]
    for start, end, name in sorted(spans, reverse=True):
        text = text[:start] + name + text[end:]
    return re.sub(r"\s+", " ", text.casefold()).strip()


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    cases = split_cases()
    skeletons = {k: {skeleton(c["text"]) for c in v} for k, v in cases.items()}
    for a, b in itertools.combinations(cases, 2):
        if skeletons[a] & skeletons[b]:
            raise ValueError(f"Templates overlap {a} {b}: {skeletons[a] & skeletons[b]}")
    force_sets = {
        s: sorted(
            {q.newtons for c in rows for q in quantities(c["text"]) if q.newtons is not None}, key=float
        )
        for s, rows in cases.items()
    }
    if set(force_sets["novel"]) & (set(force_sets["train"]) | set(force_sets["dev"])):
        raise ValueError("Novel normalized force assignments overlap model development")
    for s, rows in cases.items():
        for i, c in enumerate(rows):
            c["case_id"] = f"{s}-{i:04}"
            n = quantities(c["text"])
            for ix in list(c["bindings"].values()) + [
                j for v in c["phase_bindings"].values() for j in v.values()
            ]:
                if ix >= len(n) or n[ix].newtons is None:
                    raise ValueError(f"Invalid source force span for {c}")
    target = out / "frozen_cases.json"
    if target.exists() and json.loads(target.read_text(encoding="utf-8")) != cases:
        raise ValueError("Use a new output directory for a changed frozen benchmark")
    dump(target, cases)
    dump(
        out / "protocol.json",
        {
            "version": "b601-stage8-binding/1",
            "seed": SEED,
            "updates": UPDATES,
            "batch": 96,
            "optimizer": "AdamW lr=.002, weight_decay=.01",
            "stop": "one fixed fit; use no development or novel labels for thresholds or checkpoints",
            "slot_probability_gate": 0.5,
            "slot_margin_gate": 0.1,
            "permission_gate": 0.5,
            "vocabulary": VOCAB,
            "unique_texts": {k: len(v) for k, v in cases.items()},
            "unique_structural_templates": {k: len(v) for k, v in skeletons.items()},
            "numeric_force_N": force_sets,
            "historical_development_force_N": [6, 6.25],
            "cases_sha256": digest(target),
            "old_semantic_sha256": digest(S4 / "local_context/language.safetensors"),
            "frozen_regression_sha256": digest(S7 / "language_condition.safetensors"),
            "stage7_fit_sha256": digest(S7 / "fit.json"),
            "scope": "Independent language templates. Pilot visual object classifier only supports bottle/plush; other object references are supplied in separate symbolic probes.",
        },
    )
    return cases
