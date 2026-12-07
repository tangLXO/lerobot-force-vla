"""Run the fixed-budget B601 variable-reference force binding study."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from stage8_binding_cases import OUT, S4, SEED, UPDATES, VOCAB, digest, dump, freeze
from torch.nn import functional

from lerobot.policies.pi0.grounded_task import ROLES
from lerobot.policies.pi0.stage8_binding import (
    SpanBindingPolicy,
    masked_sentence,
    mentions,
    quantities,
    reference_features,
)


def packed_training(cases, bank):
    records = []
    for c in cases:
        sentence = c["text"]
        nums = quantities(sentence)
        h, offsets = bank[masked_sentence(sentence, nums)]
        names = list(dict.fromkeys(m.name for m in mentions(sentence, VOCAB)))
        # One absent reference offers the same negative-object control for each sentence.
        missing = next((r for r in VOCAB if r not in names), None)
        if missing:
            names.append(missing)
        for name in names:
            for phase in ("grasp", "hold"):
                ref, pairs = reference_features(sentence, VOCAB, name, phase, h, offsets)
                truth = c["phase_bindings"].get(name, {}).get(phase, c["bindings"].get(name))
                chosen = 0 if truth is None else truth + 1
                records.append(
                    (
                        ref,
                        pairs,
                        [q.newtons is not None for q in nums],
                        chosen,
                        ROLES.index(c["roles"].get(name, "absent")),
                        int(c["first"] == name),
                        c["family"] == "prior_stage4",
                    )
                )
    refs, pairs, eligible, targets, roles, first, legacy = map(list, zip(*records, strict=True))
    width = max(1, max(map(len, pairs)))
    p = refs[0].new_zeros(len(pairs), width, pairs[0].shape[-1])
    mask = torch.zeros((len(pairs), width), dtype=torch.bool)
    for i, (a, e) in enumerate(zip(pairs, eligible, strict=True)):
        p[i, : len(a)] = a
        mask[i, : len(e)] = torch.tensor(e, dtype=torch.bool)
    return (
        torch.stack(refs),
        p,
        mask,
        torch.tensor(targets),
        torch.tensor(roles),
        torch.tensor(first).float(),
        torch.tensor(legacy),
    )


def fit(out):
    inputs = json.loads((out / "frozen_cases.json").read_text(encoding="utf-8"))
    config = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    if digest(out / "frozen_cases.json") != config["cases_sha256"]:
        raise ValueError("Changed benchmark")
    bank = torch.load(out / "features.pt", weights_only=True)["masked_bank"]
    torch.manual_seed(SEED)
    model = SpanBindingPolicy()
    prior = load_file(S4 / "local_context/language.safetensors")
    for name, layer in [("project", model.project), ("local", model.local)]:
        layer.load_state_dict({k[len(name) + 1 :]: v for k, v in prior.items() if k.startswith(name + ".")})
        layer.requires_grad_(False)
    ref, pairs, mask, target, role, first, legacy = packed_training(inputs["train"], bank)
    # Preserve the known prior distribution while providing supervision for rejection and per-phase assignment.
    old = torch.where(legacy)[0]
    new = torch.where(~legacy)[0]
    weights = role.bincount(minlength=len(ROLES)).float().clamp_min(1).rsqrt()
    weights = weights / weights.mean()
    pos_weight = ((first == 0).sum() / first.sum().clamp_min(1)).clamp(max=5)
    optimizer = torch.optim.AdamW(model.pointer.parameters(), lr=0.002, weight_decay=0.01)
    g = torch.Generator().manual_seed(SEED + 1)
    losses = []
    for update in range(1, UPDATES + 1):
        indices = torch.cat(
            [
                old[torch.randint(len(old), (48,), generator=g)],
                new[torch.randint(len(new), (48,), generator=g)],
            ]
        )
        logits, role_logits, first_logits = model.pointer(ref[indices], pairs[indices], mask[indices])
        a = functional.cross_entropy(logits, target[indices])
        b = functional.cross_entropy(role_logits, role[indices], weight=weights)
        d = functional.binary_cross_entropy_with_logits(first_logits, first[indices], pos_weight=pos_weight)
        loss = a + b + 0.5 * d
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(
            {
                "update": update,
                "span_ce": float(a.detach()),
                "role_ce": float(b.detach()),
                "first_bce": float(d.detach()),
                "total": float(loss.detach()),
            }
        )
    model.eval()
    save_file(model.state_dict(), out / "l2_span_binding.safetensors")
    pd.DataFrame(losses).to_csv(out / "training_curve.csv", index=False)
    dump(
        out / "training.json",
        {
            "seed": SEED,
            "updates": UPDATES,
            "batch": 96,
            "old_new_rows_per_update": [48, 48],
            "reference_phase_examples": len(target),
            "role_order": ROLES,
            "role_training_counts": role.bincount(minlength=len(ROLES)).tolist(),
            "first_positive_weight": float(pos_weight),
            "train_force_intervals": "Original supervised textual slot indices only. No real action or force trajectory relabeled.",
            "trainable_parameters": sum(p.numel() for p in model.pointer.parameters()),
            "frozen_project_and_local_parameters": sum(
                p.numel() for n, p in model.named_parameters() if not n.startswith("pointer.")
            ),
            "weight_sha256": digest(out / "l2_span_binding.safetensors"),
            "cases_sha256": digest(out / "frozen_cases.json"),
            "train_only_case_ids": [c["case_id"] for c in inputs["train"]],
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["freeze", "encode", "fit", "evaluate"])
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    torch.set_num_threads(3)
    if a.step == "freeze":
        freeze(a.out)
    elif a.step == "encode":
        from stage8_binding_features import encode

        encode(a.out, a.device)
    elif a.step == "fit":
        fit(a.out)
    else:
        from stage8_binding_score import evaluate

        evaluate(a.out)


if __name__ == "__main__":
    main()
