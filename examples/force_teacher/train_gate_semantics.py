"""Single seeded fit of the phase pointer and three-way request head on frozen features."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
from gate_semantic_data import queries
from gate_semantics import FOLDER, INTENTS, GateHeads, SemanticReader, features
from safetensors.torch import save_file
from stage8_binding_cases import OUT, digest, dump
from torch.nn import functional
from torch.nn.utils.rnn import pad_sequence


def prepare(folder):
    from first_round_semantics import PACK, ensure_features, read
    from semantic_phase_diagnostic import CHECKS

    folder.mkdir(exist_ok=True, parents=True)
    rows = queries()
    dump(folder / "split.json", rows)
    reader = SemanticReader(folder, load_head=False)
    engine = reader.engine
    base = torch.load(OUT / "features.pt", weights_only=True)["masked_bank"]
    texts = {r["instruction"] for r in rows + read(PACK / "development.json")["cases"]} | {
        c[1] for c in CHECKS
    }
    ensure_features(engine, texts, "cpu")
    bank = engine.features["masked_bank"]
    torch.save({k: v for k, v in bank.items() if k not in base}, folder / "frozen_features.pt")


def pack(bank, rows):
    vectors = [features(bank, r["instruction"], r["object"], r["phase"], r["p_support"]) for r in rows]
    refs, pairs, valid = zip(*vectors, strict=True)
    return (
        torch.stack(refs),
        pad_sequence(pairs, batch_first=True),
        pad_sequence(valid, batch_first=True),
        torch.tensor([INTENTS.index(r["intent"]) for r in rows]),
        torch.tensor([r["slot_index"] + 1 if r["target_valid"] else 0 for r in rows]),
    )


def losses(head, batch):
    ref, pairs, valid, intent, slot = batch
    logits, scores = head(ref, pairs, valid)
    grip = intent == INTENTS.index("GRIP")
    # A missing force in a grip instruction trains explicit null. POSITION / RELEASE have no force loss.
    loss = functional.cross_entropy(logits, intent)
    if grip.any():
        loss = loss + functional.cross_entropy(scores[grip], slot[grip])
    correct = (logits.argmax(1) == intent) & (~grip | (scores.argmax(1) == slot))
    return loss, correct.float().mean().item()


def main(folder):
    torch.manual_seed(1204)
    torch.set_num_threads(2)
    reader = SemanticReader(folder, load_head=False)
    rows = json.loads((folder / "split.json").read_bytes())
    train = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "validation"]
    bank = reader.engine.features["masked_bank"]
    training, val = pack(bank, train), pack(bank, validation)
    # Sample intent classes equally, then balance task groups within each class.
    counts = Counter((r["intent"], r["group"]) for r in train)
    groups = Counter(k[0] for k in counts)
    weights = torch.tensor([1 / (counts[r["intent"], r["group"]] * groups[r["intent"]]) for r in train])
    head = GateHeads()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002)
    start = time.monotonic()
    history = []
    best = None
    for step in range(1, 501):
        if time.monotonic() - start >= 1200:
            break
        ids = torch.multinomial(weights, 48, replacement=True)
        optimizer.zero_grad(set_to_none=True)
        loss, _ = losses(head, tuple(v[ids] for v in training))
        loss.backward()
        optimizer.step()
        if step == 1 or step % 10 == 0:
            with torch.no_grad():
                vloss, accuracy = losses(head, val)
                rank = (accuracy, -vloss.item())
                history.append(
                    {"step": step, "validation_accuracy": accuracy, "validation_loss": vloss.item()}
                )
                if best is None or rank > best:
                    best = rank
                    picked = step
                    save_file(head.state_dict(), folder / "semantic_head.safetensors")
        updates = step
    dump(
        folder / "training.json",
        {
            "actual_updates": updates,
            "selected_step": picked,
            "seed": 1204,
            "optimizer": "AdamW",
            "lr": 0.002,
            "batch_size": 48,
            "wall_seconds": time.monotonic() - start,
            "trainable_parameters": sum(p.numel() for p in head.parameters()),
            "split_counts": dict(Counter(r["split"] for r in rows)),
            "train_groups": sorted({r["group"] for r in train}),
            "selection": "validation joint intent and applicable source pointer, tie break masked cross-entropy",
            "original_pointer_sha256": digest(OUT / "l2_span_binding.safetensors"),
            "weight_sha256": digest(folder / "semantic_head.safetensors"),
            "split_sha256": digest(folder / "split.json"),
            "feature_cache_sha256": digest(folder / "frozen_features.pt"),
            "validation_history": history,
        },
    )
    print(f"{updates} updates; selected step {picked}; best validation joint accuracy {best[0]:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare", action="store_true", help="Write semantic splits and cache frozen text features"
    )
    parser.add_argument(
        "--out", type=Path, default=FOLDER, help="Run directory containing the fixed splits and features"
    )
    args = parser.parse_args()
    if (args.out / "training.json").exists():
        parser.error("This directory already contains a completed fit. Use a new --out for a separate run.")
    if args.prepare:
        torch.set_num_threads(4)
        prepare(args.out)
    else:
        main(args.out)
