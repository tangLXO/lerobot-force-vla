"""Trace the original frozen phase pointer and an opt-in constrained decoder through a saved Owner replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from lerobot.policies.pi0.stage8_binding import masked_sentence, quantities
from lerobot.policies.pi0.stage_binding_guard import constrain_stage, explicit_stage_slots

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs/b601_stage10/semantic_execution/phase"
BASELINE = ROOT / "outputs/b601_stage10/first_round/semantic/continuous_owner.json"
CHECKS = [
    ("recorded_request", "Grasp the bottle with 3 N; hold the bottle with 5 N.", (0, 1)),
    ("numbers_swapped", "Grasp the bottle with 5 N; hold the bottle with 3 N.", (0, 1)),
    ("clauses_reordered", "Hold the bottle with 5 N; grasp the bottle with 3 N.", (1, 0)),
    ("same_value_separate_source", "Grasp the bottle with 3 N; hold the bottle with 3 N.", (0, 1)),
    ("unit_conversion", "Grasp the bottle with 300 cN; hold the bottle with 5000 mN.", (0, 1)),
    (
        "negative_prohibition",
        "Cancel the task. Do not grasp or hold the bottle. Its old targets were 3 N and 5 N.",
        (None, None),
    ),
    ("unassigned", "Grip the bottle. The undecided setting is 3 N or 5 N.", (None, None)),
    ("contradictory", "Hold the bottle with 3 N; hold the bottle with 5 N.", (None, None)),
]


def phase_guarded_read(engine, method_name, sentence, obj, phase, ready, supported, completed=()):
    from stage8_binding_cases import VOCAB

    original = engine.read(method_name, sentence, obj, phase, ready, supported, completed=completed)
    return constrain_stage(original, explicit_stage_slots(sentence, VOCAB, obj))


def fingerprint(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def capture(engine, sentence, phase):
    """Hook the actual pointer head. A side computation of features alone would not witness its inputs."""
    slots = quantities(sentence)
    skeleton = masked_sentence(sentence, slots)
    hidden, offsets = engine.features["masked_bank"][skeleton]
    captured = {}

    def hook(_module, args, output):
        for name, value in zip(("reference", "candidate_pairs", "eligible_mask"), args, strict=True):
            captured[name] = value.detach().cpu().clone()
        for name, value in zip(("slot_logits", "role_logits", "first_logit"), output, strict=True):
            captured[name] = value.detach().cpu().clone()

    recorder = engine.l2.pointer.register_forward_hook(hook)
    try:
        engine.programs.pop(("L2", sentence, phase), None)
        decision = engine.read("L2", sentence, "bottle", phase, 1.0, 0.0)
        program = engine.program("L2", sentence, phase)
    finally:
        recorder.remove()
    # This corpus has one visible/mentioned object, so the model's first row is the bottle.
    assert list(program) == ["bottle"]
    assert decision.slot_index == program["bottle"]["slot"]
    names = ["reference", "candidate_pairs", "eligible_mask", "slot_logits", "role_logits", "first_logit"]
    tensor = {
        k: {
            "shape": list(captured[k].shape),
            "sha256": fingerprint(captured[k]),
            "values": captured[k].tolist(),
        }
        for k in names
    }
    return {
        "masked_sentence": skeleton,
        "masked_context_sha256": fingerprint(hidden),
        "offsets": offsets,
        "model_inputs_outputs": tensor,
        "candidate_slots": [asdict(s) for s in slots],
        "program": program,
        "reference_hold_flag": float(captured["reference"][0, -1]),
        "candidate_hold_flags": captured["candidate_pairs"][0, :, -4].tolist(),
        "return_index_null_first": captured["slot_logits"][0].argmax().item(),
        "decoder_chosen": decision.slot_index,
    }


def run(folder):
    import pandas as pd
    from first_round_semantics import OUT, S7, Comparators, digest, dump, ensure_features
    from stage8_binding_cases import VOCAB

    engine = Comparators(OUT)
    ensure_features(engine, {c[1] for c in CHECKS}, "cpu")
    probes, matrix = {}, []
    for case, text, gold in CHECKS:
        syntax = explicit_stage_slots(text, VOCAB, "bottle")
        for idx, phase in enumerate(("grasp", "hold")):
            expected_slot = quantities(text)[gold[idx]] if gold[idx] is not None else None
            rid = f"{case}/{phase}"
            probes[rid] = capture(engine, text, phase)
            for method in ("L0", "L2"):
                original = engine.read(method, text, "bottle", phase, 1.0, 0.0)
                constrained = phase_guarded_read(engine, method, text, "bottle", phase, 1.0, 0.0)
                for name, d in (("original", original), ("explicit_stage_guard", constrained)):
                    matrix.append(
                        {
                            "case": case,
                            "sentence": text,
                            "phase": phase,
                            "method": method,
                            "decoder": name,
                            "gate": syntax.status,
                            "explicit_slots": {k: v.index for k, v in syntax.by_stage.items()},
                            "expected_slot": gold[idx],
                            "slot": d.slot_index,
                            "force_n": d.active_force_N,
                            "raw_role": d.intent,
                            "refusal": d.refusal,
                            "grasp_proposal": d.grasp_probability,
                            "release_proposal": d.release_probability,
                            "exact_active_slot_or_refusal": (
                                d.slot_index == gold[idx]
                                and (
                                    d.active_force_N == float(expected_slot.newtons)
                                    and d.selected_span == asdict(expected_slot)
                                    if expected_slot is not None
                                    else d.active_force_N is None
                                    and d.selected_span is None
                                    and not d.grasp_probability
                                    and not d.release_probability
                                )
                            ),
                        }
                    )
    archived = json.loads(BASELINE.read_bytes())
    vision = pd.read_parquet(S7 / "conditions.parquet", filters=[("run_uid", "==", archived["run_uid"])])
    vision = vision.set_index("frame_index")
    by_method = {m: {r["frame"]: r for r in v["rows"]} for m, v in archived["methods"].items()}
    frame_rows = []
    for i, r in by_method["B3_frozen_pointer"].items():
        b1 = by_method["B1_rule"][i]
        s = vision.loc[i]
        phase = "hold" if s.p_feedback_intent >= 0.5 else "grasp"
        diagnostic = probes[f"recorded_request/{phase}"]
        p = diagnostic["program"]["bottle"]
        d = r["raw_readout"]
        if phase != r["semantic_phase"] or p["slot"] != d["slot_index"] or p["role"] != d["intent"]:
            raise ValueError("Observed stage, fresh inference and archived raw decision disagree")
        expected = 0 if phase == "grasp" else 1
        explicit = explicit_stage_slots(archived["instruction"], VOCAB, "bottle").by_stage
        frame_rows.append(
            {
                "frame": i,
                "source_ns": r["source_ns"],
                "observed_object": s.predicted_object,
                "p_feedback": float(s.p_feedback_intent),
                "observed_phase": phase,
                "reference_hold": diagnostic["reference_hold_flag"],
                "pair_hold": diagnostic["candidate_hold_flags"],
                "actual_model_io": f"recorded_request/{phase}",
                "input_ref_sha": diagnostic["model_inputs_outputs"]["reference"]["sha256"],
                "input_pairs_sha": diagnostic["model_inputs_outputs"]["candidate_pairs"]["sha256"],
                "slot_probs_null_grasp_hold": p["span_probabilities"],
                "candidate_roles_from_explicit_text": {k: asdict(v) for k, v in explicit.items()},
                "model_role": d["intent"],
                "expected_slot": expected,
                "B3_slot": d["slot_index"],
                "B3_span": d["selected_span"],
                "B3_active_n": d["active_force_N"],
                "B3_revision": r["revision"],
                "B3_update_status": r["receipt"].get("revision"),
                "B3_owner_source": r["tick"]["source"],
                "B3_consumed_n": r["consumed_feedback_target_n"],
                "B1_slot": b1["raw_readout"]["slot_index"],
                "B1_revision": b1["revision"],
                "B1_update_status": b1["receipt"].get("revision"),
                "B1_consumed_n": b1["consumed_feedback_target_n"],
                "B3_stop_or_submit": r["tick"]["reason"],
            }
        )
    first = next(r for r in frame_rows if r["expected_slot"] != r["B3_slot"])
    folder.mkdir(parents=True, exist_ok=True)
    dump(folder / "pointer_io.json", probes)
    dump(folder / "controls.json", matrix)
    with (folder / "frames.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=frame_rows[0])
        writer.writeheader()
        for r in frame_rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                    for k, v in r.items()
                }
            )
    scores = {
        f"{m}/{v}": sum(
            bool(r["exact_active_slot_or_refusal"]) for r in matrix if r["method"] == m and r["decoder"] == v
        )
        for m in ("L0", "L2")
        for v in ("original", "explicit_stage_guard")
    }
    paths = [
        BASELINE,
        S7 / "conditions.parquet",
        OUT / "features.pt",
        OUT / "l2_span_binding.safetensors",
        Path(__file__),
        ROOT / "src/lerobot/policies/pi0/stage8_binding.py",
        ROOT / "src/lerobot/policies/pi0/stage_binding_guard.py",
    ]
    summary = {
        "scope": "archived replay, counterfactual utterances, frozen pointer, no hardware or training",
        "first_wrong": first,
        "checks_per_method": len(CHECKS) * 2,
        "exact_active_slot_or_refusal": scores,
        "source_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
        "result_sha256": {
            p.name: digest(p)
            for p in (folder / "frames.csv", folder / "controls.json", folder / "pointer_io.json")
        },
    }
    dump(folder / "summary.json", summary)
    print(json.dumps({"first_wrong": first, "control_scores": scores}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT_DIR)
    torch.set_num_threads(4)
    run(parser.parse_args().output)
