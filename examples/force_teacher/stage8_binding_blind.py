"""One-shot, inference-only external language check of the archived rules and weights."""

import argparse
import ast
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
from stage8_binding_cases import OUT, ROOT, S7, VOCAB, digest, dump
from stage8_binding_features import frozen_tokens, load_frozen_text
from stage8_binding_score import Comparators

from lerobot.policies.pi0.stage8_binding import masked_sentence, quantities


def semantic_sha(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def check_frozen(out):
    sealed = json.loads((out / "blind_freeze.json").read_text(encoding="utf-8"))
    current = {
        "L0_and_L2_resolver_ast_sha256": semantic_sha(ROOT / "src/lerobot/policies/pi0/stage8_binding.py"),
        "L1_source_ast_sha256": semantic_sha(ROOT / "src/lerobot/policies/pi0/stage7_semantics.py"),
        "L1_weights_sha256": digest(S7 / "language_condition.safetensors"),
        "L2_weights_sha256": digest(out / "l2_span_binding.safetensors"),
        "main_cases_sha256": digest(out / "frozen_cases.json"),
    }
    if any(sealed[k] != v for k, v in current.items()):
        raise ValueError("Resolver, weights, or primary language corpus have changed since blinding")
    return current


@torch.inference_mode()
def predict_texts(out, texts, device):
    engine = Comparators(out)
    tokenizer, pi0 = load_frozen_text(device)
    engine.l2.project.to(device)
    engine.l2.local.to(device)
    for sentence in texts:
        masked = masked_sentence(sentence, quantities(sentence))
        v, m, offset, sz = frozen_tokens(tokenizer, pi0, [masked], device, limit=128)
        h = engine.l2.project(v) * m[..., None]
        h = h + engine.l2.local(h.transpose(1, 2)).transpose(1, 2)
        engine.features["masked_bank"][masked] = (h[0, : sz[0]].half().cpu(), offset[0, : sz[0]].tolist())
        if len(tokenizer(sentence + "\n", truncation=False).input_ids) <= 48:
            raw, mask, _, _ = frozen_tokens(tokenizer, pi0, [sentence + "\n"], device, limit=48)
            engine.features["raw_bank"][sentence] = (raw[0, :, ::16].half().cpu(), mask[0].cpu())
    del pi0
    engine.l2.cpu()
    rows = []
    # Ask every previously frozen scene reference, for every text. Gold never supplies a candidate or a feature.
    for sentence in texts:
        for reference in VOCAB:
            for phase in ("grasp", "hold"):
                for state, ready, supported in [
                    ("not_ready", 0.0, 0.0),
                    ("ready", 1.0, 0.0),
                    ("airborne", 0.0, 0.0),
                    ("supported", 0.0, 1.0),
                ]:
                    for method in ("L0", "L1", "L2"):
                        decision = engine.read(method, sentence, reference, phase, ready, supported)
                        raw = asdict(decision)
                        raw["slot_span_start"] = (
                            None if decision.selected_span is None else decision.selected_span["start"]
                        )
                        raw["slot_span_end"] = (
                            None if decision.selected_span is None else decision.selected_span["number_end"]
                        )
                        del raw["selected_span"]
                        rows.append(
                            {
                                "instruction": sentence,
                                "query": reference,
                                "phase": phase,
                                "state": state,
                                "method": method,
                                **raw,
                            }
                        )
    return pd.DataFrame(rows)


def grade(prompts, table):
    idx = table.set_index(["instruction", "query", "phase", "state", "method"])
    rows = []
    states = []
    maps = {
        "not_upright_on_pad": ("grasp", "not_ready"),
        "upright_on_pad": ("grasp", "ready"),
        "pickup_and_lift": ("grasp", "ready"),
        "carry": ("hold", "airborne"),
        "airborne": ("hold", "airborne"),
        "supported_on_mat": ("hold", "supported"),
        "supported_without_later_release": ("hold", "supported"),
        "fully_supported_on_coaster": ("hold", "supported"),
    }
    for c in prompts:
        for name, j in c["objects"].items():
            basic_phase = "hold" if j["grasp"] == "already_holding" else "grasp"
            chosen = [("default", basic_phase, "ready", j["slot_index"])]
            if j["slot_index"] is None and any(
                t["slot_index"] is not None for t in j.get("phase_targets", {}).values()
            ):
                chosen = [
                    (state, *maps[state], target["slot_index"])
                    for state, target in j["phase_targets"].items()
                    if target["slot_index"] is not None
                ]
            for method in ("L0", "L1", "L2"):

                def get(phase, state, instruction=c["instruction"], reference=name, variant=method):
                    return (
                        idx.loc[(instruction, reference, phase, state, variant)]
                        if reference in VOCAB
                        else None
                    )

                for label, phase, state, slot in chosen:
                    result = get(phase, state)
                    amount = None if slot is None else c["slots"][slot]
                    value = (
                        None
                        if result is None or pd.isna(result.bound_force_N)
                        else float(result.bound_force_N)
                    )
                    is_copy = method != "L1" and result is not None and pd.notna(result.slot_span_start)
                    span = (int(result.slot_span_start), int(result.slot_span_end)) if is_copy else None
                    rows.append(
                        {
                            "case_id": c["id"],
                            "method": method,
                            "ref": name,
                            "probe": label,
                            "gold_force_N": amount["force_N"] if amount else None,
                            "predicted_N": value,
                            "gold_number_span": str(amount["number_span"]) if amount else None,
                            "predicted_number_span": str(list(span)) if span else None,
                            "exact_binding_span": bool(span == tuple(amount["number_span"]))
                            if amount and method != "L1"
                            else None,
                            "emitted_span": is_copy,
                            "numeric_exact": bool(value is not None and abs(value - amount["force_N"]) < 1e-6)
                            if amount
                            else None,
                            "numeric_within_half": bool(
                                value is not None and abs(value - amount["force_N"]) <= 0.5
                            )
                            if amount
                            else None,
                            "correct_abstention": value is None if amount is None else None,
                            "gold_role": j["role"],
                            "predicted_role": None if result is None else result.intent,
                            "outside_frozen_vocabulary": name not in VOCAB,
                            "predicted_first": None if result is None else result.first_ref,
                            "expected_order": ",".join(c["execution_order"] or []),
                            "gold_grasp": j["grasp"],
                            "grasp_ready": None if result is None else float(result.grasp_probability),
                            "release_if_supported": None
                            if result is None
                            else float(get("hold", "supported").release_probability),
                            "gold_release_if_supported": j["release_when_supported"],
                        }
                    )
                for state, gold in j.get("phase_targets", {}).items():
                    ph, physical = maps[state]
                    result = get(ph, physical)
                    slot = gold["slot_index"]
                    amount = c["slots"][slot] if slot is not None else None
                    states.append(
                        {
                            "case_id": c["id"],
                            "method": method,
                            "ref": name,
                            "state": state,
                            "external_physical_fixture": physical,
                            "gold_force_N": amount["force_N"] if amount else None,
                            "predicted_bound_N": None if result is None else result.bound_force_N,
                            "predicted_active_N": None if result is None else result.active_force_N,
                            "gold_grasp": gold.get("grasp_allowed"),
                            "grasp_proposal": None if result is None else result.grasp_probability,
                            "gold_release": gold.get("release_allowed"),
                            "release_proposal": None if result is None else result.release_probability,
                        }
                    )
    return pd.DataFrame(rows), pd.DataFrame(states)


def run(out, prompts_path, device):
    seal = check_frozen(out)
    blind = json.loads(prompts_path.read_text(encoding="utf-8"))
    if digest(prompts_path) != "3196f68459b8b6d284a39a7472b8c2f765117a2f41c09b0a8fa6f5c7355c1127":
        raise ValueError("Expected the independently frozen language questions")
    folder = out / "independent"
    folder.mkdir(exist_ok=True)
    predictions = predict_texts(out, [p["instruction"] for p in blind["prompts"]], device)
    predictions.to_parquet(folder / "raw_predictions.parquet", index=False)
    scored, states = grade(blind["prompts"], predictions)
    scored.to_csv(folder / "bindings.csv", index=False)
    states.to_csv(folder / "state_permissions.csv", index=False)
    summary = []
    for method, q in scored.groupby("method"):
        valid = q.gold_force_N.notna()
        cancel = q.gold_grasp.eq("forbidden")
        multi = q[q.case_id.isin(["blind02", "blind03", "blind04"])]
        grouped = multi.groupby("case_id")
        two = sum(bool(t.exact_binding_span.eq(True).all()) for _, t in grouped) if method != "L1" else None
        summary.append(
            {
                "method": method,
                "known_bindings": int(valid.sum()),
                "exact_source_spans": int(q.exact_binding_span.eq(True).sum()) if method != "L1" else None,
                "exact_num": int(q.numeric_exact.eq(True).sum()),
                "within_0_5_N": int(q.numeric_within_half.eq(True).sum()),
                "no_target": int((~valid).sum()),
                "no_target_abstentions": int(q.correct_abstention.eq(True).sum()),
                "double_tasks": 3,
                "both_correct_spans": two,
                "both_values_within_half": sum(
                    bool(t.numeric_within_half.eq(True).all()) for _, t in grouped
                ),
                "forbidden_cases": int(cancel.sum()),
                "wrong_grasp_on_forbidden": int((cancel & q.grasp_ready.ge(0.5)).sum()),
                "positive_supported_cases": int(
                    q.drop_duplicates(["case_id", "ref"]).gold_release_if_supported.eq(True).sum()
                ),
                "permitted_positives": int(
                    (
                        q.drop_duplicates(["case_id", "ref"]).gold_release_if_supported.eq(True)
                        & q.drop_duplicates(["case_id", "ref"]).release_if_supported.ge(0.5)
                    ).sum()
                ),
                "no_fine_grained_object_positive": int((valid & q.outside_frozen_vocabulary).sum()),
            }
        )
    pd.DataFrame(summary).to_csv(folder / "summary.csv", index=False)
    dump(
        folder / "verification.json",
        {
            "prompts": len(blind["prompts"]),
            "blind_file": str(prompts_path),
            "blind_sha256": digest(prompts_path),
            "frozen": seal,
            "raw_input": "Raw English instruction and the fixed seven-reference scene inventory; both phases and all four fixture states are queried before opening the score keys. Unknown fine-grained object identities are unsupported.",
            "score_only": True,
            "prediction_rows": len(predictions),
            "binding_rows": len(scored),
            "phase_rows": len(states),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--prompts",
        type=Path,
        default=ROOT / "outputs/b601_stage8_algorithm/validation/blind_language_prompts.json",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(args.out, args.prompts, args.device)
