"""Score spans, language roles, physical-observation proposals and explicit C1 portability separately."""

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from stage7_semantic_experiment.assets import ANN
from stage8_binding_cases import ROOT, S7, VOCAB, digest, dump

from lerobot.force_control.async_plan import Attempt
from lerobot.force_student.portable_feedback import PortableTask, SourceStamp
from lerobot.policies.pi0.grounded_task import OBJECTS, ROLES
from lerobot.policies.pi0.stage7_semantics import LanguageConditionHead
from lerobot.policies.pi0.stage8_binding import (
    BindingDecision,
    SpanBindingPolicy,
    decide,
    masked_sentence,
    quantities,
    rule_program,
)


class Comparators:
    def __init__(self, out):
        self.l2 = SpanBindingPolicy().eval()
        self.l2.load_state_dict(load_file(out / "l2_span_binding.safetensors"))
        self.l1 = LanguageConditionHead().eval()
        self.l1.load_state_dict(load_file(S7 / "language_condition.safetensors"))
        self.features = torch.load(out / "features.pt", weights_only=True)
        self.programs = {}
        self.regressions = {}

    def program(self, method, text, phase):
        key = (method, text, phase)
        if key not in self.programs:
            if method == "L0":
                self.programs[key] = rule_program(text, VOCAB, phase)
            else:
                code, offsets = self.features["masked_bank"][masked_sentence(text, quantities(text))]
                self.programs[key] = self.l2.program(text, VOCAB, phase, code, offsets)
        return self.programs[key]

    def regression(self, text):
        if text not in self.features["raw_bank"]:
            return None
        if text not in self.regressions:
            feature, mask = self.features["raw_bank"][text]
            force, _, role = self.l1(feature[None].float(), mask[None])
            self.regressions[text] = force[0].tolist(), role[0].softmax(1).tolist()
        return self.regressions[text]

    def read(self, method, text, obj, phase, ready, supported, completed=()):
        if method != "L1":
            return decide(
                self.program(method, text, phase),
                text,
                obj,
                phase,
                ready,
                supported,
                producer=method,
                completed=completed,
            )
        read = self.regression(text)
        if obj not in OBJECTS or read is None:
            why = "object_outside_frozen_binary_head" if obj not in OBJECTS else "legacy_context_limit"
            return BindingDecision(method, obj, phase, "unknown", None, None, None, None, None, 0.0, 0.0, why)
        i = OBJECTS.index(obj)
        force, probs = read[0][i], read[1][i]
        role = ROLES[int(np.argmax(probs))]
        return BindingDecision(
            method,
            obj,
            phase,
            role,
            None,
            None,
            force,
            force if role in ("hold", "transfer") else None,
            None,
            float(ready * (probs[ROLES.index("transfer")] + probs[ROLES.index("hold")])),
            float(supported * probs[ROLES.index("transfer")]),
            None,
        )


def gold(c, obj, phase):
    idx = c["phase_bindings"].get(obj, {}).get(phase, c["bindings"].get(obj))
    count = quantities(c["text"])
    val = float(count[idx].newtons) if idx is not None else None
    return idx, val, c["roles"].get(obj, "absent")


def line(c, actual_ref, phase, result, **context):
    idx, value, role = gold(c, actual_ref, phase)
    span = result.selected_span
    return {
        "case_id": c["case_id"],
        "split": c["split"],
        "family": c["family"],
        "tags": "|".join(c["tags"]),
        "instruction": c["text"],
        "query_ref": actual_ref,
        "phase": phase,
        "gold_role": role,
        "gold_slot": idx,
        "gold_force_N": value,
        "gold_first": c["first"],
        "method": result.producer,
        "observed_object": result.object_ref,
        "pred_role": result.intent,
        "pred_first": result.first_ref,
        "slot": result.slot_index,
        "raw_span_text": span["raw"] if span else None,
        "span_start": span["start"] if span else None,
        "number_end": span["number_end"] if span else None,
        "span_end": span["end"] if span else None,
        "normalized_decimal_N": span["newtons"] if span else None,
        "pred_force_N": result.bound_force_N,
        "active_force_N": result.active_force_N,
        "p_grasp": result.grasp_probability,
        "p_release": result.release_probability,
        "refusal": result.refusal,
        **context,
    }


def symbolic(engine, cases):
    output = []
    programs = {}
    progress = []
    for c in cases:
        names = set(c["roles"]) | set(c["phase_bindings"])
        for name in sorted(names):
            for phase in ("grasp", "hold") if c["phase_bindings"] else ("grasp",):
                for method in ("L0", "L1", "L2"):
                    for context, ready, supported in [
                        ("ready", 1.0, 0.0),
                        ("not_ready", 0.0, 0.0),
                        ("supported", 0.0, 1.0),
                    ]:
                        result = engine.read(method, c["text"], name, phase, ready, supported)
                        output.append(
                            line(
                                c,
                                name,
                                phase,
                                result,
                                context=context,
                                object_source="fixed symbolic reference",
                                ready=ready,
                                supported=supported,
                            )
                        )
                programs[f"{c['case_id']}/{phase}"] = {
                    "text": c["text"],
                    "source_slots": [asdict(v) for v in quantities(c["text"])],
                    "learned": engine.program("L2", c["text"], phase),
                    "rule": engine.program("L0", c["text"], phase),
                }
        if c["family"] == "novel_triple":
            # Frozen job card explicitly specifies last-mentioned first, then first-mentioned, then second.
            x, y, z = c["bindings"]
            sequence = (z, x, y)
            for i, active in enumerate(sequence):
                for method in ("L0", "L1", "L2"):
                    out = engine.read(method, c["text"], active, "grasp", 1.0, 0.0, completed=sequence[:i])
                    progress.append(
                        {
                            "case_id": c["case_id"],
                            "method": method,
                            "current_symbolic_ref": active,
                            "completed_refs": ",".join(sequence[:i]),
                            "correct_source_slot": c["bindings"][active],
                            "predicted_source_slot": out.slot_index,
                            "predicted_first_remaining_ref": out.first_ref,
                            "active_force_N": out.active_force_N,
                            "grasp_proposal": out.grasp_probability,
                        }
                    )
    return pd.DataFrame(output), programs, pd.DataFrame(progress)


def metric(rows):
    target = rows.gold_force_N.notna()
    predicted = rows.pred_force_N.notna()
    selected = rows.slot.notna()
    correct_value = (rows.pred_force_N - rows.gold_force_N).abs() < 1e-6
    close = (rows.pred_force_N - rows.gold_force_N).abs() <= 0.5
    copy_ok = 0
    copy_n = 0
    for r in rows.loc[selected].itertuples():
        copy_n += 1
        raw = r.instruction[int(r.span_start) : int(r.span_end)]
        copy_ok += int(raw == r.raw_span_text and float(r.normalized_decimal_N) == r.pred_force_N)
    return {
        "rows": len(rows),
        "known_bindings": int(target.sum()),
        "binding_exact_N": int((target & correct_value).sum()),
        "binding_within_0_5_N": int((target & close).sum()),
        "correct_original_slot": int((target & (rows.slot == rows.gold_slot)).sum())
        if rows.method.iloc[0] != "L1"
        else None,
        "source_copies_correct": copy_ok if rows.method.iloc[0] != "L1" else None,
        "source_copies_emitted": copy_n if rows.method.iloc[0] != "L1" else None,
        "numberless_or_ambiguous": int((~target).sum()),
        "correctly_no_bound_value": int((~target & ~predicted).sum()),
        "covered_known": int((target & predicted).sum()),
        "roles_correct": int((rows.pred_role == rows.gold_role).sum()),
        "all_oracle_scene_roles": len(rows),
    }


def summaries(table):
    metrics = []
    complete = []
    authorization = []
    anchors = table[table.context == "ready"]
    for (split, method), rows in anchors.groupby(["split", "method"]):
        metrics.append({"split": split, "method": method, "family": "ALL", **metric(rows)})
        for name, group in rows.groupby("family"):
            metrics.append({"split": split, "method": method, "family": name, **metric(group)})
        for (case, phase), g in rows.groupby(["case_id", "phase"]):
            live = g[g.gold_force_N.notna()]
            if len(live) < 2:
                continue
            span_cap = method != "L1"
            complete.append(
                {
                    "split": split,
                    "case_id": case,
                    "family": g.family.iloc[0],
                    "method": method,
                    "phase": phase,
                    "objects": len(live),
                    "equal_values": live.gold_force_N.nunique() == 1,
                    "all_spans_correct": bool((live.slot == live.gold_slot).all()) if span_cap else None,
                    "all_values_exact": bool(((live.gold_force_N - live.pred_force_N).abs() < 1e-6).all()),
                    "all_values_within_half": bool(
                        ((live.gold_force_N - live.pred_force_N).abs() <= 0.5).all()
                    ),
                    "declared_first": g.gold_first.iloc[0],
                    "predicted_first": g.pred_first.iloc[0],
                    "predicted_order_correct": bool(g.pred_first.iloc[0] == g.gold_first.iloc[0])
                    if g.gold_first.notna().any()
                    else None,
                }
            )
    for (split, method), r in table.groupby(["split", "method"]):
        ready = r[r.context == "ready"]
        supported = r[r.context == "supported"]
        unready = r[r.context == "not_ready"]
        cancel = ready[ready.gold_role == "cancel"]
        holding = supported[supported.gold_role == "hold"]
        transfer = supported[
            supported.tags.str.contains("support_vs_hold") & (supported.gold_role == "transfer")
        ]
        authorization.append(
            {
                "split": split,
                "method": method,
                "cancel_or_forbid": len(cancel),
                "false_grants": int((cancel.p_grasp >= 0.5).sum()),
                "deferred_refs": int((ready.gold_role == "deferred").sum()),
                "false_deferred_grants": int(
                    ((ready.gold_role == "deferred") & (ready.p_grasp >= 0.5)).sum()
                ),
                "not_ready_queries": len(unready),
                "not_ready_grants": int((unready.p_grasp >= 0.5).sum()),
                "supported_hold_requested": len(holding),
                "supported_false_releases": int((holding.p_release >= 0.5).sum()),
                "supported_release_requested": len(transfer),
                "supported_correct_releases": int((transfer.p_release >= 0.5).sum()),
            }
        )
    return pd.DataFrame(metrics), pd.DataFrame(complete), pd.DataFrame(authorization)


def real_observations(engine, cases):
    raw = pd.read_parquet(S7 / "conditions.parquet")
    events = pd.read_csv(ANN).set_index("run_uid")
    manifest = json.loads(
        (ROOT / "outputs/model_development_20261126/teacher_pilot_index.json").read_text(encoding="utf-8")
    )["episodes"]
    data = []
    challenges = []
    samples = []
    for item in manifest:
        uid = item["run_uid"]
        r = raw[raw.run_uid == uid]
        annot = events.loc[uid]
        real_object = "plush" if item["object_id"] == "small_plush_toy" else "bottle"
        start = int(annot.teacher_hold_on)
        stop = int(annot.teacher_effective_open)
        text = item["task"]
        for s in r.itertuples():
            phase = "hold" if s.requested_mode == "force_feedback" else "grasp"
            for method in ("L0", "L1", "L2"):
                dec = engine.read(
                    method,
                    text,
                    s.predicted_object,
                    phase,
                    s.p_grasp_observation_only,
                    s.p_release_observation_only,
                )
                data.append(
                    {
                        "run_uid": uid,
                        "split": s.split,
                        "frame_index": s.frame_index,
                        "source_ns": s.source_ns,
                        "method": method,
                        "observed_object": s.predicted_object,
                        "gold_active_object": real_object if start - 50 <= s.frame_index < stop else None,
                        "phase": phase,
                        "intent": dec.intent,
                        "raw_slot": dec.slot_index,
                        "binding_N": dec.bound_force_N,
                        "active_N": dec.active_force_N,
                        "gold_force_N": item["target_N"],
                        "p_grasp": dec.grasp_probability,
                        "p_release": dec.release_probability,
                    }
                )
        if r.split.iloc[0] != "dev":
            continue
        contexts = {
            "approach": start - 10,
            "confirmed_air": (int(annot.air_start) + int(annot.air_stop_exclusive)) // 2,
            "confirmed_support": int(annot.stable_start),
        }
        for context, f in contexts.items():
            s = r[r.frame_index == f].iloc[0]
            phase = "hold" if s.requested_mode == "force_feedback" else "grasp"
            for c in cases:
                if not set(c["roles"]).issubset({"bottle", "plush"}):
                    continue
                for method in ("L0", "L1", "L2"):
                    result = engine.read(
                        method,
                        c["text"],
                        s.predicted_object,
                        phase,
                        s.p_grasp_observation_only,
                        s.p_release_observation_only,
                    )
                    challenges.append(
                        line(
                            c,
                            real_object,
                            phase,
                            result,
                            context=context,
                            object_source="stage4 dual camera prediction",
                            run_uid=uid,
                            frame_index=f,
                            source_ns=int(s.source_ns),
                            ready=float(s.p_grasp_observation_only),
                            supported=float(s.p_release_observation_only),
                        )
                    )
            if context == "approach":
                result = engine.read(
                    "L2",
                    text,
                    s.predicted_object,
                    phase,
                    s.p_grasp_observation_only,
                    s.p_release_observation_only,
                )
                stamp = SourceStamp(
                    Attempt("stage8-archived-pick", 1, item["episode_uid"], 0, s.predicted_object),
                    int(f),
                    int(s.source_ns),
                    int(s.source_ns) + 200_000_000,
                    "L2",
                )
                packet = result.to_portable(stamp, mode=s.requested_mode)
                assert PortableTask.from_payload(packet.to_payload()) == packet
                samples.append(
                    {
                        "run_uid": uid,
                        "instruction_for_audit_only": text,
                        "readout": asdict(result),
                        "portable": packet.to_payload(),
                    }
                )
    actual = pd.DataFrame(data)
    cf = pd.DataFrame(challenges)
    joined = actual[actual.method == "L1"].merge(raw, on=["run_uid", "frame_index"], validate="one_to_one")
    diff = {
        k: float((joined[a] - joined[b]).abs().max())
        for k, a, b in [
            ("force_N", "binding_N", "c1_force_N"),
            ("grasp", "p_grasp_x", "p_grasp_y"),
            ("release", "p_release_x", "p_release_y"),
        ]
    }
    if max(diff.values()) > 1e-5:
        raise AssertionError(diff)
    return actual, cf, samples, diff


def evidence_slices(out, engine, table, actual, cf):
    tagged = []
    sources = []
    counter = []
    swaps = []
    ready = table[table.context == "ready"]
    for tag in sorted({v for raw in ready.tags for v in raw.split("|")}):
        part = ready[[tag in s.split("|") for s in ready.tags]]
        for (split, method), g in part.groupby(["split", "method"]):
            tagged.append({"category": tag, "split": split, "method": method, **metric(g)})
    pd.DataFrame(tagged).to_csv(out / "ten_category_metrics.csv", index=False)
    ann = pd.read_csv(ANN).set_index("run_uid")
    for (uid, method), g in actual.groupby(["run_uid", "method"]):
        a = ann.loc[uid]
        active = g[g.gold_active_object.notna()]
        on = int(a.teacher_hold_on)
        off = int(a.teacher_effective_open)
        pre = g[g.frame_index.between(on - 50, on - 1)]
        air = g[g.frame_index.between(int(a.air_start), int(a.air_stop_exclusive) - 1)]
        supported = (
            g[g.frame_index.between(int(a.stable_start), int(a.stable_stop_exclusive) - 1)]
            if pd.notna(a.stable_start)
            else g.iloc[:0]
        )
        positive = g[(g.frame_index > on) & (g.p_release >= 0.5)]
        sources.append(
            {
                "split": g.split.iloc[0],
                "run_uid": uid,
                "method": method,
                "active": len(active),
                "visual_correct": int((active.observed_object == active.gold_active_object).sum()),
                "binding_exact": int(((active.binding_N - active.gold_force_N).abs() < 1e-6).sum()),
                "binding_within_0_5_N": int(((active.binding_N - active.gold_force_N).abs() <= 0.5).sum()),
                "pre_grants": int((pre.p_grasp >= 0.5).sum()),
                "pre": len(pre),
                "air_releases": int((air.p_release >= 0.5).sum()),
                "air": len(air),
                "support_releases": int((supported.p_release >= 0.5).sum()),
                "support_before_teacher_exit": len(supported),
                "first_release_after_contact_frame": None
                if positive.empty
                else int(positive.frame_index.iloc[0]),
                "first_release_minus_teacher_exit_frames": None
                if positive.empty
                else int(positive.frame_index.iloc[0]) - off,
            }
        )
    pd.DataFrame(sources).to_csv(out / "recorded_source_events.csv", index=False)
    for (split, method), g in cf.groupby(["split", "method"]):
        matching = g[g.gold_role.isin(["cancel", "hold", "transfer"])]
        cancels = matching[(matching.context == "approach") & (matching.gold_role == "cancel")]
        holds = matching[(matching.context == "confirmed_support") & (matching.gold_role == "hold")]
        release = matching[
            (matching.context == "confirmed_support")
            & matching.tags.str.contains("support_vs_hold")
            & (matching.gold_role == "transfer")
        ]
        air = matching[(matching.context == "confirmed_air") & matching.tags.str.contains("support_vs_hold")]
        good = g[(g.context == "approach") & g.family.eq(f"{split}_single") & g.gold_role.eq("transfer")]
        wrong = g[(g.context == "approach") & g.family.eq(f"{split}_single") & g.gold_role.eq("absent")]
        counter.append(
            {
                "split": split,
                "method": method,
                "positive_object_at_fixed_force_cases": len(good),
                "positive_object_force_within_half": int(
                    ((good.pred_force_N - good.gold_force_N).abs() <= 0.5).sum()
                ),
                "wrong_object_cases": len(wrong),
                "wrong_object_granted": int((wrong.p_grasp >= 0.5).sum()),
                "matching_cancel_queries": len(cancels),
                "cancel_granted": int((cancels.p_grasp >= 0.5).sum()),
                "supported_hold_queries": len(holds),
                "hold_released": int((holds.p_release >= 0.5).sum()),
                "supported_release_queries": len(release),
                "release_permitted": int((release.p_release >= 0.5).sum()),
                "air_queries": len(air),
                "air_released": int((air.p_release >= 0.5).sum()),
            }
        )
    pd.DataFrame(counter).to_csv(out / "recorded_counterfactual_events.csv", index=False)
    original = pd.read_parquet(S7 / "action_probes.parquet")
    historic = pd.read_parquet(S7 / "conditions.parquet").set_index(["run_uid", "frame_index"])
    for row in original.itertuples():
        src = historic.loc[(row.run_uid, row.frame_index)]
        phase = "hold" if src.requested_mode == "force_feedback" else "grasp"
        for method in ("L0", "L1", "L2"):
            result = engine.read(
                method,
                row.instruction,
                src.predicted_object,
                phase,
                src.p_grasp_observation_only,
                src.p_release_observation_only,
            )
            swaps.append(
                {
                    "run_uid": row.run_uid,
                    "frame_index": row.frame_index,
                    "method": method,
                    "source_instruction": row.instruction,
                    "requested_N": row.probe_target_N,
                    **asdict(result),
                }
            )
    dump(out / "same_frame_force_swaps.json", swaps)


@torch.inference_mode()
def evaluate(out):
    groups = json.loads((out / "frozen_cases.json").read_text(encoding="utf-8"))
    cases = groups["dev"] + groups["novel"]
    engine = Comparators(out)
    symbolic_rows, programs, progress = symbolic(engine, cases)
    symbolic_rows.to_parquet(out / "language_predictions.parquet", index=False)
    dump(out / "raw_programs.json", programs)
    progress.to_csv(out / "symbolic_task_progress.csv", index=False)
    m, complete, auth = summaries(symbolic_rows)
    m.to_csv(out / "language_metrics.csv", index=False)
    complete.to_csv(out / "complete_bindings.csv", index=False)
    auth.to_csv(out / "symbolic_authorization.csv", index=False)
    actual, cf, samples, diff = real_observations(engine, cases)
    actual.to_parquet(out / "recorded_predictions.parquet", index=False)
    cf.to_parquet(out / "fixed_scene_predictions.parquet", index=False)
    dump(out / "portable_examples.json", samples)
    evidence_slices(out, engine, symbolic_rows, actual, cf)
    dump(
        out / "verification.json",
        {
            "exact_historical_rows": len(actual[actual.method == "L1"]),
            "frozen_l1_max_absolute_difference": diff,
            "language_queries_all_methods": len(symbolic_rows),
            "real_scene_language_queries_all_methods": len(cf),
            "recorded_rows_all_methods": len(actual),
            "training_checkpoint": digest(out / "l2_span_binding.safetensors"),
            "fixed_split": digest(out / "frozen_cases.json"),
            "source_cases_replacing_actions": 0,
        },
    )
