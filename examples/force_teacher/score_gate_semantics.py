"""Produce paired predictions and separate score keys for Window 1's common no-motor replay."""

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
from first_round_semantics import PACK, fingerprint, load_recordings, materialize, read
from gate_semantics import FOLDER, METHODS, SemanticReader
from stage8_binding_cases import ROOT, dump

from lerobot.force_control.async_plan import Attempt
from lerobot.force_student.portable_feedback import PortableTask, SourceStamp
from lerobot.policies.pi0.stage8_binding import quantities


def jsonl(path, data):
    with path.open("w", encoding="utf-8") as f:
        for row in data:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def teacher_sources(keys):
    """Join successful historical action sources for provenance, outside the prediction inputs."""
    archive = read(PACK / "development.json")["archive"]
    selected = {(s["run_uid"], s["frame_index"]) for s in keys if s["run_uid"]}
    for uid, rel in archive.items():
        root = (ROOT / rel).parents[2]
        for table in (root / "teacher").glob("*/frames.jsonl"):
            with table.open(encoding="utf-8") as f:
                frames = {
                    r["control_tick_id"]: r for r in map(json.loads, f) if (uid, r["frame_index"]) in selected
                }
            with table.with_name("control.jsonl").open(encoding="utf-8") as f:
                for r in map(json.loads, f):
                    frame = frames.get(r["tick_id"])
                    if frame is None:
                        continue
                    if frame["decision_anchor_ns"] != r["decision_anchor_ns"] or r["run_uid"] != uid:
                        raise ValueError("Historical action and semantic observation clocks differ")
                    yield {
                        "run_uid": uid,
                        "frame_index": frame["frame_index"],
                        "tick_id": r["tick_id"],
                        "teacher_source_ns": r["decision_anchor_ns"],
                        "source_table": str(table.relative_to(ROOT)),
                        "gripper_action_source": r["gripper_action_source"],
                        "send_status": r["send_status"],
                        "force_target_requested_N": r["force_target_requested_N"],
                        "target_source": r["target_source"],
                        "measured_force_N": r["force_mean_N"],
                        "force_valid": r["force_valid"],
                        "archived_action_valid": r["action_label_valid"],
                        "used_for_action_training": False,
                    }


def fixture(obj, phase, ready, support, timestamp):
    return {
        "source_ns": timestamp,
        "decision_ns": timestamp,
        "tracks": [{"id": obj, "class": obj}],
        "p_feedback": float(phase == "hold"),
        "p_ready": ready,
        "p_support": support,
        "completed_classes": [],
        "contact_track": obj,
    }


def reference(intent, slot, obj, phase, *, track, grasp):
    return {
        "gripper_intent": intent,
        "selected_span": slot,
        "object_ref": obj,
        "phase": phase,
        "track_id": track,
        "grasp_expected": grasp,
        "target_force_N": float(slot["newtons"]) if slot and intent == "GRIP" else None,
    }


def cases():
    public = read(PACK / "development.json")
    recordings = load_recordings(public["archive"])
    spec = public["continuous_replay"]
    uid = spec["run_uid"]
    start, end = spec["frame_range"]
    for name in ("recorded_stage", "recorded_switches", "recorded_missing"):
        for frame in range(start, end):
            obs, source = materialize(
                {"kind": "single_camera_pair_replay", "run_uid": uid, "frame": frame}, recordings
            )
            text = spec["instruction"]
            # The original development probe explicitly asks the hold subquery at 388. This
            # counterfactual test schedule is not a visual carry-stage annotation.
            phase = "hold" if frame >= 388 else "grasp"
            slot = int(phase == "hold")
            if name == "recorded_switches":
                if frame >= 394:
                    text += " Now keep holding at 3 N."
                    slot = 2
                if frame >= 400:
                    text += " Now keep holding at 5 N."
                    slot = 3
            if name == "recorded_missing":
                text, slot = "Grip the bottle. The undecided setting is 3 N or 5 N.", None
            gold = reference(
                "GRIP",
                asdict(quantities(text)[slot]) if slot is not None else None,
                "bottle",
                phase,
                track="single",
                grasp=phase == "grasp" and slot is not None,
            )
            yield name, frame, "continuous_recording", uid, text, obs, gold
            if name == "recorded_stage" and frame in (377, 388):
                yield (
                    "oracle_grasp_stage",
                    frame,
                    "oracle_phase",
                    uid,
                    text,
                    {**obs, "p_feedback": float(phase == "hold")},
                    gold,
                )
    for name in (
        "recorded_permission_change",
        "fixture_permission_change",
        "fixture_release_pending_support",
    ):
        for frame in range(628, 633):
            obs, _ = materialize(
                {"kind": "single_camera_pair_replay", "run_uid": uid, "frame": frame}, recordings
            )
            kind = "continuous_recording_held_start"
            if name == "fixture_permission_change":
                obs = {**obs, "p_support": 1.0, "p_feedback": 1.0}
                kind = "declared_supported_fixture_held_start"
            text = "Even after support, maintain the bottle grip at 3 N."
            release_now = frame >= 631 or name == "fixture_release_pending_support"
            if name == "fixture_release_pending_support":
                obs = {**obs, "p_support": float(frame >= 631), "p_feedback": 1.0}
                kind = "declared_delayed_support_fixture_held_start"
            if release_now:
                text += " New command: release it now."
            gold = reference(
                "RELEASE" if release_now else "GRIP",
                asdict(quantities(text)[0]),
                "bottle",
                "hold",
                track="single",
                grasp=False,
            )
            yield name, frame, kind, uid, text, obs, gold
    text = "Hold the bottle at 0 N."
    yield (
        "explicit_zero",
        0,
        "unsupported_zero_fixture",
        None,
        text,
        fixture("bottle", "hold", 1.0, 1.0, 0),
        {
            **reference("GRIP", asdict(quantities(text)[0]), "bottle", "hold", track="bottle", grasp=False),
            "target_force_N": None,
        },
    )
    keys = read(PACK / "score_keys.json")
    for item in public["cases"]:
        obs, source = materialize(item, recordings)
        g = keys[item["id"]]
        frame = item.get("frame", 0)
        kind = "archived_pair" if source else "archived_development_fixture"
        intent = "RELEASE" if g["release"] else "GRIP"
        gold = reference(intent, g["slot"], g["object"], g["phase"], track=g["track"], grasp=g["grasp"])
        yield "regression_" + item["id"], frame, kind, item.get("run_uid"), item["instruction"], obs, gold
        if item["pair"] == "supported_permission" and source:
            diagnostic = {**obs, "p_feedback": 1.0, "p_support": 1.0}
            yield (
                "oracle_" + item["id"],
                frame,
                "oracle_phase_and_support",
                item["run_uid"],
                item["instruction"],
                diagnostic,
                gold,
            )
    for i, row in enumerate(read(FOLDER / "split.json")):
        if row["split"] not in {"validation", "reserved_dev"}:
            continue
        obs = fixture(row["object"], row["phase"], row["p_ready"], row["p_support"], 1_000_000_000)
        slot = quantities(row["instruction"])[row["slot_index"]] if row["target_valid"] else None
        gold = reference(
            row["intent"],
            asdict(slot) if slot else None,
            row["object"],
            row["phase"],
            track=row["object"],
            grasp=row["phase"] == "grasp" and row["target_valid"],
        )
        yield f"{row['split']}_{i}", 0, row["split"], None, row["instruction"], obs, gold


def export():
    started = time.perf_counter()
    reader = SemanticReader()
    load_seconds = time.perf_counter() - started
    all_cases = list(cases())
    from first_round_semantics import ensure_features

    precompute = time.perf_counter()
    ensure_features(reader.engine, [c[4] for c in all_cases], "cpu")
    elapsed_features = time.perf_counter() - precompute
    events, keys, scored = [], [], []
    for name, frame, kind, uid, text, obs, gold in all_cases:
        shared = {"case_id": name, "frame_index": frame, "context_kind": kind, "run_uid": uid}
        keys.append({**shared, **gold})
        for method in METHODS:
            # Recompute the reference program on every source for all three methods. Cache only
            # the frozen text embeddings, independent of the method's evaluation order.
            reader.engine.programs.clear()
            cache_keys = len(reader.engine.programs)
            began = time.perf_counter_ns()
            output = reader.predict(method, text, obs)
            elapsed_ns = time.perf_counter_ns() - began
            request = {
                **shared,
                "method": method,
                "instruction": text,
                "observation": obs,
                "upstream_predict_ns": elapsed_ns,
                "reference_program_cache_hit": len(reader.engine.programs) == cache_keys,
                "source_ns": obs["source_ns"],
                "shared_input_sha256": fingerprint([text, obs]),
                **output,
                "object_id": output["track_id"],
                "entity_source": "shared observer tracks + method selection",
                "phase_source": kind,
                "semantic_message_revision": (
                    int(frame >= 394) + int(frame >= 400)
                    if name == "recorded_switches"
                    else int(frame >= 631)
                    if name.endswith("permission_change")
                    else 0
                ),
            }
            # The replay owner supplies its live attempt, TTL, independent support and opening.
            stamp = SourceStamp(
                Attempt(name, 0, uid or name, 0, output["track_id"] or "unbound"),
                frame,
                obs["source_ns"],
                obs["source_ns"],
                method,
            )
            message = to_portable(request, stamp)
            request["interface_version"] = message.interface_version
            events.append(request)
            intent_ok = output["gripper_intent"] == gold["gripper_intent"]
            target_ok = output["target_force_N"] == gold["target_force_N"]
            span, truth = output["selected_span"], gold["selected_span"]
            span_ok = (
                span is None
                if truth is None
                else bool(
                    span
                    and all(span[k] == truth[k] for k in ("start", "number_end", "end", "unit", "newtons"))
                )
            )
            # No numeric source is required for RELEASE/POSITION. Retain its raw pointer independently.
            applicable = gold["gripper_intent"] == "GRIP"
            requested = gold["gripper_intent"] == "RELEASE"
            emitted = output["gripper_intent"] == "RELEASE" and (output["release_probability"] or 0.0) >= 0.5
            raw = output["raw"] or {}
            native = raw.get("intent_probabilities", {}).get("RELEASE", raw.get("release_probability"))
            native_intent = raw.get("intent") if method == "B3_after" else None
            grasp_ok = ((output["grasp_probability"] or 0.0) >= 0.5) == gold["grasp_expected"]
            condition_ok = (
                intent_ok
                and target_ok
                and (span_ok or not applicable)
                and output["object_ref"] == gold["object_ref"]
                and output["phase"] == gold["phase"]
                and output["track_id"] == gold["track_id"]
                and grasp_ok
                and requested == emitted
            )
            scored.append(
                {
                    **shared,
                    "method": method,
                    "intent_ok": intent_ok,
                    "span_applicable": applicable,
                    "grasp_permission_ok": grasp_ok,
                    "native_intent": native_intent,
                    "native_intent_ok": native_intent == gold["gripper_intent"] if native_intent else None,
                    "source_span_ok": span_ok,
                    "full_condition_ok": condition_ok,
                    "release_expected": requested,
                    "native_release_grant": native >= 0.5 if native is not None else None,
                    "release_proposed": emitted,
                }
            )
    jsonl(FOLDER / "events.jsonl", events)
    jsonl(FOLDER / "gold.jsonl", keys)
    jsonl(FOLDER / "teacher_sources.jsonl", teacher_sources(keys))
    jsonl(FOLDER / "semantic_scores.jsonl", scored)
    totals = defaultdict(Counter)
    for s in scored:
        c = totals[s["context_kind"] + "/" + s["method"]]
        c["queries"] += 1
        for k in (
            "intent_ok",
            "full_condition_ok",
            "span_applicable",
            "release_expected",
            "grasp_permission_ok",
        ):
            c[k] += s[k]
        c["native_intent_available"] += s["native_intent"] is not None
        c["native_intent_ok"] += bool(s["native_intent_ok"])
        c["applicable_span_ok"] += s["span_applicable"] and s["source_span_ok"]
        for channel in ("native_release_grant", "release_proposed"):
            if s[channel] is None:
                c[channel + "_unavailable"] += 1
                continue
            c[channel + "_misses"] += s["release_expected"] and not s[channel]
            c[channel + "_false_grants"] += not s["release_expected"] and s[channel]
    dump(FOLDER / "semantic_summary.json", dict(totals))
    timings = {}
    for method in METHODS:
        values = torch.tensor(
            [r["upstream_predict_ns"] / 1e6 for r in events if r["method"] == method], dtype=torch.float64
        )
        timings[method] = {
            "queries": len(values),
            "median_ms": values.median().item(),
            "p95_ms": values.quantile(0.95).item(),
            "reference_program_cache_hits": sum(
                r["reference_program_cache_hit"] for r in events if r["method"] == method
            ),
        }
    dump(
        FOLDER / "timing.json",
        {
            "load_seconds": load_seconds,
            "extra_frozen_feature_seconds": elapsed_features,
            "evaluation_wall_seconds": time.perf_counter() - started,
            "cached_frozen_text_cpu": timings,
            "scope": "CPU, frozen sentence features precomputed; reference program recomputed per query. No network or control loop.",
        },
    )
    example = next(r for r in events if r["case_id"] == "recorded_stage" and r["frame_index"] == 388)
    dump(FOLDER / "query.json", {k: example[k] for k in ("instruction", "observation")})
    print(f"{len(keys)} queries, {len(events)} predictions")


def to_portable(request, stamp):
    if request["intent"] == "cancel":
        return PortableTask(stamp, request["subtask_ref"], "cancel", None, None, None, None)
    span = request["selected_span"]
    return PortableTask.from_gate(
        stamp,
        subtask_ref=request["subtask_ref"] or "unbound",
        gripper_intent=request["gripper_intent"],
        target_force_N=request["target_force_N"],
        target_valid=request["target_valid"],
        grasp_probability=request["grasp_probability"],
        release_probability=request["release_probability"],
        origin=request["producer"],
        source_span=(span["start"], span["number_end"]) if span and request["target_valid"] else None,
    )


def join_execution(path):
    """Join only after Window 1 ran its Owner. A counterfactual force can never be a measured outcome."""

    def rows(file):
        with file.open(encoding="utf-8") as stream:
            return list(map(json.loads, stream))

    events = {(r["case_id"], r["frame_index"], r["method"]): r for r in rows(FOLDER / "events.jsonl")}
    gold = {(r["case_id"], r["frame_index"]): r for r in rows(FOLDER / "gold.jsonl")}
    output = []
    for tick in rows(path):
        case, frame, method = tick["case_id"], tick["frame"], tick["method"]
        if method == "execution_oracle":
            continue
        event = events[case, frame, method]
        if (
            tick["shared_input_sha256"] != event["shared_input_sha256"]
            or tick["source_ns"] != event["source_ns"]
        ):
            raise ValueError("Cannot join different observations")
        if (
            tick["proposed_force_N"] != event["target_force_N"]
            or tick["proposed_intent"] != event["gripper_intent"]
        ):
            raise ValueError("Execution replay did not use the exported decision")
        truth, raw = gold[case, frame], event["raw"] or {}
        slot = event["selected_span"] or {}
        result = tick["result"]
        output.append(
            {
                "case_id": case,
                "schedule": tick["schedule"],
                "method": method,
                "frame_index": frame,
                "run_uid": event["run_uid"],
                "source_ns": event["source_ns"],
                "instruction": event["instruction"],
                "object_ref": event["object_ref"],
                "track_id": event["track_id"],
                "phase": event["phase"],
                "observed_p_feedback": event["observation"]["p_feedback"],
                "observed_p_support": event["observation"]["p_support"],
                "raw_role_or_intent": raw.get("intent"),
                "raw_release_score": raw.get("intent_probabilities", {}).get(
                    "RELEASE", raw.get("release_probability")
                ),
                "expected_intent": truth["gripper_intent"],
                "expected_target_N": truth["target_force_N"],
                "gripper_intent": event["gripper_intent"],
                "raw_number_and_unit": slot.get("raw"),
                "start": slot.get("start"),
                "end": slot.get("end"),
                "target_force_N": event["target_force_N"],
                "target_valid": event["target_valid"],
                "grasp_probability": event["grasp_probability"],
                "release_probability": event["release_probability"],
                "published": tick["published"],
                "receipt": json.dumps(tick["receipts"].get("decision")),
                "accepted_revision": tick["before"]["revision"],
                "accepted_target_N": tick["before"]["target_force_N"],
                "bc_consumed_N": tick["bc_input_target_N"],
                "feedback_active": tick["before"]["feedback_active"],
                "applied_channel": tick["execution_channel"],
                "action_source": tick["selected_source"],
                "submitted": result["submitted"],
                "reason": result["reason"],
                "physical_outcome": None,
            }
        )
    with (FOLDER / "execution_chain.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    print(f"{len(output)} non-oracle Owner ticks joined to source predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--join", type=Path, help="Window 1 recorded_events.jsonl from its completed integration"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.join:
        join_execution(args.join)
    else:
        export()
