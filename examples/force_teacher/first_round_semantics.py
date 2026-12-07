"""Compare the frozen 9B semantic baselines on identical timestamped observations, offline."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import torch
from stage8_binding_cases import BASE, OUT, ROOT, S7, VOCAB, digest, dump
from stage8_binding_score import Comparators

# The adjacent stage-eight CLI uses local imports, while Owner uses repository-root imports.
sys.path.insert(0, str(ROOT))

from examples.force_teacher.stage7.coordination import BrainChunk
from examples.force_teacher.stage8.handover import HandoverCoordinator
from examples.force_teacher.stage8.handover_replay import LoggedFeedback
from lerobot.force_control.async_plan import ArmReply, Attempt, Observation
from lerobot.force_student.portable_feedback import SourceStamp
from lerobot.policies.pi0.stage8_binding import masked_sentence, quantities
from lerobot.policies.pi0.stage_binding_guard import constrain_stage, explicit_stage_slots

PACK = ROOT / "outputs/b601_stage10/first_round/semantic"
EXECUTION = ROOT / "outputs/b601_stage10/semantic_execution"
METHODS = {"B1_rule": "L0", "B3_frozen_pointer": "L2"}
GUARDED_METHODS = {"B1_stage_guard": "L0", "B3_stage_guard": "L2"}


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def method_files():
    teacher = Path(__file__).parent
    files = [
        Path(__file__),
        teacher / "first_round_semantic_replay.py",
        teacher / "semantic_release.py",
        ROOT / "src/lerobot/policies/pi0/stage_binding_guard.py",
        teacher / "first_round_semantic_join.py",
        teacher / "stage8_binding_score.py",
        teacher / "stage8_binding_cases.py",
        teacher / "stage8_binding_features.py",
        teacher / "stage8/handover.py",
        teacher / "stage7/coordination.py",
        teacher / "stage7/coordination_b601_profile.json",
        teacher / "stage7/local_b2.py",
        ROOT / "src/lerobot/policies/pi0/stage8_binding.py",
        ROOT / "src/lerobot/force_student/portable_feedback.py",
        OUT / "l2_span_binding.safetensors",
        OUT / "features.pt",
        OUT / "protocol.json",
        BASE / "model.safetensors",
        *(BASE / "tokenizer").glob("*"),
        S7 / "observed_intent.safetensors",
        S7 / "control_intent.safetensors",
        S7 / "conditions.parquet",
        S7.parent / "small_brain/weights/B2_s42.pt",
        S7.parent / "small_brain/protocol.json",
    ]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files) if p.is_file()}


def freeze(folder):
    path = folder / "method_freeze.json"
    files = method_files()
    if path.exists():
        if read(path)["files_sha256"] != files:
            raise ValueError("Method changed since freezing. Use a new freeze destination.")
    else:
        folder.mkdir(exist_ok=True, parents=True)
        dump(path, {"frozen_at_utc": datetime.now(UTC).isoformat(), "files_sha256": files})
    print(f"Method freeze {digest(path)}")


def ensure_features(engine, texts, device):
    missing = sorted(
        {masked_sentence(s, quantities(s)) for s in texts} - engine.features["masked_bank"].keys()
    )
    if not missing:
        return
    from stage8_binding_features import frozen_tokens, load_frozen_text

    tokenizer, tower = load_frozen_text(device)
    engine.l2.project.to(device)
    engine.l2.local.to(device)
    with torch.inference_mode():
        for text in missing:
            vec, mask, offsets, lengths = frozen_tokens(tokenizer, tower, [text], device, limit=128)
            h = engine.l2.project(vec) * mask[..., None]
            h = h + engine.l2.local(h.transpose(1, 2)).transpose(1, 2)
            n = lengths[0]
            engine.features["masked_bank"][text] = (h[0, :n].half().cpu(), offsets[0, :n].tolist())
    engine.l2.cpu()


def choose_track(engine, method, sentence, phase, tracks, obs):
    program = engine.program(method, sentence, phase)
    predictions = []
    for track in tracks:
        raw = engine.read(
            method,
            sentence,
            track["class"],
            phase,
            obs["p_ready"],
            obs["p_support"],
            completed=obs["completed_classes"],
        )
        predictions.append((track, raw))
    # Current contact is an observation. At approach each model selects its own planned object.
    # Multiple unseen/indistinguishable instances are deliberately left unresolved.
    current = obs["contact_track"]
    visible = [
        (t, d) for t, d in predictions if t["class"] in program and t["class"] not in obs["completed_classes"]
    ]
    if current is not None:
        chosen = [(t, d) for t, d in predictions if t["id"] == current]
    elif len(visible) == 1:
        chosen = visible
    else:
        chosen = [(t, d) for t, d in visible if d.first_ref == t["class"]]
    return (chosen[0] if len(chosen) == 1 else (None, None)), program


def replay_owner(key, selection, obs, phase, method):
    """An isolated source-frame receipt, with the same archived route provider and Owner for both methods."""
    track, decision = selection
    if track is None:
        return {"arm": "no_unique_target", "accepted_condition_n": None, "intent": None, "route": None}
    now = obs["decision_ns"]
    captured = obs["source_ns"]
    attempt = Attempt(key, 0, key, 0, track["id"])
    owner = HandoverCoordinator(LoggedFeedback())
    owner.activate(attempt, None, now_ns=captured)
    source = Observation(attempt, 0, captured, tuple(obs["arm_deg"]))
    owner.observe(source, now)
    route = obs["routes"][track["id"]]
    arm = owner.offer(BrainChunk(ArmReply(attempt, 0, captured, "absolute", (tuple(route["arm_deg"]),))), now)
    stamp = SourceStamp(attempt, 0, captured, captured + owner.limits.command_ttl_ns, method)
    mode = "position_follow" if phase == "grasp" or decision.release_probability >= 0.5 else "force_feedback"
    packet = decision.to_portable(stamp, mode=mode)
    receipt = owner.offer_portable(packet, now)
    return {
        **arm,
        **receipt,
        "accepted_condition_n": owner.condition.target_force_N if owner.condition else None,
        "software_submitted": False,
        "route": route["id"],
        "route_arm_deg": route["arm_deg"],
        "packet": packet.to_payload(),
    }


def load_recordings(lookups):
    records = {}
    if not lookups:
        return records
    observed = pd.read_parquet(S7 / "conditions.parquet")
    index = read(ROOT / "outputs/model_development_20261126/teacher_pilot_index.json")["episodes"]
    roots = {ep["run_uid"]: (ROOT / ep["root"] / "data").resolve() for ep in index}
    for uid, path in lookups.items():
        if uid not in roots or not (ROOT / path).resolve().is_relative_to(roots[uid]):
            raise ValueError("Camera predictions and Teacher recording refer to different runs")
        source = observed[(observed.run_uid == uid) & (observed.split == "dev")].set_index("frame_index")
        raw = pd.read_parquet(
            ROOT / path,
            columns=[
                "frame_index",
                "observation.state",
                "action",
                "observation.tactile",
                "observation.force_target",
            ],
        ).set_index("frame_index")
        if not source.index.is_unique or not raw.index.is_unique or not raw.index.equals(source.index):
            raise ValueError(f"Archive frame identity mismatch: {uid}")
        records[uid] = source, raw
    return records


def materialize(spec, records):
    if spec["kind"] == "observed_tracks_replay":
        source = ROOT / spec["tracks_file"]
        if digest(source) != spec["tracks_sha256"]:
            raise ValueError("Shared observer log changed")
        row = read(source)[spec["observation_index"]]
        if not row["producer"] or row["input_kind"] not in {"detector_outputs", "named_human_oracle"}:
            raise ValueError("Declare the observer or privileged diagnostic supplying the candidates")
        obs = row["observation"]
        if any(k in obs for k in ("gold", "phase", "expected_slot", "target_N", "selected_object")):
            raise ValueError("Score keys are inadmissible observer inputs")
        if not obs["source_ns"] <= row["arrival_ns"] <= obs["decision_ns"]:
            raise ValueError("Observer output was unavailable at the decision")
        return {
            **obs,
            "observer": row["producer"],
            "observer_kind": row["input_kind"],
            "observer_arrival_ns": row["arrival_ns"],
        }, None
    if spec["kind"] == "single_camera_pair_replay":
        uid, frame = spec["run_uid"], spec["frame"]
        vision = records[uid][0].loc[frame]
        tick = records[uid][1].loc[frame]
        actual = {
            "teacher_force_pair_n": tick["observation.tactile"].tolist(),
            "teacher_effective_target_n": float(tick["observation.force_target"]),
            "run_uid": uid,
            "frame": frame,
        }
        ticks = int(vision.source_ns)
        track = {"id": "single", "class": vision.predicted_object}
        obs = {
            "source_ns": ticks,
            "decision_ns": ticks,
            "p_feedback": float(vision.p_feedback_intent),
            "p_ready": float(vision.p_grasp_observation_only),
            "p_support": float(vision.p_release_observation_only),
            "tracks": [track],
            "completed_classes": [],
            "contact_track": None,
            "arm_deg": tick["observation.state"][:6].tolist(),
            "routes": {"single": {"id": f"teacher/{uid}/{frame}", "arm_deg": tick["action"][:6].tolist()}},
        }
        return obs, actual
    if spec["kind"] != "declared_scene_fixture":
        raise ValueError(f"Unrecognized observation kind: {spec['kind']}")
    obs = dict(spec["observation"])
    # The sensor/observer changes become visible only upon their recorded arrival.
    if "phase_events" in obs:
        events = obs.pop("phase_events")
        arrivals = [e for e in events if e["source_ns"] <= e["arrival_ns"] <= obs["decision_ns"]]
        if any(e["arrival_ns"] < e["source_ns"] for e in events):
            raise ValueError("Phase event arrived before source")
        latest = max(arrivals, key=lambda e: e["source_ns"])
        obs["p_feedback"] = latest["p_feedback"]
        obs["phase_source_ns"] = latest["source_ns"]
        obs["phase_arrival_ns"] = latest["arrival_ns"]
    return obs, None


def predict(engine, item, obs, archive, threshold, method):
    if not 0 <= obs["source_ns"] <= obs["decision_ns"]:
        raise ValueError("Unexpected source clock")
    if not all(0 <= obs[k] <= 1 for k in ("p_ready", "p_support", "p_feedback")):
        raise ValueError("Unusable observer data")
    phase = "hold" if obs["p_feedback"] >= 0.5 else "grasp"
    tracks = obs["tracks"]
    if not tracks or len({t["id"] for t in tracks}) != len(tracks):
        raise ValueError("Missing or duplicate track identity")
    base = (GUARDED_METHODS if method in GUARDED_METHODS else METHODS)[method]
    chosen, program = choose_track(engine, base, item["instruction"], phase, tracks, obs)
    track, d = chosen
    original = d
    if d is not None and method in GUARDED_METHODS:
        d = constrain_stage(d, explicit_stage_slots(item["instruction"], VOCAB, track["class"]))
    receipt = replay_owner(item["id"], (track, d), obs, phase, method)
    kind = obs.get("observer_kind", item["kind"])
    return {
        "id": item["id"],
        "pair": item["pair"],
        "attempt_id": item["attempt_id"],
        "method": method,
        "kind": kind,
        "instruction": item["instruction"],
        "observation": obs,
        "shared_input_sha256": fingerprint([item["instruction"], obs]),
        "phase": phase,
        "track": track,
        "slot": d.selected_span if d else None,
        "active_n": d.active_force_N if d else None,
        "grasp": bool(d and d.grasp_probability >= threshold),
        "release": bool(d and d.release_probability >= threshold),
        "raw": asdict(d) if d else None,
        **({"frozen_raw": asdict(original) if original else None} if method in GUARDED_METHODS else {}),
        "candidate_program": program,
        "software_owner": receipt,
        "physical_owner_effective_n": None,
        "measured_force_n": None,
        "holding_outcome": None,
        "physical_control_pass": None,
        "complete_task_pass": None,
        "source_teacher_only": archive,
    }


def grade(gold, rows):
    if len({(r["id"], r["method"]) for r in rows}) != len(rows) or set(gold) != {r["id"] for r in rows}:
        raise ValueError("Each prediction must have exactly one independent reference key")
    counts, groups = defaultdict(Counter), defaultdict(list)
    for r in rows:
        g = gold[r["id"]]
        phase_ok = r["phase"] == g["phase"]
        obj_ok = (
            r["track"] is not None and r["track"]["id"] == g["track"] and r["track"]["class"] == g["object"]
        )
        slot = r["slot"]
        expected_slot = g["slot"]
        absent = expected_slot is None
        if absent:
            slot_ok = slot is None and r["active_n"] is None
        else:
            slot_ok = slot is not None and all(
                slot[k] == expected_slot[k] for k in ("start", "number_end", "end", "unit", "newtons")
            )
        permit_ok = r["grasp"] == g["grasp"] and r["release"] == g["release"]
        active_ok = r["active_n"] == (None if absent else float(expected_slot["newtons"]))
        r["score_key"] = g
        r["semantic_correct"] = obj_ok and phase_ok and slot_ok and active_ok and permit_ok
        r["components"] = {
            "object": obj_ok,
            "phase": phase_ok,
            "source_slot": slot_ok,
            "active_target": active_ok,
            "permissions": permit_ok,
        }
        counter = counts[(r["method"], r["kind"])]
        counter["events"] += 1
        counter["expected_empty"] += int(absent)
        counter["correct_empty"] += int(absent and slot_ok)
        counter["positive_source_queries"] += int(not absent)
        counter["correct_object_and_positive_slot"] += int(not absent and slot_ok and obj_ok)
        for channel in ("grasp", "release"):
            counter[f"{channel}_positive"] += int(g[channel])
            counter[f"{channel}_positive_granted"] += int(g[channel] and r[channel])
            counter[f"{channel}_negative"] += int(not g[channel])
            counter[f"{channel}_false_grants"] += int(not g[channel] and r[channel])
        counter["semantic_correct"] += int(r["semantic_correct"])
        groups[(r["method"], r["kind"], r["attempt_id"])].append(r["semantic_correct"])
    for (method, kind, _), values in groups.items():
        counts[(method, kind)]["complete_semantic_cases"] += int(all(values))
        counts[(method, kind)]["semantic_cases"] += 1
    return {f"{method}/{kind}": dict(c) for (method, kind), c in sorted(counts.items())}


def join_physical(path, key_path, score_path, out):
    from first_round_semantic_join import join

    result = join(path, read(key_path), read(score_path), grade, METHODS)
    result["input_sha256"] = [digest(p) for p in (path, key_path, score_path)]
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "joined_physical.json", result)


def check_execution(args):
    """Contrast the event-only drill with condition refresh and a real-time operator cancellation fixture."""
    from first_round_semantic_replay import continuous_replay

    public = read(args.public)
    spec = public["continuous_replay"]
    engine = Comparators(OUT)
    ensure_features(engine, [spec["instruction"]], args.device)
    records = load_recordings(public["archive"])
    # Keep the original L2 alongside the same weights with the explicitly attributed clause constraint.
    guarded = GUARDED_METHODS
    cases = [
        ("edges", METHODS, {"delivery": "phase_edges_only"}),
        ("retransmit", METHODS, {"delivery": "repeat_old_packet"}),
        ("refresh", {**METHODS, **guarded}, {"delivery": "fresh_hold_observations"}),
        ("full_rate_permissions", METHODS, {"delivery": "every_observation"}),
        ("cancel", guarded, {"delivery": "fresh_hold_observations", "operator_cancel_frame": 401}),
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    trace = []
    for name, methods, changes in cases:
        report = continuous_replay(
            engine, methods, {**spec, **changes}, records, ROOT, public["archive"], guarded_methods=guarded
        )
        dump(args.out / f"{name}.json", report)
        summary[name] = {}
        for method, result in report["methods"].items():
            rows = result["rows"]
            for row in rows:
                raw, selected = row["frozen_raw_readout"], row["raw_readout"]
                original_slot = raw.get("selected_span") or {}
                output_slot = selected.get("selected_span") or {}
                sent = row.get("outgoing_packet") or {}
                trace.append(
                    {
                        "case": name,
                        "method": method,
                        "frame": row["frame"],
                        "source_ns": row["source_ns"],
                        "observer_p_feedback": row["p_feedback_observed"],
                        "observer_phase": row["semantic_phase"],
                        "head_phase_input": raw["subtask"],
                        "frozen_slot": original_slot.get("raw"),
                        "frozen_slot_start": original_slot.get("start"),
                        "frozen_target_n": raw["active_force_N"],
                        "decoded_slot": output_slot.get("raw"),
                        "decoded_slot_start": output_slot.get("start"),
                        "sent_intent": sent.get("intent"),
                        "sent_target_n": (sent.get("condition") or {}).get("target_force_N"),
                        "owner_revision": row["revision"],
                        "revision_status": row["receipt"].get("revision"),
                        "message_status": (row["receipt"].get("semantic") or {}).get("intent"),
                        "accepted_condition_expires_ns": row["last_accepted_condition_expires_ns"],
                        "owner_phase_after_tick": row["owner_phase"],
                        "actuator_source": row["tick"]["source"],
                        "submitted": row["tick"]["submitted"],
                        "feedback_used_n": row["consumed_feedback_target_n"],
                        "reason": row["tick"]["reason"],
                    }
                )
            submitted = Counter(
                r["consumed_feedback_target_n"] for r in rows if r["consumed_feedback_target_n"] is not None
            )
            tail = rows[-1]
            summary[name][method] = {
                "feedback_targets_n_and_ticks": dict(submitted),
                "last_frame": tail["frame"],
                "fault": result["fault"],
                "memory_submissions": result["memory_submissions"],
                "last_accepted_source_ns": tail["last_accepted_condition_source_ns"],
                "last_accepted_deadline_ns": tail["last_accepted_condition_expires_ns"],
                "final_tick_ns": tail["source_ns"],
                "revisions": [
                    (r["frame"], r["revision"], r["receipt"]["revision"])
                    for r in rows
                    if "revision" in r["receipt"]
                ],
            }
    dump(args.out / "execution_summary.json", summary)
    with (args.out / "frame_chain.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trace[0]))
        writer.writeheader()
        writer.writerows(trace)
    print(json.dumps(summary, indent=2))


def run(args):
    public = read(args.public)
    if not public["cases"] or public["scope"] not in {"development_only", "independent_after_freeze"}:
        raise ValueError("Declare development or independently authored post-freeze questions")
    if public["scope"] == "independent_after_freeze":
        declaration = public["author_declaration"]
        seal = read(args.freeze_file)
        if (
            not declaration["author_id"]
            or declaration["did_not_develop_methods"] is not True
            or public["method_freeze_sha256"] != digest(args.freeze_file)
            or seal["files_sha256"] != method_files()
            or datetime.fromisoformat(declaration["authored_at_utc"])
            <= datetime.fromisoformat(seal["frozen_at_utc"])
        ):
            raise ValueError("Question provenance or frozen method mismatch")
    engine = Comparators(OUT)
    protocol = read(OUT / "protocol.json")
    if digest(OUT / "l2_span_binding.safetensors") != read(OUT / "training.json")["weight_sha256"]:
        raise ValueError("Archived pointer differs from the trained head")
    ensure_features(engine, {r["instruction"] for r in public["cases"]}, args.device)
    records = load_recordings(public["archive"])
    rows = []
    methods = {**METHODS, **GUARDED_METHODS} if args.include_stage_guard else METHODS
    for item in public["cases"]:
        obs, archive = materialize(item, records)
        for method in methods:
            rows.append(predict(engine, item, obs, archive, protocol["permission_gate"], method))
    summary = grade(read(args.key), rows)
    args.out.mkdir(parents=True, exist_ok=True)
    dump(args.out / "decisions.json", rows)
    transition = public.get("continuous_replay")
    if transition:
        from first_round_semantic_replay import continuous_replay

        ensure_features(engine, [transition["instruction"]], args.device)
        stateful = continuous_replay(
            engine, methods, transition, records, ROOT, public["archive"], guarded_methods=GUARDED_METHODS
        )
        dump(args.out / "continuous_owner.json", stateful)
    paths = [
        Path(__file__),
        args.public,
        args.key,
        OUT / "l2_span_binding.safetensors",
        OUT / "features.pt",
        OUT / "features.json",
        OUT / "protocol.json",
        S7 / "conditions.parquet",
        Path(__file__).with_name("stage8_binding_score.py"),
        Path(__file__).with_name("stage8_binding_cases.py"),
        ROOT / "src/lerobot/policies/pi0/stage8_binding.py",
        ROOT / "examples/force_teacher/stage8/handover.py",
        *(ROOT / p for p in public["archive"].values()),
    ]
    if transition:
        paths.extend(
            [Path(__file__).with_name("first_round_semantic_replay.py"), ROOT / stateful["sensor_path"]]
        )
    receipt = {
        "schema": "b601.first_round_semantics/1",
        "question_scope": public["scope"],
        "author_declaration": public.get("author_declaration"),
        "public_cases": len(public["cases"]),
        "predictions": len(rows),
        "physical_attempts": 0,
        "model_generated_six_axes": False,
        "physical_control_pass": None,
        "complete_task_pass": None,
        "summary": summary,
        "files_sha256": {
            str(p.resolve().relative_to(ROOT) if p.resolve().is_relative_to(ROOT) else p.resolve()): digest(p)
            for p in paths
        },
        "decisions_sha256": digest(args.out / "decisions.json"),
        "continuous_owner_sha256": digest(args.out / "continuous_owner.json") if transition else None,
    }
    dump(args.out / "check.json", receipt)
    print(json.dumps(receipt["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--freeze", action="store_true", help="Fingerprint the two methods before external question writing"
    )
    parser.add_argument(
        "--freeze-file", type=Path, default=EXECUTION / "development_check/method_freeze.json"
    )
    action.add_argument("--check", action="store_true", help="Run both frozen comparators without hardware")
    action.add_argument(
        "--execution-check",
        action="store_true",
        help="Check condition delivery and revisions on recorded inputs",
    )
    action.add_argument(
        "--join-executed", type=Path, help="Read an actual, same-grasp B601 language execution ledger"
    )
    parser.add_argument(
        "--physical-scores", type=Path, help="pilot_scores.json for the corresponding independent grasps"
    )
    parser.add_argument("--public", type=Path, default=PACK / "development.json")
    parser.add_argument(
        "--include-stage-guard",
        action="store_true",
        help="Also evaluate the named explicit-clause restriction on both base methods",
    )
    parser.add_argument("--key", type=Path, default=PACK / "score_keys.json")
    parser.add_argument(
        "--out", type=Path, help="Write current results outside the archived first-round packet"
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cpu", help="Frozen text tower for uncached sentences"
    )
    torch.set_num_threads(2)
    args = parser.parse_args()
    if args.out is None:
        args.out = EXECUTION / ("lifecycle" if args.execution_check else "development_check")
    if args.freeze:
        freeze(args.out)
    elif args.join_executed:
        if args.physical_scores is None:
            parser.error("--join-executed needs --physical-scores")
        join_physical(args.join_executed, args.key, args.physical_scores, args.out)
    elif args.execution_check:
        check_execution(args)
    else:
        run(args)
