"""Single-grasp handoff on fixed B601 measurements. No transport or device objects."""

import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]
PREVIOUS = RUNS / "b601-execution-replay-20261201"
TIMED = RUNS / "pi0-b601-history-concat-20261201" / "timed_mode_freshness.json"
MODES = RUNS / "pi0-b601-release-sampling-20261201"
REPO = Path(os.environ.get("B601_REPO", Path.home() / "Desktop" / "lerobot-force-vla"))
sys.path[:0] = [str(PREVIOUS), str(Path(REPO) / "src")]

from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.types import (
    ControlPhase,
    PolicyGripperIntent,
    TeacherProposal,
    contact_feedback_stage,
)
from lerobot.force_student.causal import CONTRACT, PREDECISION_FIELDS, OwnerObservationContext
from lerobot.force_student.inference import load_inference
from replay_execution import held_annotations, inputs_from_row, load_recording, replay_teacher
from score_joint_queue import simulate

SHA = "1a3fcc2e3de085c84886f5a4137a2a026814e8dcbb5c737cbedc4cf61646249d"
FOLLOW, HOLD, EXIT = ControlPhase.FOLLOW, ControlPhase.FORCE_TRACK, ControlPhase.FOLLOW_WAIT_CLEAR


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Request:
    grasp: str
    epoch: int
    origin: int
    slot: int
    source_ns: int
    hold: bool


class Inbox:
    """Same-grasp admission, once per ordered source/offset, preserving observation age."""

    def __init__(self, grasp, epoch):
        self.grasp, self.epoch = grasp, epoch
        self.last = None

    def admit(self, req, now, ttl):
        if (req.grasp, req.epoch) != (self.grasp, self.epoch):
            return "wrong_grasp_or_epoch"
        key = (req.origin, req.slot)
        if self.last == key:
            return "duplicate"
        if self.last is not None and key < self.last:
            return "out_of_order"
        if now < req.source_ns:
            return "future"
        if ttl is not None and now - req.source_ns > ttl:
            return "expired"
        self.last = key
        return "new"


def choose_phase(before, contact, mode, armed, local_entry):
    if before == FOLLOW and contact and (local_entry or mode is True):
        return HOLD
    if before == HOLD and armed and mode is False:
        return EXIT
    return before


def force_pos_wire(q, measured, profile):
    """Use the recording's FORCE_POS limits and radian float32 representation."""
    assert profile["mode"] == "force_pos"
    lo = max(profile["minimum_deg"], measured - profile["max_relative_deg"])
    hi = min(profile["maximum_deg"], measured + profile["max_relative_deg"])
    value = np.float32(math.radians(min(hi, max(lo, q))))
    if math.degrees(value) < lo:
        value = np.nextafter(value, np.float32(np.inf))
    elif math.degrees(value) > hi:
        value = np.nextafter(value, np.float32(-np.inf))
    return math.degrees(value)


def csvout(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def owner_context(meta, c, model):
    cfg = meta["provenance"]["run_config"]
    coord = cfg["b601"]["operator_teleoperation"]["calibration_sha256"]
    model.bind_context(OwnerObservationContext(c["run_uid"], coord, round(cfg["safety"]["max_dt_s"] * 1e9)))
    return SimpleNamespace(
        mode="TEACHER",  # Owner's historical name for hybrid mode, separate from student_mode.
        student_mode="student",
        epoch=c["epoch"],
        controller=SimpleNamespace(config=TeacherConfig(**cfg["teacher"]), close_sign=cfg["close_sign"]),
        safety=SafetySupervisor(SafetyConfig(**cfg["safety"]), cfg["close_sign"]),
        config=SimpleNamespace(**cfg["runtime"]),
    )


def candidate(meta, controls, ann, goals, modes, source, entry, schedule, strict, model):
    cfg = meta["provenance"]["run_config"]
    profile = next(p for p in cfg["b601"]["control"]["profiles"] if p["name"] == "gripper")
    owner = owner_context(meta, controls[0], model)
    ttl = round(owner.config.command_ttl_ms * 1e6)
    assert ttl == 200_000_000
    grip_cfg, sign = owner.controller.config, owner.controller.close_sign
    inbox = Inbox(ann["episode_uid"], owner.epoch)
    phase, armed, fault, last_raw = FOLLOW, False, None, None
    rows = []
    lo, hi, stable, teacher_open = (
        int(ann[k]) for k in ("air_start", "air_stop_exclusive", "stable_start", "teacher_effective_open")
    )
    contact0, exited = None, None
    # Only the initial condition is inherited. Later calls use the candidate's own software target.
    prev = controls[0]["q_prev_sent_deg"]
    for t, c in enumerate(controls):
        g = float(goals[t, 6])
        arm_origin = int(source[t])
        mode_origin = t if schedule == "new_observation" else arm_origin
        offset = t - mode_origin
        prob = float(modes[mode_origin, offset])
        assert np.isfinite(prob) and 0 <= prob <= 1
        req = Request(
            ann["episode_uid"],
            c["epoch"],
            mode_origin,
            offset,
            controls[mode_origin]["decision_anchor_ns"],
            prob >= 0.5,
        )
        # The captured send-start provides an optimistic local pre-submit proxy, not server arrival.
        send_ns = c["send_start_ns"]
        arm_age = send_ns - controls[arm_origin]["decision_anchor_ns"]
        mode_age = send_ns - req.source_ns
        assert 0 <= arm_age and 0 <= mode_age
        mode_receipt = inbox.admit(req, send_ns, ttl if strict else None)
        contact = c["force_mean_N"] >= grip_cfg.contact_force_threshold_N
        if contact and contact0 is None:
            contact0 = t
        if strict and fault is None and arm_age > ttl:
            fault = f"arm_intent_expired@{t}"
        valid = fault is None
        mode = req.hold if mode_receipt == "new" and valid else None
        before = phase
        selected = choose_phase(before, contact, mode, armed, entry == "local_contact") if valid else before
        # Post-exit observations belong to the same single-grasp trial. A later HOLD cannot undo its first release.
        source_name, step, wire, unrestricted, count, window_hash = "none", None, None, None, None, None
        safety_clip = ""
        prev_in = prev
        if valid:
            inp = replace(
                inputs_from_row(c),
                q_prev_sent_deg=prev,
                leader_gripper_deg=None,
                leader_raw_gripper_deg=None,
                leader_sequence=None,
                leader_captured_ns=None,
                policy_intent=PolicyGripperIntent(g, t, controls[arm_origin]["decision_anchor_ns"]),
            )
            stage = contact_feedback_stage(before, selected)
            transition = None if before == selected else f"{before}->{selected}"
            force_reset = -max(0.0, sign * (prev - inp.q_measured_deg)) if stage == "reset" else 0.0
            row = {k: c.get(k) for k in PREDECISION_FIELDS}
            row.update(
                q_prev_sent_deg=prev,
                phase_before=str(before),
                transition=transition,
                feedback_stage=str(stage),
                delta_contact_deg=force_reset,
                contact_alignment_before=False,
                student_contact_reset=False,
                student_mode_before="student",
                student_mode="student",
                gripper_action_source="student"
                if stage == "force_feedback"
                else ("transition" if stage == "reset" else "policy"),
            )
            owner.epoch, owner.event, owner.last_tick_start = c["epoch"], c["event"], c["tick_start_ns"]
            obs = model.observe(row, owner=owner)
            count, window_hash = obs["count"], obs["window_sha256"]
            if stage == "reset":
                step, source_name = force_reset, "local_reset"
            elif stage == "force_feedback":
                suggestion = model.predict(row)
                step, source_name = sign * (suggestion["candidate_deg"] - prev), "frozen_GRU"
            else:
                limit = grip_cfg.gripper_follow_speed_deg_s * inp.dt_control_s
                step, source_name = float(np.clip(sign * (g - prev), -limit, limit)), "brain_follow"
            unrestricted = prev + sign * step
            proposal = TeacherProposal(
                revision=0,
                phase=before,
                next_phase=selected,
                inputs=inp,
                command_enabled=True,
                target_N=grip_cfg.force_target_N,
                target_version=0,
                error_N=grip_cfg.force_target_N - inp.force.mean_N,
                delta_i_deg=0,
                delta_p_deg=0,
                delta_raw_deg=step,
                u_raw_deg_s=step / inp.dt_control_s,
                q_candidate_deg=unrestricted,
                delta_student_deg=step if source_name == "frozen_GRU" else 0,
                delta_contact_deg=force_reset,
                feedback_stage=stage,
                teacher_feedback_active=False,
            )
            decision = owner.safety.apply(inp, proposal)
            reject = owner.safety.check_inputs(inp, now_ns=send_ns)
            if decision.fault_reason or reject is not None:
                fault = f"{decision.fault_reason or reject.fault_reason}@{t}"
                model.finish({**row, "phase": "FAULT", "send_status": "not_sent"})
            else:
                safety_clip = "|".join(decision.clip_flags)
                wire = force_pos_wire(decision.q_after_safety_deg, inp.q_measured_deg, profile)
                owner.safety.commit(prev, wire, inp.dt_control_s, True)
                model.finish({**row, "phase": str(selected), "send_status": "submitted"})
                prev, phase = wire, selected
                if phase == HOLD and mode is True:
                    armed = True
                if before == HOLD and phase == EXIT:
                    exited = t
        raw_edge = last_raw is True and not req.hold
        last_raw = req.hold
        early_follow = contact0 is not None and t < stable and not req.hold
        disposition = ""
        if early_follow or raw_edge:
            if fault:
                disposition = "no_hypothetical_send:" + fault
            elif mode_receipt != "new":
                disposition = mode_receipt
            elif before == FOLLOW:
                disposition = "waiting_for_hold"
            elif before == EXIT:
                disposition = "after_first_exit"
            elif not armed:
                disposition = "no_hold_for_this_grasp"
            else:
                disposition = "accepted_exit" if exited == t else "unarmed_follow"
        rows.append(
            dict(
                run=ann["run"],
                entry=entry,
                mode_schedule=schedule,
                ttl="enforced" if strict else "ideal",
                frame=t,
                tick=c["tick_id"],
                epoch=c["epoch"],
                grasp=ann["episode_uid"],
                record_anchor_ns=c["decision_anchor_ns"],
                record_send_proxy_ns=send_ns,
                arm_origin=arm_origin,
                arm_slot=t - arm_origin,
                arm_age_ms=arm_age / 1e6,
                mode_origin=mode_origin,
                mode_slot=offset,
                mode_source_ns=req.source_ns,
                mode_age_ms=mode_age / 1e6,
                p_hold=prob,
                requested_hold=req.hold,
                mode_receipt=mode_receipt,
                early_follow_level=early_follow,
                raw_hold_to_follow_edge=raw_edge,
                disposition=disposition,
                contact=contact,
                force_N=c["force_mean_N"],
                measured_gripper=c["q_measured_deg"],
                recorded_teacher_phase=c["phase_after"],
                recorded_teacher_gripper=c["q_sent_deg"],
                in_confirmed_air=lo <= t < hi,
                visually_stable=t >= stable,
                after_recorded_open=t >= teacher_open,
                before=str(before) if valid else "FAULT",
                after=str(phase) if fault is None else "FAULT",
                action_source=source_name,
                arm_forwarded=wire is not None,
                arm_targets_deg=json.dumps(goals[t, :6].tolist()) if wire is not None else "",
                neural_q7=g,
                previous_own_q=prev_in,
                raw_candidate_q=unrestricted,
                wire_q=wire,
                delta_close_deg=None if wire is None else sign * (wire - prev_in),
                clip_flags=safety_clip,
                history_count=count,
                history_sha256=window_hash,
                fault=fault or "",
            )
        )
    return rows


def summarize(rows, ann):
    def first(pred):
        return next((r["frame"] for r in rows if pred(r)), None)

    def ms(a, b):
        if None in (a, b):
            return None
        return round((rows[b]["record_anchor_ns"] - rows[a]["record_anchor_ns"]) / 1e6, 3)

    lo, hi, stable, teacher_open = (
        int(ann[k]) for k in ("air_start", "air_stop_exclusive", "stable_start", "teacher_effective_open")
    )
    contact = first(lambda r: r["contact"])
    reset = first(lambda r: r["action_source"] == "local_reset" and r["arm_forwarded"])
    leave = first(lambda r: r["before"] == HOLD and r["after"] == EXIT)
    opened = first(
        lambda r: (
            leave is not None
            and r["frame"] >= leave
            and r["delta_close_deg"] is not None
            and r["delta_close_deg"] < 0
        )
    )
    fault_at = first(lambda r: bool(r["fault"]))
    observed_stop = len(rows) if fault_at is None else fault_at
    wait = rows[contact : reset if reset is not None else observed_stop]
    wait_q = [r["delta_close_deg"] for r in wait if r["delta_close_deg"] is not None]
    requested_wait = [r["neural_q7"] for r in wait]
    before_stable = rows[contact:stable]
    forced = [r for r in rows if r["fault"]]
    past_hold = first(
        lambda r: (
            leave is not None
            and r["frame"] >= leave
            and r["wire_q"] is not None
            and rows[leave]["previous_own_q"] > r["wire_q"]
        )
    )
    return dict(
        contact=contact,
        reset=reset,
        first_GRU=first(lambda r: r["action_source"] == "frozen_GRU" and r["arm_forwarded"]),
        first_reported_hold=first(lambda r: r["requested_hold"]),
        wait_frames=None if reset is None else reset - contact,
        wait_ms=ms(contact, reset),
        observed_wait_submissions=len(wait_q),
        observed_wait_until_fault_ms=ms(contact, fault_at)
        if contact <= observed_stop and reset is None
        else None,
        wait_open_sum_deg=round(-sum(min(0, v) for v in wait_q), 6),
        wait_close_sum_deg=round(sum(max(0, v) for v in wait_q), 6),
        wait_max_open_step_deg=round(-min([0, *wait_q]), 6),
        wait_max_close_step_deg=round(max([0, *wait_q]), 6),
        wait_raw_target_range_deg=[min(requested_wait), max(requested_wait)] if requested_wait else [],
        wait_force_range_N=[min(r["force_N"] for r in wait), max(r["force_N"] for r in wait)] if wait else [],
        exit=leave,
        first_open=opened,
        open_first_step_deg=None if opened is None else round(-rows[opened]["delta_close_deg"], 6),
        first_open_beyond_last_hold=past_hold,
        beyond_last_hold_minus_recorded_open_ms=ms(teacher_open, past_hold),
        exit_delta_close_deg=None if leave is None else round(rows[leave]["delta_close_deg"], 6),
        exit_target_gap_close_deg=None
        if leave is None
        else round(rows[leave]["neural_q7"] - rows[leave]["previous_own_q"], 6),
        exit_minus_stable_ms=ms(stable, leave),
        exit_minus_recorded_open_ms=ms(teacher_open, leave),
        exit_recorded_force_N=None if leave is None else rows[leave]["force_N"],
        first_open_minus_stable_ms=ms(stable, opened),
        first_open_minus_recorded_open_ms=ms(teacher_open, opened),
        first_open_recorded_force_N=None if opened is None else rows[opened]["force_N"],
        positive_open_before_recorded_exit=opened is not None and stable <= opened < teacher_open,
        air_hold_frames=sum(r["after"] == HOLD for r in rows[lo:hi]),
        air_frames=hi - lo,
        early_follow_levels=sum(r["early_follow_level"] for r in before_stable),
        early_follow_edges=[r["frame"] for r in before_stable if r["raw_hold_to_follow_edge"]],
        early_follow_dispositions=dict(
            Counter(r["disposition"] for r in before_stable if r["early_follow_level"])
        ),
        fault=forced[0]["fault"] if forced else None,
        usable_gripper_and_arm_frames=sum(r["arm_forwarded"] for r in rows),
        individual_arm_slots_within_200ms=sum(r["arm_age_ms"] <= 200 for r in rows),
        individual_mode_slots_within_200ms=sum(r["mode_age_ms"] <= 200 for r in rows),
        independent_mode_and_arm_slots_within_200ms=sum(
            max(r["arm_age_ms"], r["mode_age_ms"]) <= 200 for r in rows
        ),
        owner_safety_clipped_frames=sum(bool(r["clip_flags"]) for r in rows),
        student_applied_frames=sum(r["arm_forwarded"] and r["action_source"] == "frozen_GRU" for r in rows),
    )


def run():
    torch.set_num_threads(1)
    ck = Path(REPO) / "models/force_student/force_feedback_20261117/force.pt"
    model = load_inference(ck, history_contract=CONTRACT)
    assert model.identity["sha256"] == SHA
    timed = json.loads(TIMED.read_text())
    data = {
        "checkpoint_sha256": SHA,
        "timed_file_sha256": digest(TIMED),
        "archived_server_timing_current_A": timed["summary"]["A"],
        "episodes": {},
    }
    full = []
    archived_gate = json.loads((PREVIOUS / "joint_gate_scores.json").read_text())
    for ann in held_annotations():
        uid = ann["run"]
        meta, frames, controls = load_recording(ann)
        sig = json.loads((PREVIOUS / f"joint_{uid}.json").read_text())["models"]["current"]["signature"]
        assert sig == timed["signatures"]["A"]
        baseline_rows, baseline = replay_teacher(ann, meta, frames, controls)
        ppath = MODES / f"mode_{uid}.npz"
        qpath = PREVIOUS / f"joint_{uid}.npz"
        with np.load(ppath) as z:
            assert str(z["signature"]).split("/")[1] == sig
            modes = z["probabilities"][1]
            np.testing.assert_array_equal(z["truth"], [r["recorded_phase"] == HOLD for r in baseline_rows])
        with np.load(qpath) as z:
            assert str(z["run_uid"]) == ann["run_uid"]
            goals, source = z["current"], z["source_frame"]
            assert z["joint_names"][-1] == "gripper.pos"
        assert modes.shape == (len(frames), 50) and goals.shape == (len(frames), 7)
        np.testing.assert_array_equal(source, np.arange(len(frames)) // 50 * 50)
        assert np.isfinite(goals).all()
        angles, _ = simulate(ann, meta, controls, goals)
        old = archived_gate["episodes"][uid]["arms"]["current"]
        assert angles == old
        assert baseline["teacher_target_max_error_deg"] == 0
        profile = next(
            p
            for p in meta["provenance"]["run_config"]["b601"]["control"]["profiles"]
            if p["name"] == "gripper"
        )
        wire_error = max(
            abs(force_pos_wire(c["q_after_safety_deg"], c["q_measured_deg"], profile) - c["q_sent_deg"])
            for c in controls
        )
        assert wire_error < 1e-10
        recorded_root = RUNS.parent / "data" / "b601_demos" / ann["root"]
        episode_dir = recorded_root / "teacher" / ann["episode_uid"]
        item = {
            "run_uid": ann["run_uid"],
            "frames": len(frames),
            "arm_signature": sig,
            "annotation": ann,
            "recorded_teacher": baseline,
            "wire_reconstruction_max_error_deg": wire_error,
            "old_angle_gate_entries": angles["hold_entries"],
            "old_angle_gate_exits": angles["hold_exits"],
            "mode_sha256": digest(ppath),
            "joint_sha256": digest(qpath),
            "control_sha256": digest(episode_dir / "control.jsonl"),
            "frames_sha256": digest(episode_dir / "frames.jsonl"),
            "episode_metadata_sha256": digest(
                recorded_root / "meta" / "teacher_episodes" / f"{ann['episode_uid']}.json"
            ),
            "variants": {},
        }
        for entry in ("jointly_requested", "local_contact"):
            for schedule in ("new_observation", "queued_50"):
                for strict in (False, True):
                    rows = candidate(
                        meta, controls, ann, goals, modes, source, entry, schedule, strict, model
                    )
                    item["variants"][f"{entry}/{schedule}/" + ("ttl200" if strict else "ideal")] = summarize(
                        rows, ann
                    )
                    full.extend(rows)
        data["episodes"][uid] = item
    csvout("frames.csv", full)
    csvout("mode_events.csv", [r for r in full if r["raw_hold_to_follow_edge"] or r["early_follow_level"]])
    (HERE / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    run()
