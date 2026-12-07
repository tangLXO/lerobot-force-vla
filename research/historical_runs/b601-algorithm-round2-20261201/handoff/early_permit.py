"""Test same-grasp prior authorization on frozen recordings without running any robot or server."""

import csv
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1]
ROUND1 = RUNS / "b601-offline-batch1-20261201" / "handoff"
sys.path.insert(0, str(ROUND1))
import replay as base

TTL_NS = 200_000_000
ENTRY_RULE = base.choose_phase
THRESHOLD = 0.5


@dataclass(frozen=True)
class Permission:
    grasp: str
    epoch: int
    sequence: int
    observed_ns: int
    grant: bool
    offset: int = 0


class Lease:
    """One pending grant. Negative evidence in the proxy rule revokes a pending grant."""

    def __init__(self, grasp, epoch):
        self.grasp, self.epoch = grasp, epoch
        self.last_seq = -1
        self.pending = None
        self.received_ns = None
        self.consumed = False

    def accept(self, packet, now):
        if (packet.grasp, packet.epoch) != (self.grasp, self.epoch):
            return "wrong_identity"
        if packet.sequence <= self.last_seq:
            return "duplicate_or_old"
        if now < packet.observed_ns:
            return "future"
        if now - packet.observed_ns > TTL_NS:
            return "stale"
        if self.consumed:
            return "grasp_already_admitted"
        self.last_seq = packet.sequence
        self.pending = packet if packet.grant else None
        self.received_ns = now
        return "grant" if packet.grant else "cancel"

    def at_contact(self, now):
        return (
            self.pending is not None and not self.consumed and 0 <= now - self.pending.observed_ns <= TTL_NS
        )

    def consume(self):
        self.consumed = True
        self.pending = None


def offset_for(scores, method):
    candidates = np.flatnonzero(scores[: 1 if method == "now" else len(scores)] >= THRESHOLD)
    return int(candidates[0]) if len(candidates) else None


class Router:
    """Use actual current A score matrices. The explicit oracle is a separate synthetic input."""

    def __init__(self, controls, annotation, scores, method, schedule, late, oracle):
        self.controls = controls
        self.lease = Lease(annotation["episode_uid"], controls[0]["epoch"])
        self.scores = scores
        self.method, self.schedule, self.late = method, schedule, late
        self.oracle = oracle
        self.i = 0
        self.first_contact = None
        self.log = []

    def route(self, phase, contact, received_mode, armed, _local):
        t = self.i
        self.i += 1
        row = self.controls[t]
        if contact and self.first_contact is None:
            self.first_contact = t
        now = row["send_start_ns"]
        msg = None
        if self.method == "oracle":
            msg = self.oracle.get(t)
        elif self.first_contact is None and (self.schedule == "new_observation" or t % 50 == 0):
            lead = offset_for(self.scores[t], self.method)
            msg = Permission(
                self.lease.grasp,
                row["epoch"],
                t,
                row["decision_anchor_ns"],
                lead is not None,
                0 if lead is None else lead,
            )
        status = "no_packet" if msg is None else self.lease.accept(msg, now)
        pending = self.lease.pending
        live = self.lease.at_contact(now)
        reason = ""
        if phase == base.FOLLOW:
            after = phase
            contact_stamp = (
                None
                if self.first_contact is None
                else self.controls[self.first_contact]["decision_anchor_ns"]
            )
            if (
                contact
                and live
                and pending.observed_ns < contact_stamp
                and self.lease.received_ns < contact_stamp
            ):
                after, reason = base.HOLD, "prior_permit_plus_contact"
            elif contact and self.late and received_mode is True:
                after, reason = base.HOLD, "late_current_hold_plus_contact"
            if after == base.HOLD:
                self.lease.consume()
        else:
            # The independent release lane still requires a post-contact HOLD, then a new FOLLOW.
            after = ENTRY_RULE(phase, contact, received_mode, armed, False)
            if phase == base.HOLD and after == base.EXIT:
                reason = "new_follow_after_hold"
        self.log.append(
            dict(
                frame=t,
                packet=status,
                source=None if msg is None else msg.sequence,
                proxy_offset=None if msg is None else msg.offset,
                pending_source=None if pending is None else pending.sequence,
                pending_age_ms=None if pending is None else (now - pending.observed_ns) / 1e6,
                live=live,
                contact=contact,
                reason=reason,
            )
        )
        return after


def synthetic_permissions(name, controls, ann, contact):
    """Only test controls use the scoring annotation to place the event before contact."""
    t = contact - 1
    p = Permission(ann["episode_uid"], controls[t]["epoch"], t, controls[t]["decision_anchor_ns"], True)
    if name == "oracle":
        return {t: p}
    if name == "revoked":
        return {
            t - 1: replace(p, sequence=t - 1, observed_ns=controls[t - 1]["decision_anchor_ns"]),
            t: replace(p, grant=False),
        }
    if name == "expired":
        return {t: replace(p, observed_ns=controls[t]["decision_anchor_ns"] - TTL_NS - 1)}
    if name == "early_expired":
        origin = contact - 15
        return {origin: replace(p, sequence=origin, observed_ns=controls[origin]["decision_anchor_ns"])}
    if name == "delivered_after_contact":
        return {contact: p}
    if name == "replay_after_cancel":
        orig = contact - 3
        earlier = replace(p, sequence=orig, observed_ns=controls[orig]["decision_anchor_ns"])
        return {
            orig: earlier,
            t - 1: replace(p, sequence=t - 1, observed_ns=controls[t - 1]["decision_anchor_ns"], grant=False),
            t: earlier,
        }
    if name == "wrong_grasp":
        return {t: replace(p, grasp="different_grasp")}
    return {}


def times_for_inputs(controls):
    return np.array([c["decision_anchor_ns"] for c in controls], dtype=np.int64)


def audit_origin_scores(ann, controls, p, contact, schedule, all_origins):
    stamps = times_for_inputs(controls)
    candidate_origins = np.arange(contact) if schedule == "new_observation" else np.arange(0, contact, 50)
    live_now = live_any = planned_match = early_only = 0
    for t in candidate_origins:
        t = int(t)
        off = contact - t
        score = p[t]
        now = offset_for(score, "now")
        anyhold = offset_for(score, "any_50")
        timely = controls[contact]["send_start_ns"] - stamps[t] <= TTL_NS
        planned = off < 50 and score[off] >= THRESHOLD
        early_only += int(anyhold is not None and not timely)
        live_now += int(now is not None and timely)
        live_any += int(anyhold is not None and timely)
        planned_match += int(planned and timely)
        all_origins.append(
            dict(
                run=ann["run"],
                schedule=schedule,
                origin=t,
                source_ns=int(stamps[t]),
                first_contact_frame=contact,
                lead_ms=float((stamps[contact] - stamps[t]) / 1e6),
                contact_send_within_ttl=bool(timely),
                p_now=float(score[0]),
                p_max50=float(score.max()),
                max_offset=int(score.argmax()),
                first_hold_offset=anyhold,
                contact_slot_prob=float(score[off]) if off < 50 else None,
            )
        )
    matrix = p[candidate_origins]
    return dict(
        origins=int(len(candidate_origins)),
        scores=int(matrix.size),
        max_p_any50=float(matrix.max()),
        max_p_now=float(matrix[:, 0].max()),
        origin_with_hold_now=int((matrix[:, 0] >= THRESHOLD).sum()),
        origin_with_any_hold=int((matrix.max(axis=1) >= THRESHOLD).sum()),
        positive_before_contact_but_not_live=early_only,
        pending_now_if_no_newer_cancel=live_now,
        pending_any50_if_no_newer_cancel=live_any,
        planned_for_contact_and_timely=planned_match,
    )


def csvout(file, rows):
    with (HERE / file).open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run():
    torch.set_num_threads(1)
    model = base.load_inference(
        base.REPO / "models/force_student/force_feedback_20261117/force.pt", history_contract=base.CONTRACT
    )
    assert model.identity["sha256"] == base.SHA
    first = json.loads((ROUND1 / "summary.json").read_text(encoding="utf8"))
    split = json.loads((base.MODES / "protocol.json").read_text())["run_split"]
    model_receipts = sorted(q.stem.removeprefix("mode_") for q in base.MODES.glob("mode_*.npz"))
    assert set(model_receipts) == {s[:8] for s in split["evaluation"]}
    assert not (set(model_receipts) & {s[:8] for s in split["train"]})
    out = {
        "student_sha256": base.SHA,
        "threshold": THRESHOLD,
        "permission_ttl_ms": TTL_NS / 1e6,
        "mode_archives": model_receipts,
        "split": split,
        "source_controller_sha256": base.digest(ROUND1 / "replay.py"),
        "server_timing": first["archived_server_timing_current_A"],
        "episodes": {},
    }
    evidence, origins = [], []
    for ann in base.held_annotations():
        uid = ann["run"]
        meta, _, controls = base.load_recording(ann)
        prior = first["episodes"][uid]
        mode_path = base.MODES / f"mode_{uid}.npz"
        joint_path = base.PREVIOUS / f"joint_{uid}.npz"
        assert (
            base.digest(mode_path) == prior["mode_sha256"]
            and base.digest(joint_path) == prior["joint_sha256"]
        )
        with np.load(mode_path) as z:
            assert str(z["signature"]).split("/")[1] == prior["arm_signature"]
            p = z["probabilities"][1]
        with np.load(joint_path) as z:
            goals, source = z["current"], z["source_frame"]
        threshold = meta["provenance"]["run_config"]["teacher"]["contact_force_threshold_N"]
        contact = next(i for i, c in enumerate(controls) if c["force_mean_N"] >= threshold)
        assert contact == int(ann["teacher_hold_on"])
        result = {
            "run_uid": ann["run_uid"],
            "contact": contact,
            "frames": len(controls),
            "mode_sha256": base.digest(mode_path),
            "joint_sha256": base.digest(joint_path),
            "control_sha256": prior["control_sha256"],
            "first_valid_hold": {},
            "variants": {},
            "precontact_source_scores": {},
        }
        for schedule in ("new_observation", "queued_50"):
            result["precontact_source_scores"][schedule] = audit_origin_scores(
                ann, controls, p, contact, schedule, origins
            )
            selected = (
                p[np.arange(len(p)), 0]
                if schedule == "new_observation"
                else p[source, np.arange(len(p)) - source]
            )
            result["first_valid_hold"][schedule] = int(np.flatnonzero(selected >= THRESHOLD)[0])
            experiments = [
                ("now", False, False),
                ("any_50", False, False),
                ("any_50", True, False),
                ("oracle", False, False),
                ("revoked", False, False),
                ("expired", False, False),
                ("wrong_grasp", False, False),
                ("early_expired", False, False),
                ("delivered_after_contact", False, False),
                ("replay_after_cancel", False, False),
                ("none", False, False),
                ("any_50", False, True),
                ("oracle", False, True),
            ]
            for method, late, enforce_arms in experiments:
                variant = (
                    f"{schedule}/{method}/"
                    + ("allow_late" if late else "prior_only")
                    + "/"
                    + ("ttl200" if enforce_arms else "ideal_arm")
                )
                real = method in ("now", "any_50")
                router = Router(
                    controls,
                    ann,
                    p,
                    method if real else "oracle",
                    schedule,
                    late,
                    synthetic_permissions(method, controls, ann, contact),
                )
                with patch.object(base, "choose_phase", side_effect=router.route):
                    rows = base.candidate(
                        meta,
                        controls,
                        ann,
                        goals,
                        p,
                        source,
                        "jointly_requested",
                        schedule,
                        enforce_arms,
                        model,
                    )
                a = base.summarize(rows, ann)
                a["entry_reason"] = None if a["reset"] is None else router.log[a["reset"]]["reason"]
                a["issued_grants"] = sum(r["packet"] == "grant" for r in router.log)
                a["rejected_stale"] = sum(r["packet"] == "stale" for r in router.log)
                a["rejected_duplicate_or_reorder"] = sum(
                    r["packet"] == "duplicate_or_old" for r in router.log
                )
                a["rejected_wrong_id"] = sum(r["packet"] == "wrong_identity" for r in router.log)
                a["entry_pass"] = a["reset"] == contact and a["first_GRU"] == contact + 1
                a["transport_entirely_held"] = a["air_hold_frames"] == a["air_frames"] and a["fault"] is None
                a["release_after_support"] = (
                    a["exit"] is not None
                    and a["exit"] >= int(ann["stable_start"])
                    and a["first_open"] is not None
                )
                a["entry_to_release_pass"] = (
                    a["entry_pass"] and a["transport_entirely_held"] and a["release_after_support"]
                )
                # Full precontact and post-release accounting is retained for all real, ideal and negative controls.
                for t, r in enumerate(rows):
                    detail = router.log[t] if t < len(router.log) else {}
                    evidence.append(
                        dict(
                            run=uid,
                            variant=variant,
                            frame=t,
                            source=detail.get("source"),
                            forecast_slot=detail.get("proxy_offset"),
                            permit_rx=detail.get("packet", "owner_fault"),
                            pending_source=detail.get("pending_source"),
                            pending_age_ms=detail.get("pending_age_ms"),
                            permit_live=detail.get("live"),
                            transition_reason=detail.get("reason"),
                            contact=r["contact"],
                            mode_origin=r["mode_origin"],
                            mode_offset=r["mode_slot"],
                            p_hold=r["p_hold"],
                            raw_follow_before_stable=r["early_follow_level"],
                            mode_edge=r["raw_hold_to_follow_edge"],
                            arm_origin=r["arm_origin"],
                            arm_age_ms=r["arm_age_ms"],
                            before=r["before"],
                            after=r["after"],
                            action_source=r["action_source"],
                            q7=r["neural_q7"],
                            q_before=r["previous_own_q"],
                            wire_q=r["wire_q"],
                            measured_q=r["measured_gripper"],
                            force_N=r["force_N"],
                            fault=r["fault"],
                        )
                    )
                if (
                    late
                    and not enforce_arms
                    and result["precontact_source_scores"][schedule]["origin_with_any_hold"] == 0
                ):
                    base_variant = prior["variants"][f"jointly_requested/{schedule}/ideal"]
                    for k in base_variant:
                        assert a[k] == base_variant[k], (uid, k, a[k], base_variant[k])
                if method == "oracle" and not enforce_arms:
                    base_variant = prior["variants"][f"local_contact/{schedule}/ideal"]
                    for k in base_variant:
                        assert a[k] == base_variant[k], (uid, k, a[k], base_variant[k])
                result["variants"][variant] = a
        out["episodes"][uid] = result
    csvout("precontact_origins.csv", origins)
    csvout("replay_frames.csv", evidence)
    (HERE / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
