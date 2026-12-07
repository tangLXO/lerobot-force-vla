"""Run the B601 locked brain and 50 Hz local candidate with an exclusively in-memory device."""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from b601_replay_owner import Trial, build_owner

from lerobot.force_control.async_plan import (
    ArmReply,
    AsyncExecution,
    Attempt,
    Decision,
    Observation,
)
from lerobot.force_control.local_arm_plan import ArmFeedback, LocalArmTracker

PROJECT = Path(__file__).resolve().parents[2]
RUNS = Path.home() / "work/force-vla/runs"
STAGE3 = PROJECT / "outputs/b601_algorithm_stage3"
CALIBRATION = PROJECT / "outputs/b601_system_stage4/system/tracking_calibration.json"


class SystemConsumer:
    """Receive asynchronous outputs on the local tick; never wait on a server or open a motor transport."""

    def __init__(
        self,
        trial,
        attempt,
        output_dir,
        *,
        live=False,
        mode="autonomous",
        raw_commands=False,
        calibrated=False,
        wider_lead=False,
        source_reference=False,
        boundary_tracking=False,
    ):
        self.trial, self.attempt, self.live, self.mode = trial, attempt, live, mode
        self.raw_commands = raw_commands
        self.boundary_tracking = boundary_tracking
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.rows = []
        self.packet_events = []
        self.queue = AsyncExecution(attempt, grant_age_ns=200_000_000, release_age_ns=200_000_000)
        self.events = (
            AsyncExecution(attempt, grant_age_ns=200_000_000, release_age_ns=200_000_000)
            if mode == "oracle_plan"
            else self.queue
        )
        self.now = 0
        self.clock = time.perf_counter_ns if live else lambda: self.now
        self.owner = build_owner(trial, self.events, self.clock)
        rt, cfg = self.owner.runtime, trial.cfg
        if rt.epoch != attempt.owner_epoch:
            raise ValueError("Attempt epoch must match the new software Owner")
        self.tracker = LocalArmTracker(
            self.queue,
            cfg["b601"]["control"]["profiles"][:-1],
            feedback_age_ns=round(cfg["safety"]["joint_feedback_max_age_ms"] * 1e6),
            decision_age_ns=round(cfg["safety"]["decision_max_age_ms"] * 1e6),
            ttl_ns=round(rt.config.command_ttl_ms * 1e6),
            command_offset_deg=json.loads(CALIBRATION.read_bytes())["command_minus_measured_deg"]
            if calibrated
            else None,
            measured_lead_deg=20.0 if wider_lead else None,
            source_reference=source_reference,
        )
        self.joints = rt.config.joint_names[:-1]
        self.sources = {}
        self.frame_by_clock = {f["decision_anchor_ns"]: i for i, f in enumerate(trial.frames)}
        self.offset, self.stop, self.close_reason = None, None, None
        self.replay_start_ns = None
        self.stop_dispatched = False
        self.next_raw, self.started = 0, False
        self.target_source = None

    def _stop(self, reason):
        if self.stop is None:
            self.stop = reason
            self.queue.invalidate()
            self.events.invalidate()
            self.owner.runtime.request_stop(reason)

    def _scope(self, msg):
        return isinstance(msg, dict) and msg.get("attempt") == vars(self.attempt)

    def _record_stop(self, detail):
        if not self.stop_dispatched:
            row = self.owner.runtime.tick()
            self.stop_dispatched = row["phase"] == "FAULT"
            detail.update(
                phase=row["phase"],
                send_status=row["send_status"],
                submitted=row["submitted_action"],
                failure=row.get("failure_reason"),
                stop_disposition=row.get("fault_disposition"),
            )
        detail.update(disposition="stopped", stop=self.stop, consumer_end_ns=self.clock())
        self.rows.append(detail)
        return detail

    def local_event(self, event, now_ns):
        """Apply local cancellation/revision changes/contact evidence on the sole consuming thread."""
        if event in ("withdraw_grasp", "withdraw_release"):
            self.events.revoke(event.removeprefix("withdraw_"), now_ns)
        elif event in ("task_cancelled", "task_replaced", "unexpected_contact", "link_disconnected"):
            self._stop(event)
        else:
            raise ValueError("Unknown local event")

    def _observe(self, pkt, now):
        if not self._scope(pkt):
            return "wrong_attempt"
        seq, stamp = pkt.get("sequence"), pkt.get("source_ns")
        original = self.frame_by_clock.get(stamp - self.offset) if type(stamp) is int else None
        try:
            q = tuple(float(v) for v in pkt["source_joints_deg"])
        except (KeyError, TypeError, ValueError, OverflowError):
            q = ()
        if (
            type(seq) is not int
            or original is None
            or len(q) != 6
            or ("frame" in pkt and pkt["frame"] != original)
            or not np.allclose(q, self.trial.frames[original]["state_deg"][:6], rtol=0, atol=0.00005)
        ):
            self._stop("unverifiable_local_source")
            return "unverifiable_local_source"
        try:
            self.queue.observe(Observation(self.attempt, seq, stamp, q), now)
        except ValueError:
            self._stop("invalid_local_observation_order_or_clock")
            return "invalid_local_observation_order_or_clock"
        self.sources = {k: v for k, v in self.sources.items() if now - v[0] <= 1_000_000_000}
        self.sources[seq] = stamp, q
        return "registered"

    def _receive(self, pkt, now, feedback=None):
        if not self._scope(pkt):
            return {"arm": "wrong_attempt"}
        seq, stamp = pkt.get("sequence"), pkt.get("source_ns")
        if type(seq) is not int or type(stamp) is not int:
            return {"arm": "invalid_packet"}
        saved = self.sources.get(seq)
        if not saved or saved[0] != stamp or pkt.get("plan_start_ns", stamp) != stamp:
            return {"arm": "unknown_or_retimed_source"}
        if type(pkt.get("returned_ns")) is not int or not stamp <= pkt["returned_ns"] <= now:
            return {"arm": "incorrect_local_receipt_clock"}
        controller = self.owner.runtime.controller
        fields = (("grasp", "grasp_authorization_probability"), ("release", "release_permission_probability"))
        try:
            anchor = np.asarray(pkt["source_joints_deg"], dtype=float)
            if anchor.shape != (6,) or not np.allclose(saved[1], anchor, rtol=0, atol=0.00005):
                return {"arm": "incorrect_source_anchor"}
            delta = np.asarray(pkt["delta_arm_deg"], dtype=float)
            if (
                delta.ndim != 2
                or delta.shape[1] != 6
                or not 1 <= len(delta) <= 50
                or not np.isfinite(delta).all()
            ):
                return {"arm": "invalid_plan"}
            if self.mode != "oracle_plan":
                target = float(pkt["target_force_N"])
                controller.config.validate_target(target)
                probabilities = {c: float(pkt[k]) for c, k in fields}
                if not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities.values()):
                    return {"arm": "invalid_permission_output"}
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            return {"arm": "invalid_packet", "detail": str(exc)}
        check = (
            self.tracker.replacement_check(now, feedback)
            if self.started and feedback is not None and not self.raw_commands
            else None
        )
        replies = {
            "arm": self.queue.offer_arm(
                ArmReply(self.attempt, seq, stamp, "source_delta", tuple(tuple(q) for q in delta)),
                now,
                check_replacement=check,
            )
        }
        if self.mode == "oracle_plan" or replies["arm"] in (
            "unknown_source",
            "wrong_plan_clock",
            "invalid_plan",
            "invalid_representation",
            "expired",
            "superseded",
        ):
            return replies
        if self.target_source is None:
            controller.set_target(target)
            controller.active_target = True
            self.target_source = seq
        elif abs(target - controller.config.force_target_N) > 0.001:
            self._stop("force_change_requires_new_task_revision")
            return replies
        for channel, p in probabilities.items():
            if channel == "grasp" and p < 0.5:
                replies[channel] = "no_proposal"
            else:
                replies[channel] = self.queue.offer_decision(
                    Decision(self.attempt, seq, channel, p >= 0.5), now
                )
        return replies

    def on_tick(self, frame, capture_ns, now_ns, sent_observation=None, received_reply=None):
        self.now = int(now_ns)
        now = self.clock()
        f = self.trial.frames[frame]
        if self.offset is None:
            self.offset = (
                self.replay_start_ns - self.trial.frames[0]["decision_anchor_ns"]
                if self.replay_start_ns is not None
                else int(capture_ns) - f["decision_anchor_ns"]
            )
            self.owner.runtime.open()
            self.owner.runtime.post("arm", version=0, epoch=self.attempt.owner_epoch)
        if capture_ns != self.offset + f["decision_anchor_ns"] or capture_ns > now:
            self._stop("replay_source_clock_changed")
        rt = self.owner.runtime
        status = "stopped" if self.stop else "waiting"
        local = slot = None
        d = {"frame": frame, "capture_ns": capture_ns, "consumer_start_ns": now}
        if not self.stop:
            while self.next_raw < len(self.trial.native):
                v = self.trial.native[self.next_raw]
                if v["arrival_timestamp_ns"] + self.offset > capture_ns:
                    break
                rt.sensor.feed(v, self.offset)
                self.next_raw += 1
            rt.device.frame, rt.device.offset = f, self.offset
            by_name = {j["name"]: j for j in f["joint_feedback"]}
            arm_joints = [by_name[name] for name in self.joints]
            feedback = ArmFeedback(
                tuple(j["position_deg"] for j in arm_joints),
                tuple(j["receive_timestamp_ns"] + self.offset for j in arm_joints),
                tuple(j["receive_sequence"] for j in arm_joints),
                all(j["is_valid"] for j in arm_joints),
            )
            for pkt in sent_observation if isinstance(sent_observation, list) else [sent_observation]:
                if pkt is not None and not self.stop:
                    self._observe(pkt, now)
            for pkt in received_reply if isinstance(received_reply, list) else [received_reply]:
                if pkt is not None and not self.stop:
                    disposition = self._receive(pkt, now, feedback)
                    meta = pkt if isinstance(pkt, dict) else {}
                    self.packet_events.append(
                        {
                            "frame": frame,
                            **{
                                key: meta.get(key) if type(meta.get(key)) is int else None
                                for key in ("sequence", "source_ns", "returned_ns")
                            },
                            "consume_ns": now,
                            **disposition,
                        }
                    )
            if self.stop:
                return self._record_stop(d)
            oracle = self.mode in ("human_oracle", "oracle_plan")
            if oracle:
                # This branch deliberately receives annotated commands and human joint actions.
                rt.controller.oracle_gripper = f["action_deg"][-1]
                if not rt.controller.active_target:
                    rt.controller.set_target(float(f["force_target_N"]))
                    rt.controller.active_target = True
                    self.target_source = "human"
                obs = Observation(self.attempt, frame, capture_ns, feedback.positions)
                self.events.observe(obs, now)
                self.events.offer_decision(Decision(self.attempt, frame, "grasp", True), now)
                self.events.offer_decision(
                    Decision(
                        self.attempt,
                        frame,
                        "release",
                        frame >= int(self.trial.annotation["teacher_effective_open"]),
                    ),
                    now,
                )
            rt.controller.permit_release = True  # In-memory replay class only. No hardware entry exists.
            if self.mode == "human_oracle":
                goals, source = tuple(f["action_deg"][:6]), capture_ns
                status, expiry = "human_oracle_six", source + self.tracker.ttl_ns
            elif self.raw_commands:
                slot = self.queue.arm_at(now)
                direct = slot and self.queue.arm_admissible(slot, now, self.tracker.ttl_ns)
                goals, source, expiry = (
                    (slot.arm_deg, slot.source.captured_ns, slot.source.captured_ns + self.tracker.ttl_ns)
                    if direct
                    else (None, None, None)
                )
                status = "raw_remote" if direct else "missing_or_expired_raw"
            else:
                choose_ns = now
                if self.boundary_tracking:
                    choose_ns = self.clock()
                    boundary = self.queue.next_boundary(choose_ns)
                    # Wake on the actual next slot. The original feedback and deadlines remain in force.
                    if self.live and boundary is not None and 0 < boundary - choose_ns <= 1_500_000:
                        d["wait_for_boundary_ns"] = boundary
                        time.sleep((boundary - choose_ns) / 1e9)
                        choose_ns = self.clock()
                        d["boundary_woke_ns"] = choose_ns
                    d["selection_ns"] = choose_ns
                local, status = self.tracker.propose(choose_ns, feedback)
                d.update(self.tracker.diagnostic)
                slot = local.slot if local else None
                goals, source, expiry = (
                    (local.positions, min(feedback.received_ns), local.expires_ns)
                    if local
                    else (None, None, None)
                )
            if slot:
                d.update(
                    plan_sequence=slot.source.sequence,
                    remote_source_ns=slot.source.captured_ns,
                    plan_slot=slot.slot,
                    planned_ns=slot.planned_ns,
                    reference_deg=slot.arm_deg,
                    raw_remote_fresh=(now - slot.source.captured_ns <= self.tracker.ttl_ns),
                )
            if local:
                d.update(
                    raw_jump_deg=local.max_raw_jump_deg,
                    pose_residual_deg=local.max_residual_deg,
                    last_wire_deg=self.tracker.last_command,
                    measured_deg=feedback.positions,
                )
            if local and not self.tracker.valid_for_submit(local, self.clock(), feedback):
                goals, status = None, "local_decision_expired"
            if goals is not None and frame > 0 and not self.stop:
                if not self.started:
                    rt.post(
                        "start", version=1, epoch=rt.epoch, value={"mode": "approach", "position_deg": None}
                    )
                    self.started = True
                self.owner.submit_arm_intent(
                    dict(zip((j + ".pos" for j in self.joints), goals, strict=True)),
                    captured_ns=source,
                    epoch=self.attempt.owner_epoch,
                    ttl_ms=(expiry - source) / 1e6,
                    metadata={
                        "source": status,
                        "remote_source_ns": d.get("remote_source_ns"),
                        "planned_ns": d.get("planned_ns"),
                        "task_revision": self.attempt.revision,
                        "attempt": self.attempt.grasp,
                    },
                )
            elif self.started and not self.stop:
                self._stop(status)
            elif (
                not self.started
                and frame
                and sum(f["tactile_N"]) / 2 >= rt.controller.config.contact_force_threshold_N
            ):
                self._stop("contact_before_start_authorized")
            row = rt.tick()
            if local and self.started:
                actual = tuple(row["submitted_action"].get(j + ".pos") for j in self.joints)
                ok = row["send_status"] == "submitted" and all(v is not None for v in actual)
                if not self.tracker.finish(local, actual if ok else None, row["send_end_ns"] or self.clock()):
                    self._stop(row.get("failure_reason") or "local_command_not_committed")
            if row.get("failure_reason"):
                self._stop(row["failure_reason"])
            self.stop_dispatched = row["phase"] == "FAULT"
            d.update(
                phase=row["phase"],
                send_status=row["send_status"],
                submitted=row["submitted_action"],
                failure=row.get("failure_reason"),
                stop_disposition=row.get("fault_disposition"),
                gripper_source=rt.controller.gripper_source,
                student_used=row.get("gripper_action_source") == "student",
                force_N=row.get("force_mean_N"),
                target_N=rt.controller.config.force_target_N if rt.controller.active_target else None,
                target_origin=self.target_source,
                feedback_stage=row.get("feedback_stage"),
                command_source_ns=row.get("arm_command_timestamp_ns"),
                command_ttl_ns=row.get("arm_command_ttl_ns"),
                min_current_feedback_ns=min(feedback.received_ns),
                encode_start_ns=row.get("send_start_ns"),
                submit_ns=row.get("send_end_ns"),
                effective_deadline_ns=row.get("effective_send_deadline_ns"),
                raw_force_index=self.next_raw,
            )
        else:
            return self._record_stop(d)
        d.update(disposition=status, stop=self.stop, consumer_end_ns=self.clock())
        self.rows.append(d)
        return d

    def close(self):
        if self.close_reason is not None:
            return self.summary
        if self.offset is not None:
            self.owner.runtime.close()
        self.close_reason = self.stop or "recording_complete"
        self.summary = {
            "run_uid": self.trial.annotation["run_uid"],
            "mode": self.mode,
            "tracker": "raw_remote"
            if self.raw_commands
            else "source_reference"
            if self.tracker.source_reference
            else "calibrated_local"
            if self.tracker.command_offset
            else "local",
            "measured_lead_deg": self.tracker.measured_lead_deg,
            "boundary_tracking": self.boundary_tracking,
            "clock": "workstation_wall" if self.live else "recorded_virtual",
            "gru_sha256": self.trial.weights_sha256,
            "shutdown": getattr(self.owner.runtime, "shutdown_evidence", None),
            "reason": self.close_reason,
            "ticks": len(self.rows),
            "submitted_ticks": sum(r.get("send_status") == "submitted" for r in self.rows),
            "gru_ticks": sum(bool(r.get("student_used")) for r in self.rows),
            "first_stop": next((r["frame"] for r in self.rows if r["stop"]), None),
            "reset": next(
                (
                    r["frame"]
                    for r in self.rows
                    if r.get("feedback_stage") == "reset" and r.get("send_status") == "submitted"
                ),
                None,
            ),
            "first_open": next(
                (
                    r["frame"]
                    for r in self.rows
                    if r.get("phase") == "FOLLOW_WAIT_CLEAR" and r.get("send_status") == "submitted"
                ),
                None,
            ),
        }
        for name, content in [("ticks.jsonl", self.rows), ("receipts.jsonl", self.packet_events)]:
            with (self.output_dir / name).open("w", encoding="utf8") as fp:
                for row in content:
                    fp.write(json.dumps(row, allow_nan=False) + "\n")
        (self.output_dir / "summary.json").write_text(json.dumps(self.summary, indent=2), encoding="utf8")
        return self.summary


def make_live_consumer(run_uid, attempt, start_ns, output_dir, *, runs_dir=RUNS, tracker="local"):
    """Factory for the remote replay worker. Initialization occurs outside timed ticks."""
    torch.set_num_threads(1)
    if tracker not in ("local", "local_boundary"):
        raise ValueError("Unknown live local tracker")
    consumer = SystemConsumer(
        Trial(Path(runs_dir), run_uid),
        Attempt(**attempt),
        output_dir,
        live=True,
        boundary_tracking=tracker == "local_boundary",
    )
    consumer.replay_start_ns = int(start_ns)
    return consumer


def replay_wire(uid, directory, output_dir, runs_dir, tracker):
    """Feed captured real server replies back on their original client consumption ticks."""
    manifest = json.loads((directory / "trial.json").read_bytes())
    trial = Trial(runs_dir, uid)
    scope = Attempt(**manifest["attempt"])
    records = {r["sequence"]: r for r in json.loads((directory / "requests.json").read_bytes())}
    replies = {}
    for seq, r in records.items():
        if r["run_uid"] != trial.annotation["run_uid"] or r["attempt"] != vars(scope):
            raise ValueError("Wrong archived attempt")
        with (directory / r["payload_file"]).open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != r["payload_sha256"]:
                raise ValueError("Changed source payload")
        returned = (directory / r["reply_file"]).read_bytes()
        if hashlib.sha256(returned).hexdigest() != r["reply_sha256"]:
            raise ValueError("Changed server response")
        replies[seq] = {**json.loads(returned), "returned_ns": r["returned_ns"]}
        if replies[seq]["payload_sha256"] != r["payload_sha256"]:
            raise ValueError("Response is for a different observation payload")
    run = SystemConsumer(
        trial,
        scope,
        output_dir,
        mode="wire_replay",
        raw_commands=tracker == "raw",
        calibrated=tracker.startswith("calibrated"),
        wider_lead=tracker.endswith("_lead20"),
        source_reference=tracker.startswith("source_reference"),
    )
    run.replay_start_ns = int(manifest["start_ns"])
    with (directory / "ticks.csv").open(encoding="utf-8-sig") as fp:
        for tick in csv.DictReader(fp):
            frame = int(tick["frame"])
            sent = reply = None
            if tick["sent_sequence"]:
                r = records[int(tick["sent_sequence"])]
                sent = {**r, "source_joints_deg": trial.frames[r["frame"]]["state_deg"][:6]}
            if tick["reply_sequence"]:
                seq = int(tick["reply_sequence"])
                reply = replies[seq]
                if records[seq]["consumer_ns"] != int(tick["now_ns"]):
                    raise ValueError("Archived consumption tick differs from the request receipt")
            run.on_tick(frame, int(tick["capture_ns"]), int(tick["now_ns"]), sent, reply)
    return run.close()


def replay(uid, mode, output_dir, runs_dir, *, tracker="local", stall_frame=None, extra_delay_ms=0):
    trial = Trial(runs_dir, uid)
    ann = trial.annotation
    scope = Attempt(trial.meta["config"]["task"], 1, ann["episode_uid"], 0, trial.meta["config"]["object_id"])
    run = SystemConsumer(
        trial,
        scope,
        output_dir,
        mode=mode,
        raw_commands=tracker == "raw",
        calibrated=tracker.startswith("calibrated"),
        wider_lead=tracker.endswith("_lead20"),
        source_reference=tracker.startswith("source_reference"),
    )
    if mode == "archived_model":
        archive = np.load(STAGE3 / "arm/all_history_rel" / f"held_{ann['run']}.npz")
        indices = {int(f): i for i, f in enumerate(archive["frame"])}
        with (runs_dir / "b601-intent-heads-20261201/task_order/held_predictions.csv").open(
            encoding="utf-8-sig"
        ) as fp:
            events = {int(r["frame_index"]): r for r in csv.DictReader(fp) if r["run_uid"] == ann["run_uid"]}
    pending = None
    injected = False
    for i, f in enumerate(trial.frames):
        t = f["decision_anchor_ns"]
        packet = reply = None
        if mode == "oracle_plan":
            if pending and t >= pending["returned_ns"]:
                reply, pending = pending, None
            if pending is None:
                q = np.asarray(f["state_deg"][:6])
                packet = {
                    "attempt": vars(scope),
                    "sequence": i,
                    "source_ns": t,
                    "source_joints_deg": q.tolist(),
                }
                # Deliberate 300 ms transport stress; future demonstration only in this labeled oracle arm.
                extra = extra_delay_ms if not injected and stall_frame is not None and i >= stall_frame else 0
                injected |= extra > 0
                pending = {
                    **packet,
                    "returned_ns": t + 300_000_000 + round(extra * 1e6),
                    "delta_arm_deg": [
                        (np.asarray(after["action_deg"][:6]) - q).tolist()
                        for after in trial.frames[i : i + 50]
                    ],
                }
        if mode == "archived_model" and i in indices:
            loc = indices[i]
            packet = {
                "attempt": vars(scope),
                "sequence": i,
                "source_ns": t,
                "source_joints_deg": f["state_deg"][:6],
            }
            reply = {
                **packet,
                "returned_ns": t,
                "delta_arm_deg": archive["delta_2"][loc].tolist(),
                **{
                    k: float(events[i][k])
                    for k in (
                        "grasp_authorization_probability",
                        "release_permission_probability",
                        "target_force_N",
                    )
                },
            }
        run.on_tick(i, t, t, packet, reply)
    if mode == "archived_model":
        archive.close()
    return run.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mode",
        choices=["human_oracle", "oracle_plan", "archived_model", "wire_replay", "live", "live_oracle"],
        required=True,
    )
    ap.add_argument(
        "--tracker",
        choices=[
            "raw",
            "local",
            "local_boundary",
            "calibrated",
            "local_lead20",
            "calibrated_lead20",
            "source_reference",
            "source_reference_lead20",
        ],
        default="local",
    )
    ap.add_argument("--job", help="Allocated H100 Slurm job serving the locked joint brain")
    ap.add_argument("--condition", choices=["normal", "server_block"], default="normal")
    ap.add_argument("--wire-dir", type=Path)
    ap.add_argument(
        "--stall-frame",
        type=int,
        help="Oracle plan stress: delay the first dispatch at/after this recorded frame",
    )
    ap.add_argument("--extra-delay-ms", type=float, default=0)
    ap.add_argument("--run", required=True)
    ap.add_argument("--runs-dir", type=Path, default=RUNS)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.tracker == "local_boundary" and args.mode != "live":
        ap.error("local_boundary requires live local clock selection. Use --mode live to reproduce it.")
    if args.mode not in ("live", "live_oracle") and any(
        (args.output / name).exists() for name in ("ticks.jsonl", "receipts.jsonl", "summary.json")
    ):
        ap.error("This output already contains a run. Supply a new --output directory.")
    if (args.stall_frame is not None or args.extra_delay_ms) and (
        args.mode != "oracle_plan"
        or args.stall_frame is None
        or args.stall_frame < 0
        or not args.extra_delay_ms > 0
    ):
        ap.error(
            "Fault injection needs oracle_plan, a nonnegative --stall-frame and positive --extra-delay-ms"
        )
    torch.set_num_threads(1)
    if args.mode in ("live", "live_oracle"):
        if not args.job or args.tracker not in ("local", "local_boundary"):
            ap.error("Live protocol requires --job and a supported local tracker")
        from types import SimpleNamespace

        from run_b601_network_replay import main as network_main

        network_main(
            SimpleNamespace(
                job=args.job,
                mode="unified" if args.mode == "live" else "oracle",
                runs=[args.run[:8]],
                condition=args.condition,
                output=args.output,
                corpus=args.runs_dir.parent / "data/b601_demos",
                runs_dir=args.runs_dir,
                tracker=args.tracker,
                lead_seconds=5,
                finish=False,
            )
        )
    elif args.mode == "wire_replay":
        if not args.wire_dir:
            ap.error("Supply the captured network trial directory with --wire-dir")
        print(
            json.dumps(
                replay_wire(args.run, args.wire_dir, args.output, args.runs_dir, args.tracker), indent=2
            )
        )
    else:
        print(
            json.dumps(
                replay(
                    args.run,
                    args.mode,
                    args.output,
                    args.runs_dir,
                    tracker=args.tracker,
                    stall_frame=args.stall_frame,
                    extra_delay_ms=args.extra_delay_ms,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
