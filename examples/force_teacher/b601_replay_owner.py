"""Recorded-only I/O adapters for the real ForceRuntime and the stage-four gripper candidate."""

import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pyarrow.parquet as pq

from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.fake_hardware import FakeForceSensor, FakeGripper, FakePlant
from lerobot.force_control.hardware_types import JointFeedback, JointSendResult, JointSnapshot, SendReceipt
from lerobot.force_control.owner import OwnerService
from lerobot.force_control.runtime import ForceRuntime, RuntimeConfig
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_control.types import ControlPhase as Phase, FeedbackStage, TeacherProposal
from lerobot.force_student.causal import CONTRACT, OwnerObservationContext
from lerobot.force_student.inference import load_inference
from lerobot.robots.rebot_b601_follower.control_protocol import (
    B601JointCommandProfile,
    encode_disable,
    encode_position,
)


class Trial:
    """A single recording with original per-joint receive evidence and the native force stream."""

    def __init__(self, runs, uid):
        with (runs / "pi0-b601-history-learning-20261201/annotations.csv").open(encoding="utf-8-sig") as fp:
            (self.annotation,) = [a for a in csv.DictReader(fp) if a["run_uid"] == uid or a["run"] == uid]
        a = self.annotation
        root = runs.parent / "data/b601_demos" / a["root"]
        ep = a["episode_uid"]
        self.meta = json.loads((root / "meta/teacher_episodes" / f"{ep}.json").read_bytes())
        self.cfg = self.meta["provenance"]["run_config"]
        recorded_root = self.meta["provenance"]["bench_trace_root"]
        trace_manifest = Path(recorded_root) / "manifest.json"
        if not trace_manifest.is_file():
            parts = PureWindowsPath(recorded_root).parts
            if "force_teacher_tuning" in parts:
                relative = parts[parts.index("force_teacher_tuning") :]
                trace_manifest = (
                    Path(__file__).resolve().parents[2].joinpath("outputs", *relative, "manifest.json")
                )
        trace_meta = json.loads(trace_manifest.read_bytes())
        if trace_meta.get("run_uid") != a["run_uid"]:
            raise ValueError("B601 position mapping came from a different recording")
        registers = trace_meta["metadata"]["shutdown_evidence"]["fault_disposition"]["post_disable_feedback"][
            "feedback"
        ]
        self.maps = {
            v["name"]: (v["motor_id"], tuple(v["mapping_values"]))
            for v in registers
            if v["mapping_verified_on_device"] and v["mapping_source"] == "session_register_readback_21_22_23"
        }
        if set(self.maps) != set(self.cfg["runtime"]["joint_names"]):
            raise ValueError("Missing session-specific B601 position mapping evidence")
        self.frames = [
            json.loads(s) for s in (root / "teacher" / ep / "frames.jsonl").read_bytes().splitlines()
        ]
        self.native = pq.read_table(
            root / "raw/sensors/gripper_force" / f"{ep}.parquet",
            columns=[
                "timestamp_ns",
                "arrival_timestamp_ns",
                "is_valid",
                "status",
                "error",
                "values",
                "sequence",
            ],
        ).to_pylist()
        self.stroke = json.loads((runs / "b601-role-validation-20261201/release_stroke.json").read_bytes())[
            "common_stroke_travel_deg"
        ]
        self.weights = runs / "b601-algorithm-round3-20261201/gru/total_s42.pt"
        with self.weights.open("rb") as stream:
            self.weights_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()


class RecordedSensor(FakeForceSensor):
    @property
    def is_connected(self):
        return True

    def feed(self, row, offset):
        self._publish_sample(
            row["values"] if row["is_valid"] else {},
            row["timestamp_ns"] + offset,
            arrival_timestamp_ns=row["arrival_timestamp_ns"] + offset,
            is_valid=row["is_valid"],
            status=row["status"],
            error=row["error"],
        )


class RecordedDevice(FakeGripper):
    """Memory-only receipt sink. Reads preserve recorded joint times and do not model a physical response."""

    def read_joint_snapshot(self, names, *, deadline_ns):
        self._check("read")
        now = self.clock()
        entries = {j["name"]: j for j in self.frame["joint_feedback"]}
        joints = []
        for name in names:
            j = entries[name]
            t = j["receive_timestamp_ns"] + self.offset
            joints.append(
                JointFeedback(
                    name,
                    j["position_deg"],
                    j["is_valid"],
                    t,
                    j["receive_sequence"],
                    now - t,
                    j["time_source"],
                    j["error"],
                )
            )
        return JointSnapshot(tuple(joints), now, deadline_ns)

    def send_joint_positions_partial(self, goals_deg, *, feedback_snapshot, deadline_ns=None):
        self._check("memory_send")
        begin = self.clock()
        if self.fault_receipt is not None:
            raise RuntimeError("Recorded device latched its fault disposition")
        if not feedback_snapshot.is_valid:
            raise ValueError("Invalid recorded feedback")
        encoded = []
        for joint, position in goals_deg.items():
            motor, mapping = self.maps[joint]
            value = encode_position(
                motor, position, feedback_snapshot.get(joint).position_deg, self.profiles[joint], mapping
            )
            encoded.append((joint, position, value))
        submit = self.clock()
        if deadline_ns is not None and submit >= deadline_ns:
            raise RuntimeError("recorded_owner_submission_deadline")
        return SendReceipt(
            tuple(
                JointSendResult(
                    j, q, v.clipped_deg, v.wire_position_deg, "success", submit, submit, "unknown"
                )
                for j, q, v in encoded
            ),
            begin,
            submit,
        )

    def emergency_stop(self, reason):
        """Latch the memory sink and encode the recorded session's configured fault action once."""
        self._check("memory_fault")
        if self.fault_receipt is not None:
            return self.fault_receipt
        action = self.config.fault_action
        names = ("gripper",) if action == "disable_gripper" else self.config.fault_joint_names
        begin = self.clock()
        packets = {}
        if action in ("disable_selected", "disable_gripper") and names and all(j in self.maps for j in names):
            packets = {j: encode_disable(self.maps[j][0]).hex() for j in names}
        self.fault_receipt = {
            "action": action or "unresolved",
            "reason": reason,
            "status": "submitted_to_memory" if packets else "not_attempted",
            "packets_hex": packets,
            "hardware_ack": "unknown",
            "hardware_stop_confirmed": False,
            "send_start_ns": begin if packets else None,
            "send_end_ns": self.clock() if packets else None,
        }
        return self.fault_receipt


class ReceiptLog:
    def __init__(self, uid):
        self.run_uid = uid
        self.row = None

    def check_health(self):
        pass

    def submit(self, row):
        self.row = row
        return True


class TaskGripper(ForceTeacher):
    """Use the native pure reset and Student feedback, with independent local event arbitration."""

    def __init__(self, config, sign, queue, stroke):
        super().__init__(config, sign)
        self.queue = queue
        self.stroke = stroke
        self.stroke_start = None
        self.stroke_index = 0
        self.oracle_gripper = None
        self.active_target = False
        self.permit_release = False
        self.gripper_source = "inactive"

    def _position(self, p, goal, phase, tag):
        diff = self.close_sign * (goal - p.inputs.q_prev_sent_deg)
        step = self.config.gripper_follow_speed_deg_s * p.inputs.dt_control_s
        diff = min(step, max(-step, diff))
        return replace(
            p,
            command_enabled=True,
            next_phase=phase,
            transition=None if self.phase == phase else f"{self.phase}->{phase}",
            delta_i_deg=0,
            delta_p_deg=0,
            delta_setpoint_deg=0,
            delta_raw_deg=diff,
            u_raw_deg_s=diff / p.inputs.dt_control_s,
            q_candidate_deg=p.inputs.q_prev_sent_deg + self.close_sign * diff,
            tracking_tag=tag,
            feedback_stage=FeedbackStage.PRE_CONTACT if phase == Phase.APPROACH else FeedbackStage.INACTIVE,
            teacher_feedback_active=False,
        )

    def propose(self, inputs, *, force_feedback=True):
        if self.phase == Phase.FOLLOW_WAIT_CLEAR:
            # No leader angle is required after the explicit release handoff.
            p = TeacherProposal(
                self._revision,
                self.phase,
                self.phase,
                inputs,
                True,
                self.config.force_target_N,
                self.target_version,
                self.config.force_target_N - inputs.force.mean_N,
                0,
                0,
                0,
                0,
                inputs.q_prev_sent_deg,
            )
        else:
            p = super().propose(inputs, force_feedback=False)
        if p.failure_reason or not p.command_enabled:
            return p
        now = inputs.now_ns
        if self.phase == Phase.APPROACH:
            if p.next_phase == Phase.FORCE_TRACK:
                if not self.active_target or not self.queue.contact(now, edge_ns=inputs.force.timestamp_ns):
                    return replace(
                        p,
                        command_enabled=False,
                        failure_reason="contact_without_live_authorization_or_target",
                    )
                self.gripper_source = "pure_contact_reset"
            elif self.oracle_gripper is not None:
                self.gripper_source = "human_oracle_approach"
                return self._position(p, self.oracle_gripper, self.phase, self.gripper_source)
            elif not self.active_target or not self.queue.grasp_allowed(now):
                self.gripper_source = "explicit_wait_for_grant"
                return self._position(p, inputs.q_prev_sent_deg, self.phase, self.gripper_source)
            else:
                self.gripper_source = "authorized_local_approach"
            return p
        if self.phase == Phase.FORCE_TRACK:
            if not (self.permit_release and self.queue.take_release(now)):
                self.gripper_source = "local_GRU"
                return p
            self.stroke_start = inputs.q_prev_sent_deg
        if self.stroke_start is not None:
            self.gripper_source = (
                "training_open_stroke" if self.stroke_index < len(self.stroke) else "maintain_open_endpoint"
            )
            distance = self.stroke[min(self.stroke_index, len(self.stroke) - 1)]
            goal = self.stroke_start - self.close_sign * distance
            if self.oracle_gripper is not None:
                self.gripper_source, goal = "human_oracle_opening", self.oracle_gripper
            return self._position(p, goal, Phase.FOLLOW_WAIT_CLEAR, self.gripper_source)
        return p

    def commit(self, proposal, **receipt):
        super().commit(proposal, **receipt)
        if self.phase == Phase.FORCE_TRACK and self.queue.phase == "reset_pending":
            self.queue.reset_result(submitted=receipt.get("software_success", False))
        if self.phase == Phase.FOLLOW_WAIT_CLEAR and receipt.get("software_success"):
            self.stroke_index += 1


def build_owner(trial: Trial, queue, clock):
    cfg = trial.cfg
    device = RecordedDevice(FakePlant(close_sign=cfg["close_sign"]), clock=clock)
    profiles = cfg["b601"]["control"]["profiles"]
    device.profiles = {p["name"]: B601JointCommandProfile(**p) for p in profiles}
    device.maps = trial.maps
    recorded_control = cfg["b601"]["control"]
    device.config = SimpleNamespace(
        command_feedback_mode=recorded_control["command_feedback_mode"],
        fault_action=recorded_control.get("fault_action"),
        fault_joint_names=tuple(recorded_control.get("fault_joint_names") or ()),
    )
    device.fault_receipt = None
    device.arm_limits = {p["name"]: (p["minimum_deg"], p["maximum_deg"]) for p in profiles[:-1]}
    device.driver_clip = (profiles[-1]["minimum_deg"], profiles[-1]["maximum_deg"])
    sensor = RecordedSensor(device.plant)
    # A neutral configuration before task activation, never the answer from the recorded annotation.
    neutral = dict(cfg["teacher"], force_target_N=cfg["teacher"]["target_min_N"])
    controller = TaskGripper(TeacherConfig(**neutral), cfg["close_sign"], queue, trial.stroke)
    safety = SafetySupervisor(SafetyConfig(**cfg["safety"]), cfg["close_sign"])
    student = load_inference(Path(trial.weights), history_contract=CONTRACT)
    coords = cfg["b601"]["operator_teleoperation"]["calibration_sha256"]
    trace = ReceiptLog(trial.annotation["run_uid"])
    runtime = ForceRuntime(
        device,
        sensor,
        controller,
        safety,
        trace,
        RuntimeConfig(**cfg["runtime"]),
        clock=clock,
        student=student,
        student_mode="student",
        observation_context=OwnerObservationContext(
            trace.run_uid, coords, round(cfg["safety"]["max_dt_s"] * 1e9)
        ),
    )
    return OwnerService(runtime)
