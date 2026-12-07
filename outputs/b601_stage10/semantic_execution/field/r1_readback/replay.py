"""Read-only evaluation of the deployed R1 estimator on actual successful references and native sensor arrivals."""

import hashlib
import json
import math
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "examples/force_student"))
from stage7_contact import local_slope  # noqa: E402

from lerobot.force_control.types import (  # noqa: E402
    ControlInputs,
    ControlPhase,
    ForceObservation,
    TeacherProposal,
)
from lerobot.force_rl.adaptive_ip import AdaptiveIP, AdaptiveIPConfig  # noqa: E402
from lerobot.force_rl.observations import DecisionState, ObservationBuilder, ObservationConfig  # noqa: E402
from lerobot.sensors.sensor import SensorSample  # noqa: E402


def replay(run, threshold, floor, only_ip):
    """No actuation or model feedback. Feed original clocks to the exact R1 command gate and local_slope."""
    source = run / "stream"
    rows = map(json.loads, (source / "control.jsonl").read_text().splitlines())
    force = [json.loads(line) for line in (source / "raw_force.jsonl").read_text().splitlines()]
    builder = ObservationBuilder(ObservationConfig(window_s=0.4, use_feedback_age=False))
    eligible = Counter()
    estimates = defaultdict(list)
    recent_rows = deque()
    gate_calls = []

    def estimate(*args):
        gate_calls.append(True)
        return local_slope(*args)

    # Multiplier set to 1 to discard counterfactual proposal; only new estimates are counted.
    adaptive = AdaptiveIP(
        AdaptiveIPConfig("offline_replay", "fixed_gain_for_observation", 1, threshold, floor, 1, 1, 200),
        estimate,
    )
    raw_i = 0
    for row in rows:
        t = row["decision_anchor_ns"]
        while recent_rows and recent_rows[0]["decision_anchor_ns"] < t - 200_000_000:
            recent_rows.popleft()
        recent_rows.append(row)
        while raw_i < len(force) and force[raw_i]["arrival_timestamp_ns"] <= t:
            r = force[raw_i]
            builder.append(
                SensorSample(
                    r["timestamp_ns"],
                    r["sequence"],
                    r["values"],
                    r["arrival_timestamp_ns"],
                    is_valid=r["is_valid"],
                    status=r["status"],
                    error=r.get("error"),
                )
            )
            raw_i += 1
        candidate = row.get("gripper_action_source")
        is_ip = row["phase"] == "FORCE_TRACK" and candidate == "teacher" and row["teacher_active"]
        is_probe = row["phase"] == "POSITION_HOLD" and candidate == "contact_probe"
        if not (is_ip or is_probe and not only_ip) or not row["feedback_valid"] or not row["force_valid"]:
            adaptive.reset()
            continue
        role = "ip" if is_ip else row["probe"]["stage"]
        key = "safety_intervened" if row["safety_override"] or row["clip_flags"] else role
        eligible[key] += 1
        q, prev, sign = row["q_measured_deg"], row["q_prev_sent_deg"], row["close_sign"]
        joint_t = row["joint_receive_timestamp_ns"]
        dt = row["dt_control_s"]
        target = row["force_target_effective_N"]
        obs = builder.build(
            DecisionState(
                t,
                target,
                q,
                prev,
                0.0,
                dt,
                t,
                sign,
                True,
                joint_t,
                row["joint_feedback_max_age_ms"],
                row["force_max_age_ms"],
            )
        )
        sensed = ForceObservation(
            row["force_left_N"],
            row["force_right_N"],
            row["force_timestamp_ns"],
            row["force_arrival_timestamp_ns"],
            row["force_sequence"],
        )
        inp = ControlInputs(t, dt, q, prev, sensed, joint_t, row["joint_receive_sequence"])
        phase = ControlPhase.FORCE_TRACK
        proposal = TeacherProposal(0, phase, phase, inp, True, target, 0, 0.0, 0.0, 0.0, 0.0, 0.0, prev)
        before = len(gate_calls)
        adaptive.propose({"close_sign": sign}, proposal, obs)
        if len(gate_calls) > before:
            eligible["command_gate_calls"] += 1
        if adaptive.estimated_at == t:
            estimates[key].append(
                {
                    "tick": row["tick_id"],
                    "at_ns": t,
                    "slope_N_per_degree": adaptive.slope,
                    "command_delta_deg": adaptive.command[-1][1] - adaptive.command[0][1],
                    "angle_delta_deg": adaptive.position[-1][1] - adaptive.position[0][1],
                    "first_and_last_measured_angle_ns": [adaptive.position[0][0], adaptive.position[-1][0]],
                    "first_and_last_command_receipt_ns": [adaptive.command[0][0], adaptive.command[-1][0]],
                    "probe_request_id": (row.get("probe") or {}).get("request_id"),
                    "safety_or_clipped_ticks_in_window": [
                        r["tick_id"] for r in recent_rows if r["safety_override"] or r["clip_flags"]
                    ],
                }
            )
        if (
            row["send_status"] == "submitted"
            and row["u_label_deg_s"] is not None
            and not row.get("failure_reason")
        ):
            adaptive.commit(row["send_end_ns"], row["q_sent_deg"])
    return {"eligible": dict(eligible), "estimates": dict(estimates)}


if __name__ == "__main__":
    code = math.degrees(25 / 65535)
    result = {}
    for i in range(1, 5):
        run = HERE.parent / "runs" / f"probe_{i:02d}"
        result[run.name] = {}
        for name, threshold in {
            "block01": 0.02185,
            "one_feedback_code": code - 1e-9,
            "registered_distinct_reference": 0.04,
            "two_feedback_codes": 2 * code - 1e-9,
            "archived_teacher": 0.9278270543718483,
        }.items():
            result[run.name][name] = {
                k: replay(run, threshold, 0.1, ip)
                for k, ip in (("ip_only", True), ("continuous_ip_and_probe", False))
            }
        result[run.name]["source_sha256"] = {
            f: hashlib.sha256((run / f).read_bytes()).hexdigest()
            for f in (
                "stream/manifest.json",
                "stream/control.jsonl",
                "stream/raw_force.jsonl",
                "session.json",
            )
        }
    print(json.dumps(result, indent=2, allow_nan=False))
