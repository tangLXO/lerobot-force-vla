"""Read-only comparison of first-feedback commands on one actual B601 trajectory."""

import json
import math
from dataclasses import asdict, replace
from pathlib import Path

from lerobot.force_control.config import SafetyConfig, TeacherConfig
from lerobot.force_control.safety import SafetySupervisor
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_control.trace import validate_trace
from lerobot.force_control.types import ControlInputs, FeedbackStage, ForceObservation

ROOT = Path(__file__).resolve().parent


class PreviousForceTeacher(ForceTeacher):
    """Retain the successful reset sample exclusively for the first P calculation."""

    reset_force_N = None

    def propose(self, inputs, *, force_feedback=True):
        baseline = super().propose(inputs, force_feedback=force_feedback)
        if self.reset_force_N is None or not baseline.teacher_feedback_active:
            return baseline
        if baseline.feedback_stage != FeedbackStage.FORCE_FEEDBACK:
            return baseline
        if self.config.p_force_filter_tau_s or baseline.delta_p_deg != 0:
            raise ValueError("Previous-force experiment expects unfiltered, freshly initialized first feedback")
        p = -self.config.kp_deg_per_N * (inputs.force.mean_N - self.reset_force_N)
        delta = baseline.delta_raw_deg + p
        return replace(baseline, delta_p_deg=p, delta_raw_deg=delta,
                       u_raw_deg_s=delta / inputs.dt_control_s,
                       q_candidate_deg=inputs.q_prev_sent_deg + self.close_sign * delta)

    def commit(self, proposal, **receipt):
        super().commit(proposal, **receipt)
        self.reset_force_N = (
            proposal.inputs.force.mean_N
            if proposal.feedback_stage == FeedbackStage.RESET
            and self.phase == proposal.next_phase
            and receipt.get("software_success") is True
            else None
        )


def inputs(row):
    return ControlInputs(
        row["decision_anchor_ns"], row["dt_control_s"], row["q_measured_deg"], row["q_prev_sent_deg"],
        ForceObservation(row["force_left_N"], row["force_right_N"], row["force_timestamp_ns"],
                         row["force_arrival_timestamp_ns"], row["force_sequence"], row["force_valid"]),
        row["feedback_received_ns"], row["feedback_sequence"], row["feedback_valid"],
    )


def require_close(a, b):
    if not math.isclose(a, b, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"Baseline replay mismatch: {a} vs {b}")


def main():
    stream = ROOT / "run/stream"
    validation = validate_trace(stream)
    if not validation["valid"]:
        raise ValueError(validation["errors"])
    config = json.loads((ROOT / "run/result.json").read_text(encoding="utf-8"))["config"]
    rows = [json.loads(line) for line in (stream / "control.jsonl").read_text(encoding="utf-8").splitlines()]
    sent = [row for row in rows if row["send_status"] == "submitted"]
    reset_idx = next(index for index, row in enumerate(sent) if row.get("feedback_stage") == "reset")
    previous, reset, first = sent[reset_idx-1:reset_idx+2]
    if first["tick_id"] != reset["tick_id"] + 1 or first["feedback_stage"] != "force_feedback":
        raise ValueError("Expected immediately following feedback tick")
    require_close(reset["q_sent_deg"], first["q_prev_sent_deg"])
    sign = config["close_sign"]
    params = TeacherConfig(**config["teacher"])
    safety_config = SafetyConfig(**config["safety"])
    results = {}
    for name, kind in (("A_zero_first_p", ForceTeacher), ("B_previous_force", PreviousForceTeacher)):
        controller = kind(params, sign)
        safety = SafetySupervisor(safety_config, sign)
        controller.arm()
        controller.start(sent[0]["decision_anchor_ns"], sent[0]["q_measured_deg"], mode="approach")
        for row in sent[:reset_idx+2]:
            inp = inputs(row)
            proposal = controller.propose(inp)
            decision = safety.apply(inp, proposal)
            if decision.fault_reason is not None:
                raise ValueError(decision.fault_reason)
            if row is not first or kind is ForceTeacher:
                require_close(proposal.q_candidate_deg, row["q_candidate_deg"])
                require_close(proposal.delta_p_deg, row["delta_p_deg"])
                require_close(decision.q_after_safety_deg, row["q_after_safety_deg"])
            if row is first:
                results[name] = {"delta_i_deg": proposal.delta_i_deg, "delta_p_deg": proposal.delta_p_deg,
                                 "delta_raw_deg": proposal.delta_raw_deg, "q_candidate_deg": proposal.q_candidate_deg,
                                 "q_after_safety_deg": decision.q_after_safety_deg, "clip_flags": decision.clip_flags}
                if kind is not ForceTeacher:
                    require_close(proposal.delta_p_deg, -params.kp_deg_per_N * (first["force_mean_N"] - reset["force_mean_N"]))
                break
            controller.commit(proposal, q_sent_deg=row["q_sent_deg"], software_success=True)
            safety.commit(inp.q_prev_sent_deg, row["q_sent_deg"], inp.dt_control_s, True)
    fields = ("tick_id", "force_mean_N", "force_sequence", "feedback_stage", "q_measured_deg", "q_prev_sent_deg",
              "q_candidate_deg", "q_sent_deg", "delta_contact_deg", "delta_i_deg", "delta_p_deg", "delta_setpoint_deg")
    result = {"native_valid": validation["valid"], "previous": {k: previous[k] for k in fields},
              "reset": {k: reset[k] for k in fields}, "first_feedback": {k: first[k] for k in fields},
              "decisions": results, "teacher": asdict(params),
              "scope": "Matched predecision inputs. Only A was sent; B has no measured force response."}
    (ROOT / "first_p_comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
