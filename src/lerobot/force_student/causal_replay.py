"""Read-only reproduction of recorded causal windows and successful predictions."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from lerobot.force_control.trace import CONTROL_FILE, MANIFEST_FILE, validate_trace
from lerobot.force_control.types import FeedbackStage, logged_feedback_stage

from . import data
from .cache import reserve_output, write_json
from .causal import (
    CONTRACT,
    PREDECISION_FIELDS,
    CausalRegressionInference,
    ObservationHistory,
    OwnerObservationContext,
    observation_packet,
    window_digest,
)

# Added by the explicit Shadow -> Student handoff revision. Earlier causal logs
# omit both fields and retain their original mode-reset behavior.
MODE_FIELDS = frozenset({"student_mode_before", "student_mode"})
OPTIONAL_HANDOFF_FIELDS = ("student_contact_reset", "handoff_contract", "feedback_stage")
REQUIRED_PREDECISION = frozenset(PREDECISION_FIELDS) - MODE_FIELDS - set(OPTIONAL_HANDOFF_FIELDS)
SNAPSHOT_FIELDS = (
    "tick_id",
    "run_uid",
    "decision_anchor_ns",
    "dt_control_s",
    "force_timestamp_ns",
    "force_arrival_timestamp_ns",
    "feedback_received_ns",
    "force_valid",
    "feedback_valid",
    "force_left_N",
    "force_right_N",
    "force_target_effective_N",
    "q_measured_deg",
    "q_prev_sent_deg",
    "phase_before",
    "transition",
    "contact_alignment_before",
    "delta_contact_deg",
)
COLUMNS = (
    "tick_id",
    "phase",
    "student_mode",
    "student_mode_before",
    "event",
    "send_status",
    "observed",
    "window_sha256",
    "history_count",
    "history_reset",
    "feedback_stage",
    "alignment_window",
    "preserved_handoff",
    "logged_rate_deg_s",
    "reproduced_rate_deg_s",
    "rate_difference_deg_s",
    "logged_candidate_deg",
    "reproduced_candidate_deg",
    "candidate_difference_deg",
    "student_error",
)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _require_fields(value, fields, name):
    if not isinstance(value, dict) or not set(fields).issubset(value):
        raise ValueError(f"Missing {name} evidence")


class CausalTraceReplay:
    """Rebuild a bounded history from pre-decision evidence, then apply outcomes."""

    def __init__(self, student, context, *, rate_atol=0.0, candidate_atol=0.0):
        """Keep the loaded CPU model and explicit numerical comparison tolerances."""
        for name, value in (("rate_atol", rate_atol), ("candidate_atol", candidate_atol)):
            if not _finite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        self.student, self.context = student, context
        self.rate_atol, self.candidate_atol = rate_atol, candidate_atol
        self.history = ObservationHistory(student.normalization)
        self.last_tick = None
        self.counts = {
            "ticks": 0,
            "observed_windows": 0,
            "alignment_windows": 0,
            "preserved_handoffs": 0,
            "reproduced_predictions": 0,
            "single_frame_predictions": 0,
            "recorded_error_rows": 0,
        }
        self.max_rate_difference = self.max_candidate_difference = 0.0

    def step(self, row):
        """Return one audit row and its normalized window without creating an action."""
        tick = row["tick_id"]
        if type(tick) is not int or (self.last_tick is not None and tick != self.last_tick + 1):
            raise ValueError("Missing or reordered control tick")
        self.last_tick = tick
        evidence, logged = row.get("student_observation"), row.get("student_prediction")
        record = {key: row.get(key) for key in COLUMNS}
        record.update(observed=False, alignment_window=False, preserved_handoff=False)
        window = None
        holding = False
        if evidence is None:
            expected_observation = (
                row.get("gripper_action_source") is not None
                and row.get("student_mode") in ("shadow", "student")
                and not row.get("student_error")
                and not row.get("student_shadow_error")
            )
            if logged is not None or expected_observation:
                raise ValueError(
                    "Missing pre-decision observation; history cannot be reconstructed by guessing"
                )
        else:
            if row.get("student_mode") not in ("shadow", "student"):
                raise ValueError("Observation recorded outside Shadow/Student mode")
            _require_fields(
                evidence,
                (
                    "contract",
                    "predecision",
                    "context",
                    "checkpoint_sha256",
                    "policy_token",
                    "external_reset",
                    "window_sha256",
                    "count",
                    "reset",
                ),
                "causal observation",
            )
            if (
                evidence["contract"] != CONTRACT
                or evidence["checkpoint_sha256"] != self.student.identity["sha256"]
            ):
                raise ValueError("Observation checkpoint/history contract differs")
            if evidence["context"] != asdict(self.context):
                raise ValueError("Observation context differs from manifest")
            if not isinstance(evidence["policy_token"], str) or not evidence["policy_token"]:
                raise ValueError("Missing explicit policy identity")
            pre = evidence["predecision"]
            _require_fields(pre, REQUIRED_PREDECISION, "pre-decision fields")
            if MODE_FIELDS.intersection(pre) and not MODE_FIELDS.issubset(pre):
                raise ValueError("Incomplete before/after student mode evidence")
            for key in SNAPSHOT_FIELDS:
                if pre[key] != row.get(key):
                    raise ValueError(f"Pre-decision {key} differs from owner snapshot")
            for key in MODE_FIELDS.intersection(pre):
                if pre[key] != row.get(key):
                    raise ValueError(f"Pre-decision {key} differs from owner mode evidence")
            for key in OPTIONAL_HANDOFF_FIELDS:
                if pre.get(key) != row.get(key):
                    raise ValueError(f"Pre-decision {key} differs from owner snapshot")
            external_reset = evidence["external_reset"]
            if external_reset is not None:
                if not isinstance(external_reset, str) or not external_reset:
                    raise ValueError("Invalid external history reset")
                self.history.reset(external_reset)
            packet = observation_packet(pre, self.context, evidence["policy_token"])
            window, state = self.history.observe(packet)
            digest = window_digest(window)
            if (
                type(evidence["count"]) is not int
                or state["count"] != evidence["count"]
                or state["reset"] != evidence["reset"]
                or digest != evidence["window_sha256"]
            ):
                raise ValueError("Reconstructed window/count/reset differs from recorded observation")
            planned_phase = pre["transition"].split("->")[1] if pre["transition"] else pre["phase_before"]
            holding = data.student_decision({**pre, "phase_after": planned_phase})
            stage = logged_feedback_stage(pre)
            record.update(
                observed=window is not None,
                window_sha256=digest,
                history_count=state["count"],
                history_reset=state["reset"],
                alignment_window=window is not None
                and (stage == FeedbackStage.RESET if stage is not None else not holding),
                preserved_handoff=(
                    pre.get("student_mode_before") == "shadow"
                    and pre.get("student_mode") == "student"
                    and pre["event"] == "student_mode"
                    and state["reset"] is None
                    and state["count"] > 1
                ),
            )
            if (
                window is not None
                and holding
                and logged is None
                and not row.get("student_error")
                and not row.get("student_shadow_error")
            ):
                raise ValueError("Missing prediction for an observed holding decision")
        if logged is not None:
            _require_fields(
                logged,
                ("observation_contract", "history_count", "history_reset", "rate_deg_s", "candidate_deg"),
                "prediction",
            )
            if window is None or not holding:
                raise ValueError("Prediction has no valid same-tick holding window")
            if (
                logged["observation_contract"] != CONTRACT
                or type(logged["history_count"]) is not int
                or logged["history_count"] != record["history_count"]
                or logged["history_reset"] != record["history_reset"]
                or not _finite(logged["rate_deg_s"])
                or not _finite(logged["candidate_deg"])
            ):
                raise ValueError("Prediction contract/history/value differs")
            rate, _ = self.student._forward(window)
            candidate = data.position_candidate(evidence["predecision"], rate)
            rate_difference, candidate_difference = (
                rate - logged["rate_deg_s"],
                candidate - logged["candidate_deg"],
            )
            if not _finite(candidate) or not _finite(rate_difference) or not _finite(candidate_difference):
                raise ValueError("Nonfinite replay prediction difference")
            if abs(rate_difference) > self.rate_atol or abs(candidate_difference) > self.candidate_atol:
                raise ValueError(
                    f"Prediction mismatch: rate difference={rate_difference}, candidate difference={candidate_difference}"
                )
            record.update(
                logged_rate_deg_s=logged["rate_deg_s"],
                reproduced_rate_deg_s=rate,
                rate_difference_deg_s=rate_difference,
                logged_candidate_deg=logged["candidate_deg"],
                reproduced_candidate_deg=candidate,
                candidate_difference_deg=candidate_difference,
            )
            self.counts["reproduced_predictions"] += 1
            self.counts["single_frame_predictions"] += record["history_count"] == 1
            self.max_rate_difference = max(self.max_rate_difference, abs(rate_difference))
            self.max_candidate_difference = max(self.max_candidate_difference, abs(candidate_difference))
        # The current window/prediction has already been captured. Outcomes can
        # only affect the next window, including late FAULT and no-observation ticks.
        self.history.finish(row)
        self.counts["ticks"] += 1
        self.counts["observed_windows"] += record["observed"]
        self.counts["alignment_windows"] += record["alignment_window"]
        self.counts["preserved_handoffs"] += record["preserved_handoff"]
        self.counts["recorded_error_rows"] += bool(
            row.get("student_error") or row.get("student_shadow_error")
        )
        return record, window


def replay_causal_trace(
    control, checkpoint, output, *, export_windows=False, rate_atol=0.0, candidate_atol=0.0
):
    """Validate the original bench evidence, reproduce it on CPU, and write a fresh audit directory."""
    control, output = Path(control).resolve(), Path(output).resolve()
    if control.name != CONTROL_FILE:
        raise ValueError(
            "Causal replay requires control.jsonl beside its completed manifest and raw evidence"
        )
    manifest_path = control.with_name(MANIFEST_FILE)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    metadata = manifest.get("metadata", {})
    logged_checkpoint = metadata.get("student_checkpoint", {})
    if logged_checkpoint.get("contract") != CONTRACT or "student_observation_context" not in metadata:
        raise ValueError(
            "Missing causal trace contract; legacy logs cannot be reinterpreted as causal history"
        )
    try:
        context = OwnerObservationContext(**metadata["student_observation_context"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid recorded observation context: {exc}") from exc
    student = CausalRegressionInference(checkpoint)
    if logged_checkpoint.get("sha256") != student.identity["sha256"]:
        raise ValueError("Checkpoint SHA differs from recorded checkpoint")
    replay = CausalTraceReplay(student, context, rate_atol=rate_atol, candidate_atol=candidate_atol)
    validation = validate_trace(control.parent)
    if not validation["valid"]:
        raise ValueError("Native trace validation failed: " + "; ".join(validation["errors"]))
    reserve_output(output, control.parent, {"episodes": [], "excluded_episodes": []})
    report = {
        "contract": CONTRACT,
        "complete": False,
        "matched": False,
        "source": str(control),
        "source_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "source_control": manifest["files"][CONTROL_FILE],
        "source_terminal_state": manifest["terminal_state"],
        "checkpoint": student.identity,
        "context": asdict(context),
        "native_trace_valid": True,
        "rate_atol_deg_s": rate_atol,
        "candidate_atol_deg": candidate_atol,
        "export_windows": export_windows,
        "claim": "Recorded software reproduction only; no counterfactual control, timing or hardware-success claim.",
    }
    write_json(output / "report.json", report)
    stream_hash = hashlib.sha256()
    failed_tick = None
    try:
        with ExitStack() as stack:
            stream = stack.enter_context(control.open("rb"))
            csv_file = stack.enter_context(
                (output / "predictions.csv").open("w", newline="", encoding="utf-8")
            )
            windows_file = (
                stack.enter_context((output / "windows.jsonl").open("w", encoding="utf-8"))
                if export_windows
                else None
            )
            writer = csv.DictWriter(csv_file, COLUMNS)
            writer.writeheader()
            for line in stream:
                stream_hash.update(line)
                row = json.loads(line)
                failed_tick = row["tick_id"]
                if row["run_uid"] != manifest["run_uid"]:
                    raise ValueError("Control run identity differs from manifest")
                record, window = replay.step(row)
                writer.writerow(record)
                if windows_file is not None and row.get("student_observation") is not None:
                    windows_file.write(
                        json.dumps(
                            {
                                "tick_id": row["tick_id"],
                                "window_sha256": record["window_sha256"],
                                "history_count": record["history_count"],
                                "history_reset": record["history_reset"],
                                "window": None if window is None else window.tolist(),
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
        evidence = manifest["files"][CONTROL_FILE]
        if replay.counts["ticks"] != evidence["rows"] or stream_hash.hexdigest() != evidence["sha256"]:
            raise ValueError("Control file changed during replay")
        if manifest_path.read_bytes() != manifest_bytes:
            raise ValueError("Manifest changed during replay")
        if not replay.counts["reproduced_predictions"]:
            raise ValueError("Trace contains no successful causal predictions to verify")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        report.update(error=f"tick {failed_tick}: {exc}", **replay.counts)
        write_json(output / "report.json", report)
        raise ValueError(report["error"]) from exc
    report.update(
        complete=True,
        matched=True,
        **replay.counts,
        max_abs_rate_difference_deg_s=replay.max_rate_difference,
        max_abs_candidate_difference_deg=replay.max_candidate_difference,
    )
    write_json(output / "report.json", report)
    return report
