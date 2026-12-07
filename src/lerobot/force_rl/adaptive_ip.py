"""Use the stage 9A local response estimator with the existing I-P proposal."""

import json
import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from lerobot.force_student.contact_response import MS


@dataclass(frozen=True)
class AdaptiveIPConfig:
    """Frozen development-side thresholds and bounded gain multiplier."""

    source: str
    calibration_id: str
    reference_n_per_deg: float
    excitation_deg: float
    contact_floor_n: float
    min_multiplier: float
    max_multiplier: float
    expiry_ms: float

    def __post_init__(self):
        """Check numerical bounds before constructing an estimator."""
        limits = (
            self.reference_n_per_deg,
            self.excitation_deg,
            self.contact_floor_n,
            self.min_multiplier,
            self.max_multiplier,
            self.expiry_ms,
        )
        if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in limits):
            raise ValueError("Adaptive I-P requires positive finite calibration values")
        if (
            not isinstance(self.calibration_id, str)
            or not self.calibration_id.strip()
            or not self.min_multiplier <= 1 <= self.max_multiplier
        ):
            raise ValueError("Give the development calibration ID and a gain range that includes 1")


class AdaptiveIP:
    """Adapt I and P together only with measured and commanded excitation."""

    def __init__(self, config, estimate_slope):
        """Start without evidence from a previous contact."""
        self.config = config
        self.estimate_slope = estimate_slope
        self.reset()

    @classmethod
    def load(cls, path, *, hardware, estimate_slope):
        """Load the selected calibration and check its origin for B601."""
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data.pop("schema", None) != "b601.adaptive_ip/1":
            raise ValueError("Unknown adaptive I-P calibration")
        config = AdaptiveIPConfig(**data)
        if hardware and config.source != "onsite_development":
            raise ValueError("Physical adaptive I-P requires separate development-contact calibration")
        if estimate_slope is None:
            raise ValueError("The independent bench must supply its calibrated causal response estimator")
        return cls(config, estimate_slope)

    def reset(self):
        """Clear the estimate and histories at each independent trial."""
        self.position = deque(maxlen=32)
        self.command = deque(maxlen=32)
        self.slope = None
        self.estimated_at = None

    def commit(self, timestamp_ns, angle_deg):
        """Remember a successfully submitted reference at its receipt time."""
        self.command.append((timestamp_ns, angle_deg))

    def propose(self, row, proposal, observation):
        """Scale the current I and P increments using observable contact motion."""
        inputs, settings = proposal.inputs, self.config
        anchor = inputs.now_ns
        if not self.position or inputs.joint_received_ns > self.position[-1][0]:
            self.position.append((inputs.joint_received_ns, inputs.q_measured_deg))
        cutoff = anchor - 200 * MS
        for stream in (self.position, self.command):
            while stream and stream[0][0] < cutoff:
                stream.popleft()
        commands = [q for t, q in self.command if t <= anchor]
        positions = [(t, q) for t, q in self.position if t <= anchor]
        if len(positions) >= 6 and len(commands) >= 2:
            clock, angles = (np.array([column]) for column in zip(*positions, strict=True))
            travel = angles[0, -1] - angles[0, 0]
            if (commands[-1] - commands[0]) * np.sign(travel) >= settings.excitation_deg:
                f = observation.history
                valid, estimate = self.estimate_slope(
                    f[None, :, :2],
                    ((f[:, -1] > 0) & (observation.timestamps_ns >= cutoff))[None, :],
                    observation.timestamps_ns[None, :],
                    observation.arrival_timestamps_ns[None, :],
                    angles,
                    np.ones(angles.shape, dtype=bool),
                    clock,
                    [row["close_sign"]],
                    settings.excitation_deg,
                    settings.contact_floor_n,
                )[0]
                if valid and math.isfinite(estimate) and estimate > 0:
                    self.slope, self.estimated_at = float(estimate), anchor
        usable = self.estimated_at is not None and anchor - self.estimated_at <= settings.expiry_ms * MS
        multiplier = (
            min(
                settings.max_multiplier,
                max(settings.min_multiplier, settings.reference_n_per_deg / self.slope),
            )
            if usable
            else 1.0
        )
        delta_i, delta_p = proposal.delta_i_deg * multiplier, proposal.delta_p_deg * multiplier
        delta = delta_i + delta_p + proposal.delta_contact_deg + proposal.delta_setpoint_deg
        values = {
            "q_candidate_deg": inputs.q_prev_sent_deg + row["close_sign"] * delta,
            "u_raw_deg_s": delta / inputs.dt_control_s,
            "delta_raw_deg": delta,
            "delta_i_deg": delta_i,
            "delta_p_deg": delta_p,
            "tracking_tag": "adaptive_ip",
        }
        row.update(values, gripper_action_source="adaptive_ip", controller_algorithm="adaptive_ip")
        row["adaptive_ip"] = {"slope_n_per_deg": self.slope, "usable": usable, "multiplier": multiplier}
        return replace(proposal, **values)
