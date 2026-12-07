"""Decision-time physical history and an action-conditioned, backbone-independent response head."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .multiscale_feedback import _ordered, ordered_force_history

MS = 1_000_000
HORIZONS_MS = (20, 100, 200)
OUTPUTS = ("delta_left_N", "delta_right_N", "delta_measured_close_deg")


@dataclass(frozen=True)
class Samples:
    """Chronological independent source events. Values are SI force or closure-positive motor degrees."""

    source_ns: np.ndarray
    available_ns: np.ndarray
    value: np.ndarray

    def __post_init__(self):
        """Require both clocks and a finite vector for each retained event."""
        if self.source_ns.dtype.kind not in "iu" or self.available_ns.dtype.kind not in "iu":
            raise ValueError("Use integer host-monotonic nanoseconds")
        if self.source_ns.ndim != 1 or self.available_ns.shape != self.source_ns.shape:
            raise ValueError("Each source event needs its own availability clock")
        if self.value.ndim != 2 or len(self.value) != len(self.source_ns):
            raise ValueError("Values must have shape [events, channels]")
        if np.any(self.source_ns[1:] < self.source_ns[:-1]) or np.any(self.available_ns < self.source_ns):
            raise ValueError("Unordered source clock or availability before measurement")
        if not np.isfinite(self.value).all():
            raise ValueError("Filter invalid events before constructing Samples")

    def history(self, decision_ns, start_ns):
        """Return observed events since the boundary in the preceding 200 ms."""
        lo = self.source_ns.searchsorted(max(start_ns, decision_ns - 200 * MS + 1))
        hi = self.source_ns.searchsorted(decision_ns, side="right")
        indices = np.arange(lo, hi)
        return indices[self.available_ns[indices] <= decision_ns]

    def nearest(self, target_ns):
        """Measurement nearest the scoring time. Earlier wins ties. Only for constructing labels."""
        if not len(self.source_ns):
            return None
        k = int(self.source_ns.searchsorted(target_ns))
        return min(
            {max(0, k - 1), min(k, len(self.source_ns) - 1)},
            key=lambda j: (abs(int(self.source_ns[j]) - target_ns), j),
        )


@dataclass(frozen=True)
class PhysicalHistory:
    """Model inputs plus the physical reference used to construct delta labels, never model features."""

    bins: np.ndarray  # [8, 7]: dFL, dFR, validF, dq, validQ, du, validU
    state: np.ndarray  # FL, FR, successful reference minus measured angle, three ages in seconds, q/180°
    baseline: np.ndarray  # FL, FR, measured angle
    reference_deg: float
    force_trend_n_s: np.ndarray  # Last 20 ms, for matching and the simple extrapolation baseline only.


def encode_history(
    force: Samples,
    position: Samples,
    command: Samples,
    *,
    decision_ns: int,
    start_ns: int,
    max_age_ms: tuple[float, float, float],
) -> PhysicalHistory:
    """Use only valid, already available events in this grasp. The current candidate is a separate input."""
    if (
        start_ns > decision_ns
        or len(max_age_ms) != 3
        or not all(np.isfinite(a) and a > 0 for a in max_age_ms)
    ):
        raise ValueError("Invalid history boundary or source freshness")
    if (force.value.shape[1], position.value.shape[1], command.value.shape[1]) != (2, 1, 1):
        raise ValueError("Expected two forces, one measured angle and one submitted reference")
    anchor = np.array([decision_ns], dtype=np.int64)
    sources = (force, position, command)
    bins, latest, ages = [], [], []
    trend = np.full(2, np.nan)
    for index, (stream, maximum) in enumerate(zip(sources, max_age_ms, strict=True)):
        selected = stream.history(decision_ns, start_ns)
        if not len(selected) or decision_ns - stream.source_ns[selected[-1]] > maximum * MS:
            raise ValueError(f"Missing or stale current {('force', 'position', 'command')[index]}")
        values = stream.value[selected][None]
        times = stream.source_ns[selected][None]
        valid = np.ones(times.shape, dtype=bool)
        current = values[:, -1]
        if index == 0:
            ordered = ordered_force_history(
                values, times, stream.available_ns[selected][None], valid, anchor, current
            )
            recent = np.flatnonzero(times[0] > decision_ns - 20 * MS)
            if len(recent) >= 2 and times[0, recent[-1]] > times[0, recent[0]]:
                trend = (current[0] - values[0, recent[0]]) * (1e9 / (times[0, -1] - times[0, recent[0]]))
        else:
            ordered = _ordered(values, valid, times, anchor, current)
        bins.append(ordered.reshape(8, -1))
        latest.append(current[0])
        ages.append((decision_ns - int(times[0, -1])) / 1e9)
    fingers, measured, reference = latest
    return PhysicalHistory(
        np.column_stack(bins).astype("f4"),
        np.array([*fingers, reference[0] - measured[0], *ages, measured[0] / 180.0], dtype="f4"),
        np.array([*fingers, measured[0]], dtype=float),
        float(reference[0]),
        trend,
    )


class ContactResponse(nn.Module):
    """P1/P2 share the same GRU and readout shape. A scalar candidate specifies a step then hold."""

    def __init__(self, action_conditioned: bool, hidden_size: int = 16):
        """Keep identical capacity in the two action ablations."""
        super().__init__()
        self.action_conditioned = action_conditioned
        self.history = nn.GRU(7, hidden_size, batch_first=True)
        self.response = nn.Sequential(
            nn.Linear(hidden_size + 7 + 1, 32), nn.SiLU(), nn.Linear(32, len(HORIZONS_MS) * len(OUTPUTS))
        )

    def encode(self, bins):
        """Per-grasp tactile and kinematic context independent of both candidate and language goal."""
        _, hidden = self.history(bins)
        return hidden[0]

    def from_context(self, context, state, candidate_delta_deg):
        """Read out three physical deltas at each requested horizon."""
        action = candidate_delta_deg.reshape(-1, 1)
        if not self.action_conditioned:
            action = torch.zeros_like(action)
        features = torch.cat((context, state, action), dim=1)
        return self.response(features).reshape(-1, len(HORIZONS_MS), len(OUTPUTS))

    def forward(self, bins, state, candidate_delta_deg):
        """Encode once and predict the response to the supplied action condition."""
        return self.from_context(self.encode(bins), state, candidate_delta_deg)


def load_response(checkpoint):
    """Load once on CPU. The returned predictor scores multiple alternatives without rebuilding history."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["schema"] != "b601.response.probes/1" or tuple(saved["outputs"]) != OUTPUTS:
        raise ValueError("Incompatible response checkpoint")
    model = ContactResponse(saved["action_conditioned"])
    model.load_state_dict(saved["model"])
    model.eval()
    horizons = tuple(saved["evaluated_horizons_ms"])
    if not horizons or not set(horizons) <= set(saved["trained_horizons_ms"]) <= set(HORIZONS_MS):
        raise ValueError("Invalid trained/evaluated response horizons")

    @torch.inference_mode()
    def predict(history: PhysicalHistory, candidates_deg):
        candidates = torch.as_tensor(candidates_deg, dtype=torch.float32).reshape(-1)
        if not len(candidates) or not candidates.isfinite().all():
            raise ValueError("Provide finite closure-positive candidate increments")
        z = model.encode(torch.from_numpy(history.bins)[None])
        values = model.from_context(
            z.expand(len(candidates), -1),
            torch.from_numpy(history.state).expand(len(candidates), -1),
            candidates,
        )
        return z[0].numpy(), {ms: values[:, HORIZONS_MS.index(ms)].numpy() for ms in horizons}

    return predict


class ContactFeedbackGRU(nn.Module):
    """Same BC action generator for C3/C4/C5. Only C5 backpropagates the joint response loss."""

    def __init__(self):
        """Share a physical encoder between BC and the optional supervised response task."""
        super().__init__()
        self.dynamics = ContactResponse(action_conditioned=True)
        self.action = nn.Sequential(
            nn.Linear(self.dynamics.history.hidden_size + 7 + 1, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, bins, state, target_n):
        """Return a closure-positive change to the last successful reference, in degrees per decision."""
        context = self.dynamics.encode(bins)
        return self.action(torch.cat((context, state, target_n.reshape(-1, 1)), dim=1)).squeeze(1)

    def auxiliary(self, bins, state, registered_candidate_deg):
        """Predict physical outcomes without giving the reference force to the response head."""
        return self.dynamics(bins, state, registered_candidate_deg)
