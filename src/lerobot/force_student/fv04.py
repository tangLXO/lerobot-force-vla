"""Single-target feedback, using the same causal features for recordings, simulation and Owner."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .model import make_mlp_head
from .multiscale_feedback import FeedbackBatch, _available_force, _eligible, _ends, _ordered, _trend
from .portable_feedback import FeedbackContract

CONTRACT = "b601.fv04.delta/1"
INPUT = "fv04.native.200ms.8x25/1"
NORMALIZATION = "fv04.masked_train_std/1"
SHARED = "fv04.shared_angle_scale/2"
RELATIVE = "fv04.shared_angle_scale_mask_q/3"
ABLATIONS = ("MLP-Delta", "MLP-NoDiff", "MLP-HistoryNoDiff")
UNIT = "delta_deg_per_decision"
METHODS = ("MLP-Current", "MLP-Summary", "MLP-History", "GRU-Late", "GRU-Early")
CURRENT = (
    "left_N",
    "right_N",
    "measured_close_deg",
    "lead_deg",
    "dt_s",
    "force_age_s",
    "position_age_s",
    "command_age_s",
    "target_N",
    "error_N",
)
SUMMARY = (
    "trend_L_20",
    "trend_R_20",
    "trend_valid",
    "prev_diff_L",
    "prev_diff_R",
    "prev_valid",
    "span_L",
    "span_R",
    "span_force_valid",
    "span_q",
    "span_q_valid",
    "span_u",
    "span_u_valid",
)
BIN = (
    "relative_L",
    "relative_R",
    "force_valid",
    "relative_q",
    "position_valid",
    "relative_u",
    "command_valid",
)
N_CURRENT = len(CURRENT)
N_STATE = N_CURRENT + len(SUMMARY)
WIDTH = N_STATE + 8 * len(BIN)
COLUMNS = CURRENT + SUMMARY + tuple(f"bin_{i}.{k}" for i in range(8) for k in BIN)
TARGET = CURRENT.index("target_N")
# Continuous slots and the support bit which makes them observable. All absent values are zero
# after normalization. A missing previous observation is not a zero change in force.
GROUPS = tuple(
    (N_CURRENT + i, N_CURRENT + j)
    for i, j in ((0, 2), (1, 2), (3, 5), (4, 5), (6, 8), (7, 8), (9, 10), (11, 12))
) + tuple((s + i, s + j) for s in range(N_STATE, WIDTH, 7) for i, j in ((0, 2), (1, 2), (3, 4), (5, 6)))
MAX_AGE_MS = (50, 50, 60)


def _change(values, valid):
    first, last = _ends(values, valid)
    supported = valid.sum(1) > 1
    diff = (last - first).reshape(len(values), -1)
    return np.column_stack((np.where(supported[:, None], diff, 0), supported))


def _age(clock, valid, anchor, limit_ms):
    # Subtract on the integer host clock first; a float32 absolute timestamp loses milliseconds.
    _, last = _ends(clock - anchor[:, None], valid)
    if not np.all(np.isfinite(last) & (-last <= limit_ms * 1_000_000) & (last <= 0)):
        raise ValueError("A required current source is absent or stale")
    return -last * 1e-9


def features(b: FeedbackBatch) -> np.ndarray:
    """One row per decision. Each history row must be ordered by measurement, then sequence."""
    anchor = b.anchor_ns
    fm = _available_force(b.force, b.force_time_ns, b.force_arrival_ns, b.force_mask, anchor)
    fm &= b.force_time_ns <= b.force_arrival_ns
    pm = _eligible(b.position_time_ns, b.position_mask, anchor, 200) & np.isfinite(b.position)
    cm = _eligible(b.command_time_ns, b.command_mask, anchor, 200) & np.isfinite(b.command)
    f, q, u = b.force_now, b.measured_close_deg, b.prev_command_close_deg
    ages = [
        _age(ts, valid, anchor, age)
        for ts, valid, age in zip(
            (b.force_time_ns, b.position_time_ns, b.command_time_ns), (fm, pm, cm), MAX_AGE_MS, strict=True
        )
    ]
    for x, mask, now in ((b.force, fm, f), (b.position, pm, q), (b.command, cm, u)):
        if not np.allclose(_ends(x, mask)[1], now, atol=2e-6, rtol=1e-7):
            raise ValueError("Current reading disagrees with latest eligible source")
    if np.any((b.dt_s <= 0) | (b.dt_s > 0.060) | (b.target_n <= 0)):
        raise ValueError("Positive single target and valid decision interval required")
    current = np.column_stack((f, q, u - q, b.dt_s, *ages, b.target_n, b.target_n - f.astype(float).mean(1)))
    prev = b.previous_anchor_ns
    if prev is None:
        raise ValueError("Supply previous decision stamp, or -1 at cold start")
    if np.any(prev >= anchor):
        raise ValueError("Invalid previous decision")
    pmask = fm & (b.force_time_ns <= prev[:, None]) & (b.force_arrival_ns <= prev[:, None])
    pmask &= (prev[:, None] - b.force_time_ns <= MAX_AGE_MS[0] * 1_000_000) & (
        (anchor - prev)[:, None] <= 60_000_000
    )
    _, old_force = _ends(b.force, pmask)
    ok = pmask.any(1)
    trend = _trend(b, fm)
    summary = np.column_stack(
        (
            trend,
            np.where(ok[:, None], f - old_force, 0),
            ok,
            _change(b.force, fm),
            _change(b.position, pm),
            _change(b.command, cm),
        )
    )
    ordered = np.concatenate(
        [
            _ordered(x, m, t, anchor, v).reshape(len(anchor), 8, -1)
            for x, m, t, v in (
                (b.force, fm, b.force_time_ns, f),
                (b.position, pm, b.position_time_ns, q),
                (b.command, cm, b.command_time_ns, u),
            )
        ],
        axis=2,
    )
    data = np.column_stack((current, summary, ordered.reshape(len(anchor), -1))).astype("f4")
    if data.shape != (len(anchor), WIDTH) or not np.isfinite(data).all():
        raise ValueError("Malformed feedback input")
    return data


@dataclass(frozen=True)
class Scales:
    """Fit solely on training rows. Mask bits are always identity-transformed."""

    mean: torch.Tensor
    std: torch.Tensor
    offset: float
    scale: float

    @classmethod
    def fit(cls, x, y, *, normalization=NORMALIZATION):
        """Estimate location and scale without using padding or validation rows."""
        values = np.asarray(x, dtype=float).copy()
        targets = np.asarray(y, dtype=float)
        if (
            not len(values)
            or values.shape != (len(targets), WIDTH)
            or not np.isfinite(values).all()
            or not np.isfinite(targets).all()
        ):
            raise ValueError("Missing or invalid training data")
        mean, sd = values.mean(0), values.std(0)
        # Avoid amplifying sub-ms clock jitter or a constant simulator age on other workloads.
        sd[4:8] = np.maximum(sd[4:8], 0.01)
        for i, j in GROUPS:
            supported = values[values[:, j] == 1, i]
            mean[i], sd[i] = (supported.mean(), supported.std()) if len(supported) else (0.0, 1.0)
            mean[j], sd[j] = 0, 1
        if normalization in (SHARED, RELATIVE):
            # The last 25 ms may contain one or two real packets. With one packet the centered
            # displacement is exactly zero, irrespective of a motor's speed. Share a physical scale
            # across bins so a different host phase does not amplify a second packet by 1000x.
            for offset in (3, 5):
                indices = np.arange(N_STATE + offset, WIDTH, len(BIN))
                pooled = values[:, indices][values[:, indices + 1] == 1]
                if not len(pooled) or pooled.std() < 1e-4:
                    raise ValueError("Cannot estimate an observed motion scale")
                sd[indices] = pooled.std()
        elif normalization != NORMALIZATION:
            raise ValueError("Unknown FV04 scales")
        return cls(
            torch.tensor(mean, dtype=torch.float32),
            torch.tensor(np.maximum(sd, 1e-4), dtype=torch.float32),
            float(targets.mean()),
            max(float(targets.std()), 1e-5),
        )


class FeedbackNet(nn.Module):
    """Action-only version of the ContactFeedbackGRU encoder/readout, with matched MLP input slots."""

    def __init__(self, method: str, scales: Scales, *, normalization=NORMALIZATION):
        """Use identical widths and paired initializations within each ablation."""
        super().__init__()
        if method not in METHODS + ABLATIONS or normalization not in (NORMALIZATION, SHARED, RELATIVE):
            raise ValueError("Unknown FV04 feedback method")
        self.method = method
        self.normalization = normalization
        self.register_buffer("mean", scales.mean.clone())
        self.register_buffer("std", scales.std.clone())
        self.register_buffer("offset", torch.tensor(scales.offset, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scales.scale, dtype=torch.float32))
        gate = torch.ones(WIDTH)
        if normalization == RELATIVE:
            # Paired ablation. Retain physical lead, motion and all timestamps.
            gate[CURRENT.index("measured_close_deg")] = 0
        if method == "MLP-Current":
            gate[N_CURRENT:] = 0
        elif method in ("MLP-Summary", "MLP-NoDiff"):
            gate[N_STATE:] = 0
        elif method == "MLP-Delta":
            gate[N_CURRENT:] = 0
            gate[N_CURRENT + 3 : N_CURRENT + 6] = 1
        if method in ("MLP-NoDiff", "MLP-HistoryNoDiff"):
            gate[N_CURRENT + 3 : N_CURRENT + 6] = 0
        self.register_buffer("gate", gate, persistent=False)
        support = torch.arange(WIDTH)
        for i, j in GROUPS:
            support[i] = j
        self.register_buffer("support", support, persistent=False)
        self.register_buffer("has_support", support != torch.arange(WIDTH), persistent=False)
        # Same initializations within each paired comparison. No dormant dynamics head in the optimizer.
        self.history = nn.GRU(len(BIN) + 1, 32, batch_first=True) if method.startswith("GRU") else None
        self.action = make_mlp_head(N_STATE + 32 if self.history is not None else WIDTH)

    def normalize(self, x):
        """Suppress unavailable or disallowed inputs after fitting training-only statistics."""
        present = torch.where(self.has_support, x.index_select(1, self.support), 1.0)
        return ((x - self.mean) / self.std) * present * self.gate

    def context(self, z):
        """Late never presents a target or force error to the recurrent layer."""
        bins = z[:, N_STATE:].reshape(-1, 8, len(BIN))
        valid = bins[:, :, [2, 4, 6]].amax(-1)
        goals = z[:, TARGET, None] * valid if self.method == "GRU-Early" else torch.zeros_like(valid)
        return self.history(torch.cat((bins, goals.unsqueeze(-1)), dim=-1))[1][0]

    def normalized_action(self, z):
        """Decode the unrolled or recurrent representation in standardized action space."""
        v = z if self.history is None else torch.cat((self.context(z), z[:, :N_STATE]), dim=1)
        return self.action(v).squeeze(-1)

    def forward(self, x):
        """Return degrees per decision, positive toward closure."""
        return self.normalized_action(self.normalize(x)) * self.scale + self.offset

    @torch.inference_mode()
    def predict(self, x):
        """Run a checked CPU batch under inference mode."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != WIDTH or not np.isfinite(x).all():
            raise ValueError("Non-finite or incompatible FV04 features")
        return self(torch.from_numpy(x)).numpy()

    def predict_batch(self, b):
        """Encode time-stamped observations without a mutable recurrent state."""
        return self.predict(features(b))


def specification(method, normalization=NORMALIZATION):
    """Describe the required physical units and exact feature order."""
    return {
        "schema": CONTRACT,
        "input_version": INPUT,
        "normalization": normalization,
        "method": method,
        "unit": UNIT,
        "columns": list(COLUMNS),
        "sign": "positive_close",
        "force": "mean_bilateral_normal_N",
        "history_ms": 200,
        "max_ages_ms": list(MAX_AGE_MS),
    }


def load_policy(path):
    """Reject a missing unit, reordered features, mismatched version or nonphysical normalization."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    spec = saved["specification"]
    method = spec["method"]
    norm = spec.get("normalization")
    if (
        norm not in (NORMALIZATION, SHARED, RELATIVE)
        or spec != specification(method, norm)
        or method not in METHODS + ABLATIONS
    ):
        raise ValueError("Incompatible feedback, normalization or action contract")
    state = saved["model"]
    if (
        not all(torch.isfinite(v).all() for v in state.values())
        or (state["std"] <= 0).any()
        or state["scale"] <= 0
    ):
        raise ValueError("Invalid weights or normalization")
    scales = Scales(state["mean"], state["std"], float(state["offset"]), float(state["scale"]))
    net = FeedbackNet(method, scales, normalization=norm)
    net.load_state_dict(state, strict=True)
    return net.eval(), FeedbackContract(CONTRACT, UNIT), saved["provenance"]
