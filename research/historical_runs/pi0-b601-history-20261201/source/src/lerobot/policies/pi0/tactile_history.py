"""Frozen, single-request native-rate B601 history adapter for the offline π0 probe."""

import numpy as np
import torch
from torch import nn

from lerobot.datasets.sensor_window_selection import SensorWindow

WINDOW_NS = 1_500_000_000
HALF_NS = WINDOW_NS // 2
MAX_GAP_NS = 5_000_000
RECEPTIVE_FIELD = 17
OUTPUT_STRIDE = 4


class NativeForceHistoryEncoder(nn.Module):
    """Encode continuous real samples; an unobserved history has no expert token."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, eps: float, expert_width: int):
        super().__init__()
        self.register_buffer("mean", mean.detach().float().reshape(1, 2))
        self.register_buffer("denominator", std.detach().float().reshape(1, 2) + eps)
        self.conv = nn.Sequential(
            nn.Conv1d(2, 8, kernel_size=9, stride=2),
            nn.SiLU(),
            nn.Conv1d(8, 8, kernel_size=5, stride=2),
            nn.SiLU(),
        )
        # Sixteen pooled force features plus the observed fraction of each 0.75 s bin.
        self.projection = nn.Linear(18, expert_width, bias=False)

    def forward(self, window: SensorWindow, anchor_ns: int) -> torch.Tensor | None:
        times = window.source_timestamp_ns
        valid = (
            window.valid_mask
            & np.isfinite(window.values).all(axis=1)
            & (times > anchor_ns - WINDOW_NS)
            & (times <= anchor_ns)
        )
        indices = np.flatnonzero(valid)
        if len(indices) < RECEPTIVE_FIELD:
            return None
        dt = np.diff(times[indices])
        breaks = (np.diff(indices) != 1) | (np.diff(window.sequence[indices]) != 1) | (dt > MAX_GAP_NS)
        breaks |= dt < 0
        spans = np.split(indices, np.flatnonzero(breaks) + 1)
        if max(map(len, spans)) < RECEPTIVE_FIELD:
            return None

        samples = torch.as_tensor(window.values, device=self.mean.device)
        samples = (samples - self.mean) / self.denominator
        sums = [samples.new_zeros(8), samples.new_zeros(8)]
        counts = [0, 0]
        coverage_ns = [0, 0]
        middle = anchor_ns - HALF_NS
        for span in spans:
            start, stop = int(span[0]), int(span[-1]) + 1
            first, last = int(times[start]), int(times[stop - 1])
            coverage_ns[0] += max(0, min(last, middle) - first)
            coverage_ns[1] += max(0, last - max(first, middle))
            if len(span) < RECEPTIVE_FIELD:
                continue
            # Align from the newest sample; the final convolution always sees the end of the segment.
            start += (len(span) - RECEPTIVE_FIELD) % OUTPUT_STRIDE
            features = self.conv(samples[start:stop].T.unsqueeze(0))[0]
            ends = times[start + RECEPTIVE_FIELD - 1 : stop : OUTPUT_STRIDE]
            early = int(np.searchsorted(ends, middle, side="right"))
            for half, values in enumerate((features[:, :early], features[:, early:])):
                sums[half] = sums[half] + values.sum(dim=1)
                counts[half] += values.shape[1]
        means = [total / max(count, 1) for total, count in zip(sums, counts, strict=True)]
        coverage = samples.new_tensor(coverage_ns) / HALF_NS
        return self.projection(torch.cat([*means, coverage]).unsqueeze(0))
