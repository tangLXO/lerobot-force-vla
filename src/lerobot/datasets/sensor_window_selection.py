#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Bounded causal window reduction independent of disk layout and caching."""

import math
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate

import numpy as np
import pyarrow as pa


@dataclass(frozen=True)
class SensorWindow:
    """Values and causal provenance for one native or dense stream window."""

    values: np.ndarray
    valid_mask: np.ndarray
    target_timestamp_ns: np.ndarray
    source_timestamp_ns: np.ndarray
    sequence: np.ndarray
    age_ns: np.ndarray

    def as_dict(self):
        return {
            name: getattr(self, name)
            for name in (
                "values",
                "valid_mask",
                "target_timestamp_ns",
                "source_timestamp_ns",
                "sequence",
                "age_ns",
            )
        }


def finite_number(name, value, *, allow_zero=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0
        or (value == 0 and not allow_zero)
    ):
        raise ValueError(f"{name} must be finite and {'non-negative' if allow_zero else 'positive'}.")


def dense_grid(anchor: int, duration_ms: float, target_hz: float) -> np.ndarray:
    """Round relative rational offsets, preserving even very large integer anchors."""
    finite_number("duration_ms", duration_ms)
    finite_number("target_hz", target_hz)
    rate = Fraction(str(target_hz))
    length = math.ceil(Fraction(str(duration_ms)) * rate / 1000)
    period_ns = 1_000_000_000 / rate
    return np.asarray(
        [int(anchor) - round(k * period_ns) for k in range(length - 1, -1, -1)],
        dtype=np.int64,
    )


def empty_window(targets: np.ndarray, feature_count: int) -> SensorWindow:
    length = len(targets)
    return SensorWindow(
        np.zeros((length, feature_count), dtype=np.float32),
        np.zeros(length, dtype=bool),
        targets,
        np.full(length, -1, dtype=np.int64),
        np.full(length, -1, dtype=np.int64),
        np.full(length, -1, dtype=np.int64),
    )


def _sample_columns(batch: pa.RecordBatch, feature_names: list[str]):
    """Keep incomplete native rows, but zero their values and prevent dense selection."""
    timestamp = batch.column("timestamp_ns").to_numpy()
    available = np.maximum(timestamp, batch.column("arrival_timestamp_ns").to_numpy())
    sequence = batch.column("sequence").to_numpy()
    semantic = batch.column("values")
    complete = semantic.is_valid().to_numpy(zero_copy_only=False)
    values = np.empty((batch.num_rows, len(feature_names)), dtype=np.float32)
    for column, name in enumerate(feature_names):
        array = semantic.field(name)
        if array.null_count:
            complete &= array.is_valid().to_numpy(zero_copy_only=False)
        values[:, column] = array.to_numpy(zero_copy_only=False)
    values[~complete] = 0
    valid = complete & batch.column("is_valid").to_numpy(zero_copy_only=False)
    return timestamp, available, sequence, valid, values


def native_windows(
    batches: Iterable[pa.RecordBatch],
    ranges: list[tuple[int, int]],
    feature_names: list[str],
    start_sequence: int,
) -> list[SensorWindow]:
    """Split the union of equal-duration, inclusive ranges, keeping file order."""
    try:
        starts, ends = np.asarray(ranges, dtype=np.int64).T
    except OverflowError:
        # A request can extend beyond int64 even though all stored samples fit.
        starts, ends = np.asarray(ranges, dtype=object).T
    sorted_starts, sorted_ends = np.sort(starts), np.sort(ends)
    chunks = []
    for batch in batches:
        timestamp, available, sequence, valid, values = _sample_columns(batch, feature_names)
        # Equal-duration windows have the same start and end order. Each sample
        # belongs to the requests in [first, stop), even if it arrived late.
        first = sorted_ends.searchsorted(available)
        stop = sorted_starts.searchsorted(timestamp, side="right")
        keep = (first < stop) & (sequence >= start_sequence)
        if keep.any():
            chunks.append((timestamp[keep], available[keep], sequence[keep], valid[keep], values[keep]))

    if not chunks:
        return [empty_window(np.empty(0, dtype=np.int64), len(feature_names)) for _ in ranges]
    timestamp, available, sequence, valid, values = map(np.concatenate, zip(*chunks, strict=True))
    if (timestamp[1:] >= timestamp[:-1]).all() and (available[1:] >= available[:-1]).all():
        selections = map(slice, timestamp.searchsorted(starts), available.searchsorted(ends, side="right"))
    else:
        selections = ((timestamp >= start) & (available <= end) for start, end in ranges)

    result = []
    for index in selections:
        times = timestamp[index].copy()
        result.append(
            SensorWindow(
                values=values[index].copy(),
                valid_mask=valid[index].copy(),
                target_timestamp_ns=times.copy(),
                source_timestamp_ns=times,
                sequence=sequence[index].copy(),
                age_ns=np.zeros(len(times), dtype=np.int64),
            )
        )
    return result


def reduce_candidates(
    window: SensorWindow,
    batch: pa.RecordBatch,
    feature_names: list[str],
    max_age_ns: int,
    start_sequence: int,
    *,
    candidate_block=4096,
    grid_block=4096,
) -> None:
    """Find the greatest eligible (measurement timestamp, sequence) per grid point."""
    for begin in range(0, batch.num_rows, candidate_block):
        chunk = batch.slice(begin, candidate_block)
        timestamp, available, sequence, valid, values = _sample_columns(chunk, feature_names)
        order = np.lexsort((sequence, timestamp))
        order = order[valid[order] & (sequence[order] >= start_sequence)]
        if not len(order):
            continue
        # ready[i] is the earliest time candidate i OR any better candidate is available.
        # The last ready rank therefore wins even when measurement and arrival order differ.
        ready = np.minimum.accumulate(available[order[::-1]])[::-1]
        latest = min(np.iinfo(np.int64).max, int(timestamp[order[-1]]) + max_age_ns)
        grid_positions = np.flatnonzero(
            (window.target_timestamp_ns >= ready[0]) & (window.target_timestamp_ns <= latest)
        )
        for grid_begin in range(0, len(grid_positions), grid_block):
            positions = grid_positions[grid_begin : grid_begin + grid_block]
            targets = window.target_timestamp_ns[positions]
            winners = order[np.searchsorted(ready, targets, side="right") - 1]
            # If the newest available measurement expired, all older ones expired too.
            # Nonnegative differences can span the full unsigned 64-bit range.
            ages = (targets - timestamp[winners]).view(np.uint64)
            better = (ages <= max_age_ns) & (
                ~window.valid_mask[positions]
                | (timestamp[winners] > window.source_timestamp_ns[positions])
                | (
                    (timestamp[winners] == window.source_timestamp_ns[positions])
                    & (sequence[winners] > window.sequence[positions])
                )
            )
            positions, winners = positions[better], winners[better]
            window.values[positions] = values[winners]
            window.valid_mask[positions] = True
            window.source_timestamp_ns[positions] = timestamp[winners]
            window.sequence[positions] = sequence[winners]
            window.age_ns[positions] = ages[better]


def candidate_row_groups(
    parquet, lower_ns: int, upper_ns: int, start_sequence: int, *, valid_only=True, ranges=None
) -> list[int]:
    """Prune a range union in one footer pass without assuming measurement order."""
    intervals = [(lower_ns, upper_ns)] if ranges is None else sorted(ranges)
    starts = [lower for lower, _ in intervals]
    ends = list(accumulate((upper for _, upper in intervals), max))
    columns = {
        name: parquet.schema.names.index(name)
        for name in ("timestamp_ns", "arrival_timestamp_ns", "sequence", "is_valid")
    }

    def stats(metadata, name):
        value = metadata.column(columns[name]).statistics
        return value if value is not None and value.has_min_max else None

    groups = []
    for group in range(parquet.num_row_groups):
        metadata = parquet.metadata.row_group(group)
        # Of all ranges starting before the last measurement, only the furthest
        # end matters. Skip unrelated groups before fetching their other statistics.
        timestamp = stats(metadata, "timestamp_ns")
        stop = bisect_right(starts, timestamp.max) if timestamp is not None else len(starts)
        if not stop or (timestamp is not None and timestamp.min > ends[stop - 1]):
            continue
        arrival = stats(metadata, "arrival_timestamp_ns")
        if arrival is not None and arrival.min > ends[stop - 1]:
            continue
        sequence = stats(metadata, "sequence")
        if sequence is not None and sequence.max < start_sequence:
            continue
        valid = stats(metadata, "is_valid") if valid_only else None
        if valid is None or valid.max:
            groups.append(group)
    return groups
