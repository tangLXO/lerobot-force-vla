"""Offline reproduction of v3a decision boundaries and signed event proposals.

No Owner, driver, grant or hardware connection. The candidate is intentionally
separate from the registered live v2 experiment. All angles are closure-positive.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from lerobot.force_rl.fv05_data import MS, WIRE, Exposure

from .fv04 import TARGET, WIDTH, features
from .fv05_cycle import HOLD_NS, NS
from .fv05_cycle_v3 import Cycle
from .fv05_live import live_features

_TEMPLATE = Exposure(0.4, 5, 650, 0.04, 0.85)
_OFFSETS = _TEMPLATE.offset(np.arange(_TEMPLATE.ticks), 1)


def actor_input(batch, goal):
    """Audit a single 79-vector against the training encoder, including on target switches."""
    x = live_features(batch)
    if x.shape != (1, 79) or x[0, TARGET] != np.float32(goal) or not np.array_equal(x, features(batch)):
        raise ValueError("Unexpected v3a feedback features")
    return x[0]


class Sequence:
    """Process one grasp in decision order, using only observations at the current decision."""

    def __init__(self, cycle: Cycle, contact_ns: int):
        """Reset the physical timebase and event counters once, at first contact."""
        if not isinstance(cycle, Cycle) or not isinstance(contact_ns, Integral) or contact_ns < 0:
            raise ValueError("Expected a registered v3a cycle and contact time")
        self.cycle = cycle
        self.contact = int(contact_ns)
        self.last = None
        self.edges = [self.contact]
        self.stable = None
        self.counts = [0] * len(cycle.events)
        self.deadlines = cycle.deadlines_ns

    def step(self, anchor_ns, x, mean_deg):
        """Calculate a signed offset exactly once, never crossing a target boundary."""
        if not isinstance(anchor_ns, Integral):
            raise ValueError("Expected integer decision time")
        stamp = int(anchor_ns)
        elapsed = stamp - self.contact
        stage = self.cycle.stage(elapsed)
        if (
            (elapsed > 40 * MS if self.last is None else not 0 < stamp - self.last <= 40 * MS)
            or stage > len(self.edges)
            or np.shape(x) != (WIDTH,)
            or not np.isfinite(x).all()
            or not np.isfinite(mean_deg)
            or x[TARGET] != self.cycle.goals[stage]
        ):
            raise ValueError("Missing, reordered or inconsistent v3a decision")
        error = float(x[TARGET]) - (float(x[0]) + float(x[1])) / 2
        if abs(float(x[TARGET + 1]) - error) > 2e-6:
            raise ValueError("Stale force error")
        self.last = stamp
        if stage == len(self.edges):
            self.edges.append(stamp)
            self.stable = None
        edge_age = stamp - self.edges[-1]
        if abs(error) > 0.10:
            self.stable = None
        elif self.stable is None:
            self.stable = stamp
        offset = 0.0
        active = None
        for index, event in enumerate(self.cycle.events):
            if event.stage != stage or self.counts[index] >= _TEMPLATE.ticks:
                continue
            if event.kind == "steady":
                # A conservative offline trigger. The dwell is at decision resolution.
                fire = (
                    edge_age >= NS
                    and self.stable is not None
                    and stamp - self.stable >= 400 * MS
                    and self.deadlines[stage] - elapsed >= 1500 * MS
                )
            else:
                fire = _TEMPLATE.trigger(-error if event.kind == "down" else error, edge_age)
            if fire or self.counts[index]:
                offset = float(event.scale * event.sign * _OFFSETS[self.counts[index]])
                active = index
                self.counts[index] += 1
        return {
            "stage": stage,
            "edge_ns": self.edges[-1],
            "event": active,
            "mean_deg": float(mean_deg),
            "perturb_deg": offset,
            "proposal_deg": float(mean_deg) + offset,
        }


@dataclass(frozen=True)
class Replay:
    """A complete offline trace of the submitted increments and pre-decision inputs."""

    cycle: Cycle
    contact_ns: int
    anchors: np.ndarray
    writes: np.ndarray
    x: np.ndarray
    mean: np.ndarray
    sent: np.ndarray

    def audit(self):
        """Recompute every edge and probe from the beginning, never trusting saved event labels."""
        seq = Sequence(self.cycle, self.contact_ns)
        n = len(self.anchors)
        stop = seq.contact + HOLD_NS
        if (
            not n
            or any(
                a.shape != (n,) or not np.isfinite(a).all()
                for a in (self.anchors, self.writes, self.mean, self.sent)
            )
            or any(a.dtype.kind != "i" for a in (self.anchors, self.writes))
            or self.x.shape != (n, WIDTH)
            or np.any(self.writes < self.anchors)
            or np.any(self.writes >= np.r_[self.anchors[1:], stop])
            or not 0 < stop - int(self.anchors[-1]) <= 40 * MS
        ):
            raise ValueError("Incomplete or unsubmitted v3a trajectory")
        rows = [seq.step(t, x, m) for t, x, m in zip(self.anchors, self.x, self.mean, strict=True)]
        if len(seq.edges) != len(self.cycle.goals) or any(v not in (0, _TEMPLATE.ticks) for v in seq.counts):
            raise ValueError("Skipped stage or interrupted event")
        probe = np.array([row["perturb_deg"] for row in rows])
        if np.abs(probe).sum() > 1.2 + 1e-10:
            raise ValueError("Exceeded grasp exploration budget")
        matched = np.abs(self.sent - self.mean - probe) <= WIRE
        edges = (*seq.edges, stop)
        events = []
        for j, event in enumerate(self.cycle.events):
            indices = np.flatnonzero([row["event"] == j for row in rows])
            if not len(indices):
                events.append({"triggered": False})
                continue
            i = int(indices[0])
            write = int(self.writes[i])
            end = edges[event.stage + 1]
            deltas = {}
            for ms in (100, 200, 400, 1000, "end"):
                k = (
                    int(self.anchors.searchsorted(end)) - 1
                    if ms == "end"
                    else int(self.anchors.searchsorted(write + ms * MS))
                )
                if k < n and self.anchors[k] < end:
                    deltas[ms] = {
                        "delay_ns": int(self.anchors[k]) - write,
                        "delta_left_right_close": (self.x[k, :3] - self.x[i, :3]).tolist(),
                    }
            events.append(
                {
                    "triggered": True,
                    "submitted_as_proposed": bool(matched[indices].all()),
                    "first": i,
                    "start_ns": write - edges[event.stage],
                    "responses": deltas,
                }
            )
        return {
            "edges": edges,
            "reward_edges": (int(self.writes[0]), *edges[1:]),
            "probe": probe,
            "events": events,
            "matched": matched,
        }


@dataclass(frozen=True)
class Member:
    """Independent identity and predeclared matching keys for one training opportunity."""

    trace: Replay
    grasp: str
    pair: str
    route: str
    parent: str
    specimen: str
    placement: str


def pair_window(a: Member, b: Member, *, tolerance_n, tolerance_deg, tolerance_ns):
    """Return common stage-local credit bounds, excluding all secondary interventions.

    The caller must specify matching tolerances before inspecting outcomes. Compare
    decision-visible left/right force, measured angle and command lead at both
    first feedback and the main event. Reject altered actions before or during it.
    """
    keys = ("pair", "route", "parent", "specimen", "placement")
    if (
        not a.grasp
        or not b.grasp
        or a.grasp == b.grasp
        or any(not getattr(a, k) or getattr(a, k) != getattr(b, k) for k in keys)
        or a.trace.cycle.opposite() != b.trace.cycle
        or not all(np.isfinite(t) and t >= 0 for t in (tolerance_n, tolerance_deg, tolerance_ns))
    ):
        raise ValueError("Mismatched v3a pair or tolerance")
    stage = a.trace.cycle.events[0].stage
    inputs, starts, stops = [], [], []
    for m in (a, b):
        audit = m.trace.audit()
        main = audit["events"][0]
        end = audit["edges"][stage + 1]
        if not main["triggered"] or not audit["matched"][m.trace.anchors < end].all():
            raise ValueError("Untriggered or modified primary trajectory")
        inputs.append(m.trace.x[[0, main["first"]], :4])
        starts.append(main["start_ns"])
        stops.append(end - audit["edges"][stage])
    if (
        np.any(np.abs(inputs[0] - inputs[1]) > [tolerance_n, tolerance_n, tolerance_deg, tolerance_deg])
        or abs(starts[0] - starts[1]) > tolerance_ns
        or max(starts) >= min(stops)
    ):
        raise ValueError("Incomparable main-event intervals or start states")
    return stage, max(starts), min(stops)
