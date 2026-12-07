"""Bounded, object-balanced experience replay for a single reward contract."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch

from .model import PolicyInput, _arrays

REPLAY_SCHEMA = "force_rl_replay_v2"


@dataclass(frozen=True, eq=False)
class _StoredObservation:
    tensors: tuple[torch.Tensor, torch.Tensor]
    history: np.ndarray = field(init=False)
    state: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        for name, tensor in zip(("history", "state"), self.tensors, strict=True):
            array = tensor.numpy()
            array.flags.writeable = False
            object.__setattr__(self, name, array)

    @classmethod
    def capture(cls, observation: PolicyInput) -> _StoredObservation:
        history, state = _arrays(observation)
        return cls((torch.from_numpy(history.copy()), torch.from_numpy(state.copy())))


@dataclass(frozen=True, kw_only=True)
class Transition:
    """Use the network proposal as Q's action and retain the submission as audit evidence."""

    observation: PolicyInput
    action: float
    reward: float
    next_observation: PolicyInput | None
    object_id: str
    reward_version: str
    terminated: bool = False
    truncated: bool = False
    submitted_speed_deg_s: float | None = None
    action_ns: int | None = None
    fault_kind: str | None = None
    model_version: str | None = None
    reward_end_ns: int | None = None
    successor_ns: int | None = None
    action_kind: str | None = None

    def __post_init__(self) -> None:
        """Distinguish missing evidence at episode boundaries from invalid continuity."""
        if not math.isfinite(self.action) or not -1 <= self.action <= 1:
            raise ValueError("Replay action must be a normalized network proposal")
        if not math.isfinite(self.reward):
            raise ValueError("Replay reward must be finite")
        if self.terminated and self.truncated:
            raise ValueError("A transition cannot be both terminated and truncated")
        if self.next_observation is None and not (self.terminated or self.truncated):
            raise ValueError("A continuing transition requires the next observation")
        if not self.object_id.strip() or not self.reward_version:
            raise ValueError("Object identity and reward version are required for replay")
        if self.submitted_speed_deg_s is not None and not math.isfinite(self.submitted_speed_deg_s):
            raise ValueError("Submitted speed must be finite")
        if self.fault_kind is not None and not self.terminated:
            raise ValueError("A fault reason requires a terminated transition")
        if self.reward_version.startswith("force-rl-reward-v3:"):
            if (
                not self.model_version
                or self.action_kind not in {"full", "residual"}
                or type(self.action_ns) is not int
                or type(self.reward_end_ns) is not int
                or self.reward_end_ns < self.action_ns
                or self.submitted_speed_deg_s is None
            ):
                raise ValueError(
                    "Stage 10 replay requires the originating model, proposal and submission evidence"
                )
            if self.bootstrap and (
                self.successor_ns != self.reward_end_ns
                or self.reward_end_ns == self.action_ns
                or getattr(self.next_observation, "anchor_ns", self.successor_ns) != self.successor_ns
            ):
                raise ValueError("Reward and successor observation must close at the same decision anchor")

    @property
    def bootstrap(self) -> bool:
        """Keep a valid final observation for truncations and skip all terminal rows."""
        return not self.terminated and self.next_observation is not None


class ReplayBuffer:
    """Use a ring for eviction and constant-time sampling within each object."""

    def __init__(self, *, reward_version: str, capacity: int = 200_000, balanced: bool = True) -> None:
        """Start an empty replay tied to one reward contract."""
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("Replay capacity must be a positive integer")
        if not reward_version:
            raise ValueError("Replay requires a reward version")
        self.capacity = capacity
        self.reward_version = reward_version
        self.balanced = balanced
        self._rows: list[Transition] = []
        self._groups: dict[str, list[int]] = {}
        self._group_positions: list[int] = []
        self._cursor = 0
        # Consecutive actions share the exact observation from the next decision.
        self._last_input: PolicyInput | None = None
        self._last_stored: _StoredObservation | None = None

    def __len__(self) -> int:
        """Return the current replay size."""
        return len(self._rows)

    @property
    def object_counts(self) -> dict[str, int]:
        """Return the retained experience count by object."""
        return {object_id: len(indices) for object_id, indices in self._groups.items()}

    def append(self, transition: Transition) -> None:
        """Store validated, independent model inputs and evict the oldest transition."""
        if transition.reward_version != self.reward_version:
            raise ValueError("Transition reward version differs from the replay contract")
        observation = self._capture(transition.observation)
        next_observation = (
            None if transition.next_observation is None else self._capture(transition.next_observation)
        )
        self._last_input = transition.next_observation
        self._last_stored = next_observation
        self._insert(replace(transition, observation=observation, next_observation=next_observation))

    def _capture(self, observation: PolicyInput) -> _StoredObservation:
        if self._last_stored is not None:
            if observation is self._last_input:
                return self._last_stored
            anchor = getattr(observation, "anchor_ns", 0)
            if (
                anchor > 0
                and anchor == getattr(self._last_input, "anchor_ns", 0)
                and np.array_equal(observation.state, self._last_stored.state)
                and np.array_equal(observation.history, self._last_stored.history)
            ):
                # Queue messages deserialize the same observation as separate Python objects.
                return self._last_stored
        if isinstance(observation, _StoredObservation):
            return observation
        return _StoredObservation.capture(observation)

    def _insert(self, transition: Transition) -> None:
        index = self._cursor
        if index < len(self._rows):
            old_object = self._rows[index].object_id
            old_group = self._groups[old_object]
            old_position = self._group_positions[index]
            last = old_group.pop()
            if old_position < len(old_group):
                old_group[old_position] = last
                self._group_positions[last] = old_position
            if not old_group:
                del self._groups[old_object]
            self._rows[index] = transition
        else:
            self._rows.append(transition)
            self._group_positions.append(0)
        group = self._groups.setdefault(transition.object_id, [])
        self._group_positions[index] = len(group)
        group.append(index)
        self._cursor = (index + 1) % self.capacity

    def sample(self, size: int, rng: random.Random) -> list[Transition]:
        """Sample with replacement, optionally choosing each object with equal probability."""
        if not self._rows or size <= 0:
            raise ValueError("Replay sampling requires nonempty replay and a positive batch")
        if not self.balanced:
            return rng.choices(self._rows, k=size)
        groups = list(self._groups.values())
        return [self._rows[rng.choice(rng.choice(groups))] for _ in range(size)]

    def state_dict(self) -> dict[str, Any]:
        """Serialize CPU tensors with shared observation references and exact ring order."""
        observations: list[tuple[torch.Tensor, torch.Tensor]] = []
        observation_indices: dict[int, int] = {}

        def encode(observation: PolicyInput | None) -> int | None:
            if observation is None:
                return None
            assert isinstance(observation, _StoredObservation)
            index = observation_indices.get(id(observation))
            if index is None:
                index = len(observations)
                observation_indices[id(observation)] = index
                observations.append(observation.tensors)
            return index

        rows = []
        for row in self._rows:
            rows.append(
                {
                    "observation": encode(row.observation),
                    "action": row.action,
                    "reward": row.reward,
                    "next_observation": encode(row.next_observation),
                    "object_id": row.object_id,
                    "reward_version": row.reward_version,
                    "terminated": row.terminated,
                    "truncated": row.truncated,
                    "submitted_speed_deg_s": row.submitted_speed_deg_s,
                    "action_ns": row.action_ns,
                    "fault_kind": row.fault_kind,
                    "model_version": row.model_version,
                    "reward_end_ns": row.reward_end_ns,
                    "successor_ns": row.successor_ns,
                    "action_kind": row.action_kind,
                }
            )
        return {
            "schema": REPLAY_SCHEMA,
            "capacity": self.capacity,
            "reward_version": self.reward_version,
            "balanced": self.balanced,
            "cursor": self._cursor,
            "groups": {key: indices.copy() for key, indices in self._groups.items()},
            "rows": rows,
            "observations": observations,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> ReplayBuffer:
        """Restore ring position, object order, and shared model inputs."""
        schema = state.get("schema")
        if schema not in (None, REPLAY_SCHEMA) or (
            state["reward_version"].startswith("force-rl-reward-v3:") and schema != REPLAY_SCHEMA
        ):
            raise ValueError("Unsupported replay evidence schema")
        replay = cls(
            reward_version=state["reward_version"], capacity=state["capacity"], balanced=state["balanced"]
        )
        observations = [_StoredObservation(pair) for pair in state["observations"]]
        for observation in observations:
            _arrays(observation)
        if len(state["rows"]) > replay.capacity:
            raise ValueError("Replay checkpoint exceeds its capacity")
        for row in state["rows"]:
            fields = dict(row)
            fields["observation"] = observations[row["observation"]]
            next_index = row["next_observation"]
            fields["next_observation"] = None if next_index is None else observations[next_index]
            transition = Transition(**fields)
            if transition.reward_version != replay.reward_version:
                raise ValueError("Stored transition reward version differs from the replay contract")
            replay._insert(transition)
        cursor = state["cursor"]
        if not 0 <= cursor < replay.capacity or (len(replay) < replay.capacity and cursor != len(replay)):
            raise ValueError("Invalid replay cursor")
        groups = state["groups"]
        if groups.keys() != replay._groups.keys() or any(
            sorted(indices) != sorted(replay._groups[key]) for key, indices in groups.items()
        ):
            raise ValueError("Invalid object sampling groups")
        replay._groups = groups
        for indices in groups.values():
            for position, index in enumerate(indices):
                replay._group_positions[index] = position
        replay._cursor = cursor
        return replay
