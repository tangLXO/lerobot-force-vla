"""Adapt an existing Owner and camera caches to the official asynchronous client.

Construction does not connect devices or start threads. The caller owns the Owner
and CameraCapture lifecycle; the remote client's worker must run outside owner ticks.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from .demonstration import JOINT_NAMES, TeacherRecordConfig, completed_tick_frame
from .owner import OwnerService

if TYPE_CHECKING:
    from lerobot.async_inference.helpers import TimedAction, TimedObservation

    from .demonstration import CausalCameraBuffer


class OwnerPolicyBridge:
    """Reuse capture's exact observation and publish policy intent to its sole owner."""

    def __init__(
        self,
        owner: OwnerService,
        cameras: dict[str, CausalCameraBuffer],
        recording: TeacherRecordConfig,
        *,
        checkpoint: str,
    ):
        """Retain already managed sources; do not open cameras or the robot here."""
        self.owner = owner
        self.cameras = cameras
        self.recording = recording
        self.checkpoint = checkpoint
        self._observation_id = 0

    @property
    def action_features(self):
        """Expose the capture contract's seven absolute degree targets."""
        return {f"{name}.pos": float for name in JOINT_NAMES}

    @property
    def observation_features(self):
        """Describe robot joints and full-resolution named RGB caches."""
        return {
            **self.action_features,
            **{
                name: (config["height"], config["width"], 3)
                for name, config in self.recording.camera_configs.items()
            },
        }

    def route_observation_dataset_features(self, features):
        """Declare separate modalities; never append forces to observation.state."""
        return {
            **features,
            "observation.tactile": {
                "dtype": "float32",
                "shape": (2,),
                "names": [
                    "sensor.gripper_force.left.normal_force",
                    "sensor.gripper_force.right.normal_force",
                ],
            },
        }

    def observation(self, task: str, timestep: int) -> TimedObservation:
        """Pack the same completed tick used by recording, without another device read."""
        from lerobot.async_inference.helpers import TimedObservation

        snapshot = self.owner.snapshot()
        frame, _, evidence = completed_tick_frame(
            snapshot, self.cameras, self.recording, include_action=False
        )
        raw = dict(zip(self.action_features, frame["observation.state"].tolist(), strict=True))
        raw["task"] = task
        raw["sensor.gripper_force.left.normal_force"] = float(frame["observation.tactile"][0])
        raw["sensor.gripper_force.right.normal_force"] = float(frame["observation.tactile"][1])
        for name in self.cameras:
            raw[name] = frame[f"observation.images.{name}"]
        self._observation_id += 1
        return TimedObservation(
            timestamp=time.time(),
            timestep=timestep,
            observation=raw,
            metadata={
                "observation_id": self._observation_id,
                "source_capture_ns": evidence["decision_anchor_ns"],
                "owner_tick_id": snapshot.tick_id,
                "owner_epoch": snapshot.epoch,
                "client_capture_complete_ns": time.perf_counter_ns(),
            },
        )

    def consume(self, timed_action: TimedAction) -> dict[str, float]:
        """Submit postprocessed degrees, preserving the originating observation age."""
        action = dict(zip(self.action_features, timed_action.get_action().tolist(), strict=True))
        source = timed_action.metadata
        self.owner.submit_arm_intent(
            action,
            captured_ns=source["source_capture_ns"],
            epoch=source["owner_epoch"],
            metadata={
                **source,
                "source": "policy",
                "policy_checkpoint": self.checkpoint,
                "policy_sequence": timed_action.get_timestep(),
                "planned_timestamp": timed_action.get_timestamp(),
                "client_consume_ns": time.perf_counter_ns(),
            },
        )
        return action
