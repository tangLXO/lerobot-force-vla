"""Optional offline semantic readout beside the unmodified stage-3 joint brain."""

import torch

from lerobot.policies.pi0.grounded_task import B601GroundedSemantics
from lerobot.policies.pi0.task_permissions import ObservedForceHistory


class B601JointSemanticShadow:
    def __init__(self, joint_brain, folder, tokenizer, *, language_variant="local_context"):
        self.joint = joint_brain
        self.semantics = B601GroundedSemantics.load(
            folder, joint_brain.arm.policy, tokenizer, language_variant=language_variant
        )

    @torch.inference_mode()
    def predict(self, raw, processor, source_ns, *, native_window, episode_start_ns, num_steps=2, noise=None):
        original = self.joint.predict(
            raw,
            processor,
            source_ns,
            native_window=native_window,
            episode_start_ns=episode_start_ns,
            num_steps=num_steps,
            noise=noise,
        )
        # Keep stage-3 inference unchanged. Re-encode the same causal window for the optional observer.
        h = ObservedForceHistory.from_window(
            self.joint.arm.policy.history_encoder, native_window, int(source_ns), int(episode_start_ns)
        )
        task = raw["task"]
        if not isinstance(task, str):
            (task,) = task
        side = self.semantics.predict(
            task,
            raw["observation.images.front"],
            raw["observation.images.wrist"],
            raw["observation.state"],
            raw["observation.tactile"],
            h,
            int(source_ns),
        )
        return {**original, "semantic_shadow": side}
