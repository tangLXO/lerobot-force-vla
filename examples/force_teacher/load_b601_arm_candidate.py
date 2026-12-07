"""Restore a Stage 3 B601 arm candidate and infer a plan from one captured observation.

The server runtime and preprocessor versions are the ones pinned by the experiment.
Caller retains the source clock, task version and local queue/Owner checks.
"""

import json
from pathlib import Path

import numpy as np
import torch
from arm_plan_encoding import decode_plan
from comparison import load_base, tensor_hash
from evaluate import observed_inputs
from safetensors.torch import load_file


class B601ArmCandidate:
    def __init__(self, folder: Path, config, train_stats):
        self.receipt = json.loads((folder / "receipt.json").read_text())
        self.uses_history = self.receipt.get("history_b", False)
        if self.uses_history:
            from concat_model import open_concat_model

            self.policy, _ = open_concat_model(config, train_stats)
            self.policy.history_encoder.load_state_dict(load_file(folder / "history_encoder.safetensors"))
            if (
                tensor_hash(dict(self.policy.history_encoder.named_parameters()))
                != self.receipt["history_encoder_sha"]
            ):
                raise ValueError("Wrong frozen history encoder")
        else:
            self.policy = load_base(config)
        learned = load_file(folder / "weights.safetensors")
        if tensor_hash(learned) != self.receipt["weights_sha256"]:
            raise ValueError("Candidate delta checksum differs from the training receipt")
        params = dict(self.policy.named_parameters())
        assert {name: list(value.shape) for name, value in learned.items()} == self.receipt[
            "trained_parameters"
        ]
        with torch.no_grad():
            for name, value in learned.items():
                params[name].copy_(value)
        self.policy.requires_grad_(False).eval()
        self.center = torch.tensor(self.receipt["center_deg"])
        self.scale = torch.tensor(self.receipt["scale_deg"])

    @torch.inference_mode()
    def prepare_observation(self, raw, processor, source_ns, native_window):
        """Validate the source and encode its native tactile window once for all readouts."""
        anchor = raw["observation.state"].detach().cpu().clone()
        if anchor.shape != (1, 7):
            raise ValueError("Expected a single captured B601 observation")
        batch = observed_inputs(raw, processor)
        feature = None
        if self.uses_history:
            from concat_model import with_concat_history

            if native_window is None:
                raise ValueError("This candidate requires a measured native force window")
            valid_rows = np.flatnonzero(native_window.valid_mask)
            if not len(valid_rows) or np.any(native_window.source_timestamp_ns > int(source_ns)):
                raise ValueError("Expected a valid causal Sidecar window for the captured source")
            np.testing.assert_allclose(
                native_window.values[valid_rows[-1]],
                raw["observation.tactile"][0].cpu().numpy(),
                atol=1e-6,
                rtol=0,
            )
            feature = self.policy.history_encoder(native_window, int(source_ns))
            batch = with_concat_history(batch, feature)
        return anchor, batch, feature

    @torch.inference_mode()
    def predict(self, raw, processor, source_ns, *, native_window=None, num_steps=2, noise=None):
        """Use raw batched observation of size one. Native window timestamps use the source clock."""
        anchor, batch, _ = self.prepare_observation(raw, processor, source_ns, native_window)
        plan = self.policy.predict_action_chunk(batch, noise=noise, num_steps=num_steps)
        return self.decode(plan, anchor, source_ns)

    def decode(self, plan, anchor, source_ns):
        plan = plan.cpu()
        relative = self.receipt["relative"]
        absolute = decode_plan(plan, anchor, self.center, self.scale, relative=relative)
        packet = {
            "source_ns": int(source_ns),
            "source_joints_deg": anchor[0, :6],
            "absolute_arm_deg": absolute[0, :, :6],
        }
        if relative:
            packet["delta_arm_deg"] = plan[0, :, :6] * self.scale[:6]
        return packet


def verify_published_candidate(folder, config, train_stats, held_view, processor):
    """Compare a freshly loaded scalar prediction with the archived batched output."""
    candidate = B601ArmCandidate(folder, config, train_stats)
    comparisons = {}
    for uid in held_view.dataset.run_uids:
        with np.load(folder / f"held_{uid[:8]}.npz") as expected:
            index = list(expected["frame"]).index(450)
            raw = held_view.fetch([(uid, 450)])
            win, stamp = held_view.windows.get(uid, 450, raw["observation.tactile"][0].numpy())
            noise = torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(417)).cuda()
            assert expected["timestamp_ns"][index] == stamp
            for steps in (2, 10):
                packet = candidate.predict(
                    raw, processor, stamp, native_window=win, num_steps=steps, noise=noise.clone()
                )
                np.testing.assert_array_equal(
                    packet["source_joints_deg"].numpy(), expected["anchor"][index, :6]
                )
                actual = packet["absolute_arm_deg"].numpy()
                reference = expected[f"pred_{steps}"][index, :, :6]
                np.testing.assert_allclose(actual, reference, atol=0.005, rtol=0)
                if "delta_arm_deg" in packet:
                    np.testing.assert_allclose(
                        packet["delta_arm_deg"].numpy(), expected[f"delta_{steps}"][index], atol=0.005, rtol=0
                    )
                comparisons[f"{uid[:8]}_{steps}"] = float(np.max(np.abs(actual - reference)))
    (folder / "reloaded.json").write_text(json.dumps(comparisons, indent=2))
