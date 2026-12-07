"""π0 B601 mode-and-motion policy with seven proprioceptive inputs and no measured tactile channel."""

import torch
from comparison import BASE, LAYER_NAMES, RENAME, SEED, learned_tensors, tensor_hash
from lerobot.policies.common.vla_utils import pad_vector
from lerobot.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.constants import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)

INITIAL_SHA = "71f481c2e7f71459b1b6917292fbaae4fbdb9c1561ed44011a34eeb1f7a212c3"
LABELS = ("action", "action_is_pad", "gripper_hold")
MODEL_INPUTS = (*RENAME.values(), OBS_STATE, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK)


class NoTactilePI0Policy(PI0Policy):
    def prepare_state(self, batch):
        unexpected = set(batch).difference(MODEL_INPUTS, LABELS)
        if unexpected:
            raise ValueError(f"Unexpected blind-policy inputs: {sorted(unexpected)}")
        state = batch[OBS_STATE]
        if state.ndim != 2 or state.shape[-1] != 7:
            raise ValueError(f"Expected seven current follower joint positions, got {tuple(state.shape)}")
        return pad_vector(state, self.config.max_state_dim)


def load_no_tactile(cfg):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    policy = NoTactilePI0Policy.from_pretrained(BASE, config=cfg, local_files_only=True)
    heads = learned_tensors(policy)
    expected = {f"model.{layer}.{param}" for layer in LAYER_NAMES for param in ("weight", "bias")}
    assert set(heads) == expected and tensor_hash(heads) == INITIAL_SHA
    return policy


def no_tactile_inputs(raw, pre, *, training=False):
    # Only these raw fields ever reach normalization and tokenization. "task" is the original command.
    labels = LABELS if training else ()
    fields = (*RENAME, OBS_STATE, "task", *labels)
    selected = {key: raw[key] for key in fields}
    result = _preprocess_dataset_batch(selected, list(RENAME), RENAME, pre)
    return {key: result[key] for key in (*MODEL_INPUTS, *labels)}


def verify_input_invariance(policy, raw, pre):
    # Hold all legal inputs fixed while changing sensor, history, and operational metadata.
    poisoned = dict(raw)
    poisoned["observation.tactile"] = torch.full_like(raw["observation.tactile"], float("nan"))
    poisoned["sensor_windows"] = object()
    poisoned["tactile_history_token"] = object()
    poisoned["observation.force_target"] = object()
    poisoned["teacher_phase"] = object()
    for training in (False, True):
        clean = no_tactile_inputs(raw, pre, training=training)
        changed = no_tactile_inputs(poisoned, pre, training=training)
        assert set(clean) == set(changed)
        for key in clean:
            torch.testing.assert_close(clean[key], changed[key], rtol=0, atol=0)
        state = policy.prepare_state(clean)
        torch.testing.assert_close(state[:, :7], clean[OBS_STATE], rtol=0, atol=0)
        assert state.shape == (1, policy.config.max_state_dim) and not state[:, 7:].count_nonzero()
