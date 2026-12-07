"""Small CPU tests of the real PI0 input/projection path, without model downloads."""

from types import SimpleNamespace

import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.policies.pi0.modeling_pi0 import PI0Policy, PI0Pytorch
from lerobot.policies.pi0.processor_pi0 import (
    Pi0ForceTaskProcessor,
    Pi0NewLineProcessor,
    ensure_force_task_processor,
)
from lerobot.processor import DataProcessorPipeline, NormalizerProcessorStep, TokenizerProcessorStep


def configuration(mode):
    config = PI0Config(
        force_conditioning=mode,
        chunk_size=2,
        n_action_steps=2,
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (7,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
    )
    config.validate_features()
    return config


def batch():
    return {
        "observation.state": torch.arange(14, dtype=torch.float32).reshape(2, 7),
        "observation.force_target": torch.tensor([[3.0], [5.0]]),
        "observation.tactile": torch.tensor([[1.0, 2.0], [4.0, 6.0]], requires_grad=True),
        "task": ["抓取瓶子", "抓取瓶子"],
    }


@pytest.mark.parametrize("mode", ["none", "language", "language_tactile"])
def test_slots_input_immutability_and_actual_expert_projection(mode):
    config = configuration(mode)
    raw = batch()
    state_before = raw["observation.state"].clone()
    prepared = PI0Policy.prepare_state(SimpleNamespace(config=config), raw)
    assert prepared.shape == (2, 32)
    torch.testing.assert_close(prepared[:, :7], state_before, rtol=0, atol=0)
    torch.testing.assert_close(raw["observation.state"], state_before, rtol=0, atol=0)
    assert torch.count_nonzero(prepared[:, 9:]) == 0
    expected_force = raw["observation.tactile"] if mode == "language_tactile" else torch.zeros(2, 2)
    torch.testing.assert_close(prepared[:, 7:9], expected_force)
    changed_target = {**raw, "observation.force_target": torch.full((2, 1), 999.0)}
    torch.testing.assert_close(
        PI0Policy.prepare_state(SimpleNamespace(config=config), changed_target), prepared
    )

    # Run the official suffix embedding with small projection widths; no transformer is needed.
    model = PI0Pytorch.__new__(PI0Pytorch)
    torch.nn.Module.__init__(model)
    model.config = config
    model.gradient_checkpointing_enabled = False
    model.state_proj = torch.nn.Linear(32, 8)
    torch.nn.init.ones_(model.state_proj.weight)
    model.action_in_proj = torch.nn.Linear(32, 8)
    model.action_time_mlp_in = torch.nn.Linear(16, 8)
    model.action_time_mlp_out = torch.nn.Linear(8, 8)
    suffix, *_ = model.embed_suffix(prepared, torch.zeros(2, 2, 32), torch.ones(2))
    suffix.sum().backward()
    if mode == "language_tactile":
        assert torch.all(raw["observation.tactile"].grad != 0)
    else:
        assert raw["observation.tactile"].grad is None
        changed = {**raw, "observation.tactile": torch.full((2, 2), 999.0)}
        torch.testing.assert_close(PI0Policy.prepare_state(SimpleNamespace(config=config), changed), prepared)


@pytest.mark.parametrize("mode", ["language", "language_tactile"])
def test_normalizer_and_config_roundtrip_keep_modalities_separate(tmp_path, mode):
    config = configuration(mode)
    config.save_pretrained(tmp_path / "config")
    restored_config = PI0Config.from_pretrained(tmp_path / "config")
    assert restored_config.force_conditioning == mode
    stats = {
        key: {"mean": torch.full(feature.shape, 1.0), "std": torch.full(feature.shape, 2.0)}
        for key, feature in config.input_features.items()
    }
    normalizer = NormalizerProcessorStep(
        features=config.input_features, norm_map=config.normalization_mapping, stats=stats
    )
    pipeline = DataProcessorPipeline(steps=[Pi0ForceTaskProcessor(), normalizer], name="force_normalization")
    pipeline.save_pretrained(tmp_path / "processor")
    restored = DataProcessorPipeline.from_pretrained(
        tmp_path / "processor", config_filename="force_normalization.json"
    )
    raw = batch()
    normalized = restored(raw)
    assert normalized["observation.state"].shape == (2, 7)
    prepared = PI0Policy.prepare_state(SimpleNamespace(config=restored_config), normalized)
    assert "observation.force_target" not in normalized
    assert normalized["task"] == ["目标夹持力：3 N。\n抓取瓶子", "目标夹持力：5 N。\n抓取瓶子"]
    assert "observation.force_target" not in restored_config.input_features
    if mode == "language_tactile":
        torch.testing.assert_close(prepared[:, 7:9], (raw["observation.tactile"] - 1) / 2)
    else:
        assert torch.count_nonzero(prepared[:, 7:9]) == 0


def test_legacy_needs_no_force_and_opt_in_needs_declared_room():
    config = PI0Config()
    state = torch.randn(2, 32)
    torch.testing.assert_close(
        PI0Policy.prepare_state(SimpleNamespace(config=config), {"observation.state": state}), state
    )
    with pytest.raises(ValueError, match="two slots"):
        PI0Config(force_conditioning="language").validate_features()
    with pytest.raises(ValueError, match="force_conditioning"):
        PI0Config(force_conditioning="guess")


def test_training_and_prediction_both_use_conditioned_state(monkeypatch):
    policy = PI0Policy.__new__(PI0Policy)
    torch.nn.Module.__init__(policy)
    policy.config = configuration("language_tactile")
    captured = []

    def sample(images, masks, tokens, language_masks, state, **kwargs):
        captured.append(state.clone())
        return torch.zeros(2, 2, 32)

    def forward(images, masks, tokens, language_masks, state, actions, noise, time):
        captured.append(state.clone())
        return torch.zeros(2, 2, 32)

    policy.model = SimpleNamespace(
        sample_actions=sample,
        forward=forward,
        sample_noise=lambda shape, device: torch.zeros(shape),
        sample_time=lambda size, device: torch.zeros(size),
    )
    monkeypatch.setattr(policy, "_preprocess_images", lambda raw: ([], []))
    raw = {
        **batch(),
        "observation.language.tokens": torch.zeros(2, 2, dtype=torch.long),
        "observation.language.attention_mask": torch.ones(2, 2, dtype=torch.bool),
        "action": torch.zeros(2, 2, 7),
    }
    assert policy.predict_action_chunk(raw).shape == (2, 2, 7)
    policy.forward(raw)
    assert len(captured) == 2
    torch.testing.assert_close(captured[0], captured[1], rtol=0, atol=0)


def test_target_reaches_official_tokenizer_only_as_language():
    seen = []

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            seen.extend(texts)
            return {"input_ids": torch.tensor([[3], [5]]), "attention_mask": torch.ones(2, 1)}

    pipeline = DataProcessorPipeline(
        steps=[
            Pi0ForceTaskProcessor(),
            Pi0NewLineProcessor(),
            TokenizerProcessorStep(tokenizer=Tokenizer()),
        ]
    )
    raw = batch()
    processed = pipeline(raw)
    assert seen == ["目标夹持力：3 N。\n抓取瓶子\n", "目标夹持力：5 N。\n抓取瓶子\n"]
    assert "observation.force_target" not in processed
    assert "observation.force_target" in raw
    assert processed["observation.language.tokens"].tolist() == [[3], [5]]


def test_online_instruction_is_not_overridden_and_template_uses_current_target():
    pipeline = DataProcessorPipeline(steps=[Pi0ForceTaskProcessor()])
    raw = {"task": "以 3 N 抓取瓶子", "observation.state": torch.zeros(7)}
    assert pipeline(raw)["task"] == raw["task"]
    raw.update(task="以 {force_target} N 抓取瓶子", **{"observation.force_target": torch.tensor([5.0])})
    assert pipeline(raw)["task"] == "以 5 N 抓取瓶子"


def test_pretrained_processor_factory_adds_language_step_once(tmp_path):
    from lerobot.policies.factory import make_pre_post_processors

    DataProcessorPipeline(steps=[Pi0NewLineProcessor()], name="pre").save_pretrained(tmp_path)
    DataProcessorPipeline(steps=[], name="post").save_pretrained(tmp_path)
    config = configuration("language")
    pre, _ = make_pre_post_processors(
        config,
        pretrained_path=tmp_path,
        preprocessor_config_filename="pre.json",
        postprocessor_config_filename="post.json",
    )
    ensure_force_task_processor(pre, config)
    assert sum(isinstance(step, Pi0ForceTaskProcessor) for step in pre.steps) == 1
    assert pre(batch())["task"][0] == "目标夹持力：3 N。\n抓取瓶子\n"
