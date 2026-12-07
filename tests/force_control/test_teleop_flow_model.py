"""Verify scalar flow direction, initialization and offline checkpoint isolation."""

import pytest
import torch

from lerobot.force_student.inference import load_inference
from lerobot.force_student.sweep_teleop import SweepGRU
from lerobot.force_student.teleop_flow_model import (
    FlowGRU,
    checkpoint_identity,
    flow_loss,
    flow_path,
    load_flow_checkpoint,
)
from lerobot.policies.common.flow_matching import euler_integrate


def test_path_endpoints_and_integrator_direction():
    action = torch.tensor([8.0, -4.0])
    noise = torch.tensor([0.0, 2.0])
    start, target = flow_path(action, noise, torch.zeros_like(action))
    end, _ = flow_path(action, noise, torch.ones_like(action))
    assert torch.equal(start, action)
    assert torch.equal(end, noise)
    assert torch.equal(target, torch.tensor([-8.0, 6.0]))
    assert torch.equal(euler_integrate(lambda x, time: target, noise, 8), action)


def test_flow_keeps_matched_gru_initialization_and_trains_all_layers():
    torch.manual_seed(42)
    baseline = SweepGRU(128, 2)
    torch.manual_seed(42)
    flow = FlowGRU()
    assert all(
        torch.equal(value, flow.gru.state_dict()[name]) for name, value in baseline.gru.state_dict().items()
    )
    assert sum(p.numel() for p in flow.parameters()) - sum(p.numel() for p in baseline.parameters()) == 128

    windows = torch.randn(3, 5, 8)
    labels = torch.tensor([-1.0, 0.0, 1.0])
    times = torch.tensor([0.1, 0.5, 0.9])
    loss = flow_loss(flow, windows, labels, torch.randn_like(labels), times)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in flow.parameters())
    assert torch.count_nonzero(flow.gru.weight_ih_l0.grad)


@pytest.fixture
def checkpoint():
    return {
        **checkpoint_identity("D"),
        "normalization": {
            "feature_mean": [0.0] * 7,
            "feature_scale": [1.0] * 7,
            "action_mean": 0.0,
            "action_scale": 1.0,
        },
        "job": {"arm": "D", "seed": 42, "split": "episode_fold2", "held": ["e1", "e2"]},
        "training_episodes": ["e3", "e4", "e5", "e6"],
        "fingerprints": {"source": "a" * 64},
        "state_dict": FlowGRU().state_dict(),
    }


def test_cpu_reload_is_exact_and_deployment_contracts_reject_flow(tmp_path, checkpoint):
    path = tmp_path / "flow.pt"
    torch.save(checkpoint, path)
    flow = FlowGRU().eval()
    flow.load_state_dict(checkpoint["state_dict"])
    loaded, metadata = load_flow_checkpoint(path, arm="D")
    assert metadata["force_trend"] == "two_unique_points"
    windows = torch.zeros(3, 5, 8)
    windows[:, -1, -1] = 1
    with torch.inference_mode():
        context = flow.encode(windows)
        reloaded_context = loaded.encode(windows)
        for steps in (4, 8, 16):
            expected = flow.sample(context, steps=steps)
            assert torch.equal(expected, loaded.sample(reloaded_context, steps=steps))
        assert torch.equal(flow.sample(context), flow.sample(context, steps=8, noise=torch.zeros(3)))
        assert flow.sample(context, noise=torch.tensor([-1.0, 0.0, 1.0])).shape == (3,)
    for history_contract in ("legacy", "causal_contact_observation_v1"):
        with pytest.raises(ValueError, match="contract"):
            load_inference(path, history_contract=history_contract)
    with pytest.raises(ValueError, match="contract"):
        load_flow_checkpoint(path, arm="A")


@pytest.mark.parametrize(
    ("key", "invalid", "message"),
    [
        ("features", ["mislabeled"], "contract"),
        ("action_unit", "deg/s", "contract"),
        ("output_reference", "q_prev_sent_deg", "contract"),
        ("training_episodes", ["e1", "e4", "e5", "e6"], "episode"),
        ("fingerprints", {"source": "no hash"}, "fingerprints"),
        ("normalization", {"action_scale": 0.0}, "normalization"),
    ],
)
def test_checkpoint_rejects_incompatible_metadata(tmp_path, checkpoint, key, invalid, message):
    path = tmp_path / "invalid.pt"
    torch.save({**checkpoint, key: invalid}, path)
    with pytest.raises(ValueError, match=message):
        load_flow_checkpoint(path, arm="D")
