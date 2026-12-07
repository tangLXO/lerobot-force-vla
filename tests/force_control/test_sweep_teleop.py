"""History and architecture changes must leave labels and baseline semantics intact."""

import numpy as np
import pytest
import torch

from lerobot.force_student.model import ForceStudent
from lerobot.force_student.sweep_teleop import SweepGRU, key, protocol_jobs, shorten
from lerobot.force_student.teleop_contract import TeleopContract, TeleopHistory
from tests.force_control.test_teleop_contract import sample


def test_long_history_is_real_and_short_history_is_an_exact_suffix():
    streams = {n: TeleopHistory(TeleopContract("trend7", history=n)) for n in (5, 20, 40)}
    for i in range(55):
        row = sample(i)
        windows = {n: h.observe(row) for n, h in streams.items()}
        for n in (5, 20):
            np.testing.assert_array_equal(windows[n], windows[40][-n:])
        assert windows[40][:, -1].sum() == min(i + 1, 40)
    assert windows[40][0, 0] == pytest.approx(2 + 15 * 0.2)
    row = sample(100)
    assert streams[40].observe(row)[:, -1].sum() == 1


def test_baseline_network_exactly_matches_original_structure_and_weights():
    features = TeleopContract("trend7").features
    torch.manual_seed(42)
    old = ForceStudent("gru", features=features)
    torch.manual_seed(42)
    new = SweepGRU(128, 1)
    assert old.state_dict().keys() == new.state_dict().keys()
    assert all(torch.equal(v, new.state_dict()[k]) for k, v in old.state_dict().items())
    x = torch.randn(3, 20, 8)
    torch.testing.assert_close(old(x), new(x), rtol=0, atol=0)


@pytest.mark.parametrize("hidden,layers", [(64, 1), (128, 1), (256, 1), (128, 2)])
@pytest.mark.parametrize("history", [5, 20, 40])
def test_all_shapes_and_backward(hidden, layers, history):
    model = SweepGRU(hidden, layers)
    output = model(torch.zeros(2, history, 8))
    assert output.shape == (2,)
    output.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_protocol_is_complete_reproducible_and_episode_disjoint():
    episodes = [{"uid": str(i), "run": "a" if i < 3 else "b"} for i in range(6)]
    jobs = protocol_jobs(episodes)
    assert jobs == protocol_jobs(episodes)
    assert len(jobs) == len({key(j) for j in jobs}) == 216
    assert all(len(j["held"]) == 2 for j in jobs)
    source = {"x": np.arange(2 * 40 * 8).reshape(2, 40, 8), "y": np.array([1, 2])}
    target = shorten([source], 5)[0]
    np.testing.assert_array_equal(target["x"], source["x"][:, -5:])
    assert target["y"] is source["y"]


def test_history_contract_does_not_relabel_old_checkpoints():
    assert TeleopContract(history=20).identity["contract"] == "teleop_contact_v1"
    assert TeleopContract(history=40).identity["contract"] == "teleop_contact_history_v2"
    with pytest.raises(ValueError):
        TeleopContract(history=40).validate_identity(TeleopContract(history=20).identity)
