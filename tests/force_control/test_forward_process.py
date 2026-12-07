"""Hardware-free inference isolation and rejection of late/stale replies."""

import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.force_student.causal import CONTRACT, FEATURES, CausalRegressionInference
from lerobot.force_student.forward_process import CausalForwardProcess
from lerobot.force_student.model import ForceStudent


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "causal.pt"
    torch.save(
        {
            "contract": CONTRACT,
            "model": "regression",
            "features": list(FEATURES),
            "history": 20,
            "action_unit": "deg/s",
            "positive_direction": "close",
            "normalization": {
                "feature_mean": [0.0] * 9,
                "feature_scale": [1.0] * 9,
                "action_mean_deg_s": 0.0,
                "action_scale_deg_s": 1.0,
            },
            "state_dict": ForceStudent("gru", features=FEATURES).state_dict(),
        },
        path,
    )
    return path


def test_spawn_matches_inline_and_expired_request_permanently_faults(checkpoint):
    torch.set_num_threads(1)
    inline = CausalRegressionInference(checkpoint)
    worker = CausalForwardProcess(checkpoint, inline.identity["sha256"], decision_budget_ms=500)
    try:
        for window in (
            np.zeros((20, 10), np.float32),
            np.random.default_rng(42).normal(size=(20, 10)).astype(np.float32),
        ):
            rate, _ = worker.predict(window, anchor_ns=time.perf_counter_ns())
            assert rate == inline._forward(window)[0]
        with pytest.raises(TimeoutError, match="expired before"):
            worker.predict(window, anchor_ns=time.perf_counter_ns() - 1_000_000_000)
        with pytest.raises(RuntimeError, match="no retry"):
            worker.predict(window, anchor_ns=time.perf_counter_ns())
    finally:
        worker.close()
        worker.close()


def test_checkpoint_mismatch_rejected_during_startup(checkpoint):
    with pytest.raises(RuntimeError, match="checkpoint/startup mismatch"):
        CausalForwardProcess(checkpoint, "wrong", decision_budget_ms=20)


@pytest.mark.parametrize("failure", ["late", "stale", "nonfinite", "timeout"])
def test_reply_must_match_current_request_and_original_deadline(monkeypatch, failure):
    from lerobot.force_student import forward_process

    worker = CausalForwardProcess.__new__(CausalForwardProcess)
    worker.closed = worker.failed = False
    worker.sequence = 0
    worker.budget_ns = 20_000_000
    now = [1_000_000_000]
    sent = []

    def receive():
        if failure == "late":
            now[0] += worker.budget_ns
        return (0 if failure == "stale" else 1, float("nan") if failure == "nonfinite" else 1.0, 0.3)

    worker.connection = SimpleNamespace(
        send=sent.append, poll=lambda wait: failure != "timeout", recv=receive
    )
    monkeypatch.setattr(forward_process.time, "perf_counter_ns", lambda: now[0])
    with pytest.raises((RuntimeError, TimeoutError)):
        worker.predict(np.zeros((20, 10), np.float32), anchor_ns=now[0])
    assert worker.failed and len(sent) == 1
    with pytest.raises(RuntimeError, match="no retry"):
        worker.predict(np.zeros((20, 10), np.float32), anchor_ns=now[0])
    assert len(sent) == 1
