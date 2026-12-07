"""Bounded GC timing evidence around the actual Fake Owner lifecycle."""

import gc
import json
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from lerobot.force_rl import session
from lerobot.scripts import lerobot_force_teacher as runner
from tests.force_control.helpers import run_config


@pytest.mark.parametrize("failure", [None, "owner", "collect"])
def test_rl_gc_timing_survives_cleanup_without_global_callback_leak(tmp_path, monkeypatch, failure):
    before = tuple(gc.callbacks)
    events_order = []
    owner_start_ns = None
    collection_result = None
    stale_samples_rejected = []
    original_sensor = runner.FakeForceSensor

    class SensorWithStaleBacklog(original_sensor):
        def read_latest_before(self, *args, **kwargs):
            sample = super().read_latest_before(*args, **kwargs)
            if collection_result is not None and owner_start_ns is None:
                if len(stale_samples_rejected) == 0:
                    stale_samples_rejected.append("measurement")
                    return replace(sample, timestamp_ns=0)
                if len(stale_samples_rejected) == 1:
                    stale_samples_rejected.append("arrival")
                    return replace(sample, arrival_timestamp_ns=0)
            return sample

    class StubSession:
        sidecar = None
        has_resources = False

        def __init__(self, profile):
            self.config = SimpleNamespace(
                document=lambda: {}, session=SimpleNamespace(save_timeout_s=1), stage10=False
            )
            self.bc = self.deployment = SimpleNamespace(version="fake")

        def start(self, cancelled):
            return None

        def start_evidence(self, *args, **kwargs):
            events_order.append("evidence")

        def poll(self):
            pass

        def status_row(self, row):
            return row

        def close(self, timeout_s):
            # The callback must still cover dependent cleanup. Injecting the
            # callback directly exercises its bound without forcing a real GC.
            callbacks = [callback for callback in gc.callbacks if callback not in before]
            assert len(callbacks) == 1
            for index in range(40):
                for phase in ("start", "stop"):
                    callbacks[0](phase, {"generation": 2, "collected": index})

    monkeypatch.setattr(session, "RLSession", StubSession)
    monkeypatch.setattr(runner, "FakeForceSensor", SensorWithStaleBacklog)
    monkeypatch.setattr(runner.RLDeploymentConfig, "validate", lambda *args: None)
    config = run_config(tmp_path, armed=True)
    config.rl = runner.RLDeploymentConfig(tmp_path / "settings", tmp_path / "checkpoint")
    original_start = runner.OwnerService.start
    original_post = runner.OwnerService.post
    original_collect = gc.collect

    def collect(generation):
        nonlocal collection_result
        assert generation == 2
        assert events_order == ["evidence"]
        events_order.append("collect")
        if failure == "collect":
            raise RuntimeError("injected collect failure")
        collection_result = original_collect(generation)
        return collection_result

    def post(owner, kind, value=None):
        if kind == "arm":
            assert events_order == ["evidence", "collect", "owner_start"]
            events_order.append("arm")
        return original_post(owner, kind, value)

    def start(owner, **kwargs):
        nonlocal owner_start_ns
        assert len(gc.callbacks) == len(before) + 1
        assert events_order == ["evidence", "collect"]
        events_order.append("owner_start")
        owner_start_ns = time.perf_counter_ns()
        original_start(owner, **kwargs)
        if failure == "owner":
            raise RuntimeError("injected startup failure")

    monkeypatch.setattr(runner.gc, "collect", collect)
    monkeypatch.setattr(runner.OwnerService, "start", start)
    monkeypatch.setattr(runner.OwnerService, "post", post)
    # Only explicit and injected events belong to the exact retained-sequence assertion below.
    automatic_gc = gc.isenabled()
    gc.disable()
    try:
        if failure is not None:
            with pytest.raises(RuntimeError, match="injected .* failure"):
                runner.run(config)
        else:
            assert runner.run(config)["valid"]
    finally:
        if automatic_gc:
            gc.enable()
    assert tuple(gc.callbacks) == before
    metadata = json.loads((config.trace_root / "manifest.json").read_text(encoding="utf-8"))["metadata"]
    preflight = metadata["gc_preflight"]
    assert preflight["generation"] == 2
    assert preflight["start_ns"] <= preflight["end_ns"]
    if failure == "collect":
        assert owner_start_ns is None
        assert "collected" not in preflight
    else:
        assert preflight["collected"] == collection_result
        assert preflight["end_ns"] <= owner_start_ns
        fresh = preflight["fresh_sample"]
        assert stale_samples_rejected == ["measurement", "arrival"]
        assert preflight["end_ns"] <= fresh["timestamp_ns"] <= fresh["decision_anchor_ns"]
        assert preflight["end_ns"] <= fresh["arrival_timestamp_ns"] <= fresh["decision_anchor_ns"]
        assert fresh["decision_anchor_ns"] <= owner_start_ns
    if failure is None:
        assert events_order == ["evidence", "collect", "owner_start", "arm"]
    events = metadata["gc_events"]
    assert len(events) == 64
    assert [event["phase"] for event in events] == ["start", "stop"] * 32
    assert all(event["generation"] == 2 for event in events)
    assert [event["collected"] for event in events] == [index for index in range(8, 40) for _ in range(2)]
    assert [event["perf_ns"] for event in events] == sorted(event["perf_ns"] for event in events)


def test_non_rl_runner_does_not_collect_or_register_gc_diagnostics(tmp_path, monkeypatch):
    before = tuple(gc.callbacks)

    def forbidden_collect(*args):
        raise AssertionError("Non-RL Owner must not explicitly collect")

    monkeypatch.setattr(runner.gc, "collect", forbidden_collect)
    config = run_config(tmp_path)
    assert runner.run(config)["valid"]
    assert tuple(gc.callbacks) == before
    metadata = json.loads((config.trace_root / "manifest.json").read_text(encoding="utf-8"))["metadata"]
    assert "gc_events" not in metadata
    assert "gc_preflight" not in metadata
