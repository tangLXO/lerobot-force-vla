"""Send saved dual-camera observations over real loopback gRPC and test a delayed duplicate reply."""

import hashlib
import json
import logging
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import grpc
import numpy as np
import torch
from lerobot.async_inference import helpers
from lerobot.async_inference.configs import PolicyServerConfig
from lerobot.transport import services_pb2 as pb
from lerobot.transport import services_pb2_grpc as rpc

from async_no_motor import NET, PIN, init_client, load_pinned

# Suppress creation of cwd/logs on module import. Request handling and transport are unchanged.
with patch.object(helpers, "get_logger", logging.getLogger):
    from lerobot.async_inference.policy_server import PolicyServer
    from lerobot.async_inference.robot_client import RobotClient

HERE = Path(__file__).parent


def fingerprint(observation):
    h = hashlib.sha256()
    for name in sorted(observation):
        arr = np.ascontiguousarray(observation[name])
        h.update(repr((name, arr.shape, str(arr.dtype))).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


class ArchiveServer(PolicyServer):
    def __init__(self, library):
        super().__init__(
            PolicyServerConfig(fps=50, inference_latency=0, obs_queue_timeout=5)
        )
        self.library = library
        self.fixture = {}
        self.trace = []
        self.held = threading.Event()
        self.release = threading.Event()

    def _predict_action_chunk(self, obs):
        digest = fingerprint(obs.get_observation())
        uid, frame, actions = self.fixture[digest]
        if obs.metadata.get("test_late_duplicate"):
            self.held.set()
            assert self.release.wait(10), "delay injector was not released"
        self.trace.append(
            {
                "uid": uid,
                "video_frame": frame,
                "fingerprint": digest,
                "source_step": obs.timestep,
            }
        )
        return self.library.PolicyServer._time_action_chunk(
            self, obs.timestamp, list(torch.from_numpy(actions).unbind()), obs.timestep
        )


def get_payload(uid, frame):
    with np.load(NET / f"obs-V100-{uid}-{frame}.npz", allow_pickle=False) as raw:
        return {name: raw[name] for name in raw}


def slots(client):
    return [int(a.timestep) for a in client.action_queue.queue]


def consume(client, through):
    before = client.latest_action
    for step in range(before + 1, through + 1):
        client.control_loop_action()
        assert client.latest_action == step
    return list(range(before + 1, through + 1))


def run_episode(uid, frames, degrees, lib, server, stub):
    observations = []
    names = [f"test_joint_{i}" for i in range(7)]
    clients = {}
    for strategy, weighted in (("weighted", True), ("latest_only", False)):
        for after in (21, 49):
            clients[strategy, after], _ = init_client(
                lib, {"names": names}, 0.5, weighted
            )
    for f in frames:
        payload = get_payload(uid, f)
        expected = degrees[f"degrees_{uid}_{f}"]
        assert payload["front"].shape == payload["wrist"].shape == (480, 640, 3)
        assert payload["state"].shape == (7,) and payload["tactile"].shape == (2,)
        assert expected.shape == (50, 7)
        server.fixture[fingerprint(payload)] = uid, f, expected.copy()
        observations.append(payload)
    requester = SimpleNamespace(
        running=True, logger=logging.getLogger("probe-client"), stub=stub
    )
    stamps = []

    def submit(idx, step, *, duplicate=False):
        stamp = stamps[0] if duplicate else time.time()
        if not duplicate:
            stamps.append(stamp)
        obs = helpers.TimedObservation(stamp, step, observations[idx], must_go=True)
        if duplicate:
            obs.metadata["test_late_duplicate"] = True
        begin = time.perf_counter_ns()
        future = stub.GetActions.future(pb.Empty(), timeout=15)
        assert RobotClient.send_observation(requester, obs)
        return future, begin

    def receive(submitted, frame_index, first):
        future, begin = submitted
        payload = future.result(timeout=15).data
        returned = time.perf_counter_ns()
        assert payload
        actions = pickle.loads(payload)  # Both endpoints use trusted observations and weights from this process.
        expected = degrees[f"degrees_{uid}_{frames[frame_index]}"]
        assert [a.timestep for a in actions] == list(range(first, first + 50))
        assert all(isinstance(a, helpers.TimedAction) for a in actions)
        np.testing.assert_array_equal(
            torch.stack([a.action for a in actions]).numpy(), expected
        )
        trace.append(
            {
                "frame": frames[frame_index],
                "first": first,
                "last": first + 49,
                "input_array_bytes": sum(
                    v.nbytes for v in observations[frame_index].values()
                ),
                "response_bytes": len(payload),
                "request_to_read_ms": (returned - begin) / 1e6,
                "source_timestamp": actions[0].timestamp,
                "action_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
            }
        )
        return actions

    trace = []
    initial = receive(submit(0, 0), 0, 0)
    for c in clients.values():
        c._aggregate_action_queues(initial, c.config.aggregate_fn)
        assert slots(c) == list(range(50))
        consume(c, 11)
    server.held.clear()
    server.release.clear()
    old_future = submit(0, 0, duplicate=True)
    assert server.held.wait(5)
    new_future = submit(1, 11)
    for c in clients.values():
        consume(c, 16)
    newer = receive(new_future, 1, 11)
    for (_, through), c in clients.items():
        c._aggregate_action_queues(newer, c.config.aggregate_fn)
        assert slots(c) == list(range(17, 61))
        consume(c, through)
    server.release.set()
    older = receive(old_future, 0, 0)
    assert older[0].timestamp == initial[0].timestamp < newer[0].timestamp
    branches = {}
    for (strategy, through), c in clients.items():
        before = slots(c)
        before_values = {a.timestep: a.action.clone() for a in c.action_queue.queue}
        c._aggregate_action_queues(older, c.config.aggregate_fn)
        after = slots(c)
        assert after == list(range(through + 1, 50))
        assert sorted(set(before) - set(after)) == list(range(50, 61))
        change = None
        if after:
            idx = after[0]
            expected = c.config.aggregate_fn(before_values[idx], older[idx].action)
            actual = c.action_queue.queue[0].action
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            change = float(torch.max(torch.abs(actual - before_values[idx])))
            assert change > 0
            consume(c, idx)
        branches[f"{strategy}_after_{through}"] = {
            "before": before,
            "after": after,
            "discarded_already_executed_steps": through + 1,
            "lost_future_tail": list(range(50, 61)),
            "first_remaining_step_max_change_deg": change,
        }
    return {
        "views": ["front", "wrist"],
        "observation_video_frames": list(frames),
        "first_action": 0,
        "after_newer_reply_after_step_16": list(range(17, 61)),
        "replies_in_arrival_order": trace,
        "late_duplicate_branches": branches,
    }


def main():
    library, sources = load_pinned()
    # Use the project's matching TimedAction wire class. The pinned dataclass has the same public accessors.
    library.TimedAction = helpers.TimedAction
    service = ArchiveServer(library)
    net = grpc.server(ThreadPoolExecutor(max_workers=4))
    rpc.add_AsyncInferenceServicer_to_server(service, net)
    port = net.add_insecure_port("127.0.0.1:0")
    assert port > 0
    net.start()
    result = {
        "transport": "gRPC over real TCP loopback, same process, ephemeral port",
        "grpc_version": grpc.__version__,
        "upstream_pin": PIN,
        "pinned_source": sources,
        "fixture": "audit-V100-1890785.npz; archived 10-step A; ground truth reply identity verified on the server from all received observation arrays and at client on every float",
        "fault": "an extra must_go copy of the initial observation and concurrent GetActions; later reply delivered before duplicate via server event; not the stock client's one-in-flight pattern",
        "episodes": {},
    }
    try:
        with (
            grpc.insecure_channel(f"127.0.0.1:{port}") as channel,
            np.load(NET / "audit-V100-1890785.npz") as degrees,
        ):
            grpc.channel_ready_future(channel).result(timeout=5)
            stub = rpc.AsyncInferenceStub(channel)
            for uid, pair in (("7816e7b8", (350, 450)), ("9d6d8602", (400, 550))):
                stub.Ready(pb.Empty(), timeout=5)
                result["episodes"][uid] = run_episode(
                    uid, pair, degrees, library, service, stub
                )
    finally:
        service.release.set()
        net.stop(0).wait(5)
    result["server_received"] = service.trace
    assert len(service.trace) == 6
    (HERE / "loopback.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
