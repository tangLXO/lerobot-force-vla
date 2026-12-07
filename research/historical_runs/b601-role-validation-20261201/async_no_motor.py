"""Rehearse pinned official queue methods using two recorded clocks, real request timings and a memory-only receiver."""

import argparse
import ast
import csv
import hashlib
import json
import logging
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from lerobot.force_control.owner import OwnerService
from lerobot.force_control.policy_bridge import OwnerPolicyBridge
from lerobot.force_control.runtime import (
    ArmIntent,
    ArmMailbox,
    ControlPhase,
    ForceRuntime,
    RuntimeConfig,
)
from lerobot.utils.feature_utils import build_dataset_frame

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
REPO = Path(r"C:/Users/BEAR/Desktop/lerobot-force-vla")
PIN = "b6ec0060779550c0a157ae34feb89e0cf86012a8"
NET = RUNS / "b601-algorithm-round2-20261201/network"
CTRL = RUNS / "pi0-b601-release-sampling-20261201"
JOINT = RUNS / "b601-execution-replay-20261201"
ANNOT = RUNS / "pi0-b601-history-learning-20261201/annotations.csv"
H = 50
MS = 1e6


def csvrows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def writecsv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_pinned(*, project=False):
    """Execute selected function bodies verbatim; omit hardware/network constructors, decorators and module log files."""
    module = ModuleType("b601_upstream_queue_probe")
    sys.modules[module.__name__] = module
    ns = vars(module)
    ns.update(
        {
            "dataclass": dataclass,
            "field": field,
            "torch": torch,
            "Queue": Queue,
            "time": time,
            "logging": logging,
            "build_dataset_frame": build_dataset_frame,
            "OBS_STR": "observation",
            "OBS_STATE": "observation.state",
        }
    )
    module.project = project
    receipts = {}
    requests = {
        "helpers.py": {
            "TimedData": None,
            "TimedAction": None,
            "TimedObservation": None,
            "make_lerobot_observation": None,
            "extract_state_from_raw_observation": None,
            "_compare_observation_states": None,
            "observations_similar": None,
        },
        "robot_client.py": {
            "RobotClient": {
                "_aggregate_action_queues",
                "actions_available",
                "_action_tensor_to_action_dict",
                "control_loop_action",
                "_ready_to_send_observation",
                "control_loop_observation",
            }
        },
        "policy_server.py": {
            "PolicyServer": {"_obs_sanity_checks", "_enqueue_observation", "_time_action_chunk"}
        },
    }
    for filename, needed in requests.items():
        filename_in_tree = f"src/lerobot/async_inference/{filename}"
        if project:
            blob = (REPO / filename_in_tree).read_bytes()
        else:
            blob = subprocess.check_output(["git", "-C", str(REPO), "show", f"{PIN}:{filename_in_tree}"])
        receipts[filename] = {"sha256": hashlib.sha256(blob).hexdigest(), "members": {}}
        tree = ast.parse(blob.decode("utf-8"))
        chunks = ["from __future__ import annotations"]
        for node in tree.body:
            if getattr(node, "name", "") not in needed:
                continue
            chosen = needed[node.name]
            if chosen is not None:
                funcs = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in chosen]
                assert {f.name for f in funcs} == chosen
                receipts[filename]["members"][node.name] = {f.name: f.lineno for f in funcs}
                node.bases = []
                node.keywords = []
                node.body = funcs
            chunks.append(ast.unparse(node))
        exec(compile("\n\n".join(chunks), filename, "exec"), ns)  # noqa: S102 - enumerated local sources only
    ns["RobotClient"].logger = ns["PolicyServer"].logger = logging.getLogger("no-motor")
    return module, receipts


def inputs():
    outputs = {}
    for a in csvrows(ANNOT):
        if a["split"] != "held_out":
            continue
        uid = a["run"]
        p = RUNS.parent / "data/b601_demos" / a["root"]
        with (p / "teacher" / a["episode_uid"] / "frames.jsonl").open(encoding="utf8") as f:
            frames = [json.loads(line) for line in f]
        times = np.array([r["decision_anchor_ns"] for r in frames])
        times = (times - times[0]) / MS
        names = json.loads((p / "meta/info.json").read_text())["features"]["action"]["names"]
        proper = np.load(JOINT / f"joint_{uid}.npz")["current"]
        archive = np.load(CTRL / f"mode_{uid}.npz")
        outputs[uid] = {
            "ann": a,
            "times": times,
            "names": names,
            "obs": [dict(zip(names, r["state_deg"], strict=True)) for r in frames],
            "goals": np.array([r["action_deg"] for r in frames]),
            "known": proper,
            "mode": archive["probabilities"][1],
            "teacher": archive["truth"],
        }
    return outputs


def init_client(lib, e, threshold, weighted):
    client = lib.RobotClient()
    client.latest_action_lock = threading.Lock()
    client.action_queue_lock = threading.Lock()
    client.action_queue = Queue()
    client.action_queue_size = []
    client.latest_action = -1
    client.action_chunk_size = -1
    client._chunk_size_threshold = threshold
    client.must_go = threading.Event()
    client.must_go.set()
    client.config = SimpleNamespace(
        aggregate_fn=(lambda old, new: 0.3 * old + 0.7 * new) if weighted else (lambda old, new: new)
    )
    sink = []
    client.robot = SimpleNamespace(action_features=e["names"], send_action=lambda a: sink.append(a) or a)
    client._observation_provider = client._action_consumer = None
    client.config.aggregate_fn_name = "weighted_average" if weighted else "latest_only"
    client.config.always_process_observations = not weighted
    return client, sink


def init_server(lib, e):
    srv = lib.PolicyServer()
    srv.config = SimpleNamespace(environment_dt=0.02)
    srv.last_processed_obs = None
    srv._predicted_timesteps_lock = threading.Lock()
    srv._predicted_timesteps = set()
    srv.observation_queue = Queue(maxsize=1)
    srv.lerobot_features = {"observation.state": {"dtype": "float32", "shape": (7,), "names": e["names"]}}
    return srv


def rhs(deg, mode):
    return list(torch.as_tensor(deg, dtype=torch.float32).unbind()), mode


def run_episode(lib, e, delays, config, real, *, free_inline=False):
    name, wall, detached, always, threshold = config
    client, sink = init_client(lib, e, threshold, not always)
    srv = init_server(lib, e)
    times = e["times"]
    n = len(times)
    uid = e["ann"]["run"]
    tags = {}
    sources = {}
    status = Counter()
    per_tick = []
    packets = []
    origins = set()
    active = None
    uploads = []
    sending_until = -1.0
    wallframe = 0
    last_plan_seq = -1
    if lib.project:
        mb = ArmMailbox()
        fixture = SimpleNamespace(
            arm_mailbox=mb,
            config=RuntimeConfig(
                arm_intent_required=True, joint_names=tuple(n.removesuffix(".pos") for n in e["names"])
            ),
            epoch=0,
            mode="STUDENT",
            _hybrid_leader_required=False,
            controller=SimpleNamespace(phase=ControlPhase.FORCE_TRACK),
        )

        fixture.post_arm_intent = lambda intent: ForceRuntime.post_arm_intent(fixture, intent)
        service = SimpleNamespace(runtime=fixture, _submission_lock=threading.Lock(), _arm_version=-1)

        def submit(goals, *, captured_ns, epoch, metadata):
            OwnerService.submit_arm_intent(
                service, goals, captured_ns=captured_ns, epoch=epoch, metadata=metadata
            )
            try:
                ForceRuntime._arm_intent(fixture, round(request_clock * 1_000_000), None)
                verdict = "accepted"
            except RuntimeError as exc:
                verdict = str(exc)
            status["owner_replay_" + verdict] += 1
            sink.append(goals)

        project_bridge = SimpleNamespace(
            action_features=e["names"], owner=SimpleNamespace(submit_arm_intent=submit), checkpoint="A"
        )
        client._action_consumer = lambda t: OwnerPolicyBridge.consume(project_bridge, t)

    # Samples from one V100 RPC trial provide the measured roundtrip, server and upload-ack duration triplets.
    def dispatch(obs):
        src = wallframe
        seq = status["sent"]
        d = delays[seq % len(delays)]
        obs.timestamp = times[src] / 1000
        if lib.project:
            obs.metadata.update(source_capture_ns=round(times[src] * 1_000_000), owner_epoch=0)
        if wall:
            obs.timestep = src
        if always:
            obs.must_go = True
        rtt = float(d["roundtrip_ms"])
        server = float(d["server_ms"])
        ack = float(d["upload_ack_ms"])
        overhead = max(0.0, rtt - server)
        ingress = min(ack, overhead)  # network split unknown: maximize uplink within measured budget
        value = (obs, src, seq, rtt - ingress, src + H)
        uploads.append((request_clock + ingress, value))
        sources[id(obs)] = value
        status["sent"] += 1
        return request_clock + ack

    def start_pending(now):
        nonlocal active
        if active is not None or srv.observation_queue.empty():
            return
        obs = srv.observation_queue.get_nowait()
        o, src, seq, service, _expire = sources.pop(id(obs))
        srv._predicted_timesteps.add(obs.get_timestep())
        srv.last_processed_obs = obs
        active = (now + service, o, src, seq)
        origins.add(src)
        status["started"] += 1

    def finish(req, now, current_wall):
        nonlocal last_plan_seq
        _at, obs, src, seq = req
        # Before a new block arrive, record genuine old-step / overlapping / truncated behavior.
        if wall:
            client.latest_action = max(client.latest_action, current_wall - 1)
        idx0 = obs.get_timestep()
        p = e["mode"][src]
        if (uid, src) in real:
            q = real[uid, src]
            kind = "trained_A"
        elif src % 50 == 0 and src + H <= n:
            q = e["known"][src : src + H]
            kind = "trained_A"
        else:
            ix = np.minimum(src + np.arange(H), n - 1)
            q = e["goals"][ix]
            kind = "teacher_angles_queue_payload"
        arr, _ = rhs(q, p)
        timed = (
            srv._time_action_chunk(obs.timestamp, arr, idx0, metadata=obs.metadata)
            if lib.project
            else srv._time_action_chunk(obs.timestamp, arr, idx0)
        )
        old = {z.get_timestep() for z in client.action_queue.queue}
        accepted = {z.get_timestep() for z in timed if z.get_timestep() > client.latest_action}
        status["receiver_past_step_drops"] += H - len(accepted)
        status["overlap_slots"] += len(old & accepted)
        status["discarded_uncovered_old_tail"] += len(old - accepted)
        client._aggregate_action_queues(timed, client.config.aggregate_fn)
        tags.clear()
        tags.update({idx: (src, idx - idx0, seq, kind) for idx in accepted})
        client.action_chunk_size = H
        client.must_go.set()
        last_plan_seq = seq
        status["returned"] += 1
        packets.append(
            {
                "uid": uid,
                "scenario": name,
                "source_frame": src,
                "start_step": idx0,
                "return_ms": now,
                "returned_age_ms": now - times[src],
                "accepted_step_count": len(accepted),
                "overlap_count": len(old & accepted),
                "payload": kind,
            }
        )

    # Compact continuous service model, assuming next GetActions can start when previous response arrives.
    def events_until(now, tick):
        nonlocal active
        while True:
            next_upload = uploads[0][0] if uploads else float("inf")
            next_finish = active[0] if active else float("inf")
            when = min(next_upload, next_finish)
            if when > now:
                return
            if next_finish <= next_upload:
                req = active
                active = None
                finish(req, when, tick)
                start_pending(when)
            else:
                _, value = uploads.pop(0)
                obs = value[0]
                was_full = srv.observation_queue.full()
                passed = srv._enqueue_observation(obs)
                status["server_admitted" if passed else "official_similarity_or_duplicate_skip"] += 1
                if passed and was_full:
                    status["server_overwrote_pending"] += 1
                start_pending(when)

    def callback_times():
        if free_inline:
            at = 0.0
            while at <= times[-1]:
                yield int(np.searchsorted(times, at, side="right") - 1), at
                at = max(at + 20.0, sending_until)
        else:
            yield from enumerate(times)

    # The real receive thread does not wait for the 50-Hz callback; same-tick deliveries are handled first.
    for f, now in callback_times():
        wallframe = f
        request_clock = now
        events_until(now, f)
        can_tick = detached or now >= sending_until
        if wall:
            while client.actions_available() and client.action_queue.queue[0].get_timestep() < f:
                z = client.action_queue.get_nowait()
                tags.pop(z.get_timestep(), None)
                status["expired_wall_slot"] += 1
        sent = False
        src = off = step = None
        age = None
        mode = None
        at_phase = False
        if can_tick and client.actions_available():
            queued = client.action_queue.queue[0]
            step = queued.get_timestep()
            src, off, _seq, kind = tags.pop(step)
            client.control_loop_action()
            sent = True
            age = now - times[src]
            mode = int(e["mode"][src, off] >= 0.5)
            at_phase = bool(mode == e["teacher"][f])
            status["other_action" if kind == "teacher_angles_queue_payload" else "learned_action"] += 1
        if can_tick and now >= sending_until and client._ready_to_send_observation():
            client.robot.get_observation = lambda f=f: dict(e["obs"][f])

            def send(obs):
                nonlocal sending_until
                sending_until = dispatch(obs)
                return True

            client.send_observation = send
            ret = client.control_loop_observation(e["ann"].get("task", uid))
            assert ret is not None
        per_tick.append(
            {
                "uid": uid,
                "scenario": name,
                "frame": f,
                "source_frame": src,
                "source_offset": off,
                "step": step,
                "accepted_action": int(sent),
                "age_ms": age,
                "mode_hold": mode,
                "mode_matches_teacher": int(at_phase) if sent else None,
                "prediction_slot_skew": (f - src - off if sent else None),
                "pending_depth": client.action_queue.qsize(),
                "latest_response": last_plan_seq,
                "missed_because": "upload_callback" if not can_tick else "" if sent else "queue_empty",
            }
        )
    assert len(sink) == sum(r["accepted_action"] for r in per_tick)
    consumed = [r for r in per_tick if r["accepted_action"]]
    after_first = [r for r in per_tick if not consumed or r["frame"] >= consumed[0]["frame"]]
    ages = np.array([r["age_ms"] for r in consumed])
    skews = np.array([r["prediction_slot_skew"] for r in consumed])
    air = [
        r for r in per_tick if int(e["ann"]["air_start"]) <= r["frame"] < int(e["ann"]["air_stop_exclusive"])
    ]
    stats = dict(status)
    stats.update(
        physical_frames=n,
        software_sent=len(consumed),
        empty_ticks=sum(r["missed_because"] == "queue_empty" for r in per_tick),
        blocked_upload_ticks=sum(r["missed_because"] == "upload_callback" for r in per_tick),
        first_sent_frame=(consumed[0]["frame"] if consumed else None),
        positive_throughput_after_start=len(consumed) / len(after_first),
        under_200=int(np.count_nonzero(ages <= 200)),
        source_age_ms_quantiles=[float(v) for v in np.quantile(ages, [0, 0.5, 0.95, 1])] if len(ages) else [],
        frame_skew_quantiles=[float(v) for v in np.quantile(skews, [0, 0.5, 0.95, 1])] if len(skews) else [],
        air={
            "frames": len(air),
            "no_action": sum(not r["accepted_action"] for r in air),
            "mode_follow_with_action": sum(r["mode_hold"] == 0 for r in air),
            "mode_hold_with_action": sum(r["mode_hold"] == 1 for r in air),
        },
    )
    return stats, per_tick, packets, origins


def queue_trials(lib, e):
    """Use actual RPC-returned trained 50x7 arrays, including weights/amplitudes, for client edge cases."""
    audit = np.load(NET / "audit-V100-1890785.npz")
    first = torch.from_numpy(audit["degrees_7816e7b8_350"])
    second = torch.from_numpy(audit["degrees_7816e7b8_450"])
    assert first.shape == second.shape == (50, 7) and not torch.equal(first, second)
    client, sink = init_client(lib, e, 0.5, True)
    srv = init_server(lib, e)
    packet = lambda q, base: srv._time_action_chunk(0, list(q.unbind()), base)

    def add(q, base):
        client._aggregate_action_queues(packet(q, base), client.config.aggregate_fn)
        client.action_chunk_size = 50

    assert client.actions_available() is False
    assert client.latest_action == -1
    add(first, 0)
    assert not client._ready_to_send_observation()
    for _ in range(25):
        client.control_loop_action()
    assert client.latest_action == 24 and client._ready_to_send_observation()
    assert np.array_equal(np.array(list(sink[-1].values()), dtype=np.float32), first[24].numpy())
    add(second, 24)
    buffered = list(client.action_queue.queue)
    assert [x.timestep for x in buffered] == list(range(25, 74))
    torch.testing.assert_close(buffered[0].action, 0.3 * first[25] + 0.7 * second[1], rtol=0, atol=0)
    torch.testing.assert_close(buffered[-1].action, second[49], rtol=0, atol=0)
    for _ in range(30):
        client.control_loop_action()
    before = client.action_queue.qsize()
    assert before == 19 and client.latest_action == 54
    add(first, 0)
    # Upstream rebuilds its queue solely from surviving incoming slots: a completely obsolete response clears its prior tail.
    assert not client.actions_available()
    # Wrong-task packet with high ABI-compatible step numbers is not rejected by the original joint-only queue.
    add(first, 1000)
    assert client.action_queue.qsize() == 50
    accepted_cross_task = client.action_queue.qsize()
    before_drain = len(sink)
    for _ in range(60):
        if client.actions_available():
            client.control_loop_action()
    assert not client.actions_available() and len(sink) - before_drain == 50
    return {
        "source": "archived school V100 ten-step gRPC angles, frames 350 and 450 (bottle)",
        "empty_consumer_motor_calls_zero": True,
        "first_refill_eligible_remaining": 25,
        "network_stops": {
            "queued_at_disconnect": 50,
            "consumer_ticks": 60,
            "fake_receiver_calls": 50,
            "last_10_new_commands": 0,
        },
        "overlap": {
            "latest_performed": 24,
            "new_base": 24,
            "accepted": [25, 73],
            "dropped_already_done": 1,
            "verified_weighted_overlap_absolute_error": 0,
        },
        "injected_fully_obsolete": {
            "latest_performed": 54,
            "incoming": [0, 49],
            "previously_valid_tail": before,
            "remaining_after_receive": 0,
        },
        "injected_old_task_high_step": {
            "new_task_type_or_revision_available_to_vanilla_queue": False,
            "accepted_slots": accepted_cross_task,
        },
    }


def existing_owner_examples():
    config = RuntimeConfig(arm_intent_required=True)
    mb = ArmMailbox()
    fixture = SimpleNamespace(
        arm_mailbox=mb,
        config=config,
        epoch=0,
        mode="STUDENT",
        _hybrid_leader_required=False,
        controller=SimpleNamespace(phase=ControlPhase.FORCE_TRACK),
    )
    source = 1_000_000_000
    ttl = int(config.command_ttl_ms * 1_000_000)
    sample = lambda revision, epoch: ArmIntent((("joint1.pos", 0.0),), revision, epoch, source, ttl)

    def read(age):
        try:
            return "accepted" if ForceRuntime._arm_intent(fixture, source + age, None) else "unused"
        except RuntimeError as exc:
            return str(exc)

    result = {
        "scope": "actual RuntimeConfig default, ArmMailbox and ForceRuntime._arm_intent",
        "ttl_ms": config.command_ttl_ms,
        "before_any_intent": read(0),
        "mailbox_accept_version_1": mb.put(sample(1, 0)),
        "at_deadline": read(ttl),
        "past_by_one_ns": read(ttl + 1),
        "before_observation": read(-1),
        "refused_duplicate_version": not mb.put(sample(1, 0)),
        "accepted_newer_same_source": mb.put(sample(2, 0)),
        "past_after_increment_version": read(ttl + 1),
    }
    mb.invalidate(1)
    fixture.epoch = 1
    result.update(old_epoch_refused=not mb.put(sample(9, 0)), after_handover=read(0))
    assert (
        result["at_deadline"] == "accepted"
        and result["past_by_one_ns"]
        == result["before_observation"]
        == result["past_after_increment_version"]
        == "arm_intent_ttl_expired"
    )
    assert (
        result["refused_duplicate_version"]
        and result["old_epoch_refused"]
        and result["before_any_intent"] == result["after_handover"] == "arm_intent_missing"
    )
    return result


@dataclass(frozen=True)
class ModePacket:
    task: str
    revision: int
    grasp: int
    epoch: int
    seq: int
    created: int
    execute_by: int
    kind: str


def guard_examples():
    """Candidate outer semantic guard, standalone fixture; deadline belongs to this event/case only."""
    active = ("place", 2, 7, 4)
    state = {"phase": "holding", "last_seq": 8, "contact_id": 7}

    def admit(p, now):
        if (p.task, p.revision, p.grasp, p.epoch) != active:
            return "scope_mismatch"
        if p.seq <= state["last_seq"]:
            return "duplicate_or_reordered"
        if not p.created <= now <= p.execute_by:
            return "outside_event_window"
        if p.kind != "release" or state["phase"] != "holding" or state["contact_id"] != p.grasp:
            return "wrong_transition"
        state["phase"] = "released"
        state["last_seq"] = p.seq
        return "release_once"

    def msg(seq, **changes):
        args = {
            "task": active[0],
            "revision": active[1],
            "grasp": active[2],
            "epoch": active[3],
            "seq": seq,
            "created": 300,
            "execute_by": 420,
            "kind": "release",
        }
        args.update(changes)
        return ModePacket(**args)

    rows = []
    for label, packet, now, expected in (
        ("previous_task", msg(80, task="pick"), 399, "scope_mismatch"),
        ("old_task_revision", msg(90, revision=1), 399, "scope_mismatch"),
        ("previous_grasp", msg(100, grasp=6), 399, "scope_mismatch"),
        ("old_owner_epoch", msg(500, epoch=3), 399, "scope_mismatch"),
        ("superseded", msg(7), 400, "duplicate_or_reordered"),
        ("future", msg(10), 250, "outside_event_window"),
        ("old_release_packet", msg(10), 421, "outside_event_window"),
        ("current_release_on_deadline", msg(10), 420, "release_once"),
        ("duplicate", msg(10), 420, "duplicate_or_reordered"),
        ("second_release_when_open", msg(11), 420, "wrong_transition"),
    ):
        actual = admit(packet, now)
        assert actual == expected
        rows.append([label, actual])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--origins-only", action="store_true")
    args = ap.parse_args()
    lib, receipts = load_pinned()
    eps = inputs()
    rows = csvrows(NET / "requests-V100.csv")
    real = {}
    for file in sorted(HERE.glob("async_policy_*.npz")):
        with np.load(file) as f:
            for key in f.files:
                uid, src = key.split("_")
                real[uid, int(src)] = f[key]
    trials = queue_trials(lib, eps["7816e7b8"])
    configs = [
        ("official_inline", False, False, False, 0.5),
        ("official_numbering_detached", False, True, False, 0.5),
        ("latest_only_detached", False, True, True, 0.5),
        ("wall_grid_half", True, True, True, 0.5),
        ("wall_grid_early", True, True, True, 1.0),
    ]
    results = {}
    ticks = []
    packets = []
    origins = {uid: set() for uid in eps}
    for uid, e in eps.items():
        for config in configs:
            d = [r for r in rows if int(r["steps"]) == 10]
            res, t, p, src = run_episode(lib, e, d, config, real)
            results[uid, config[0]] = res
            ticks.extend(t)
            packets.extend(p)
            origins[uid].update(src)
    request_list = {uid: sorted(fs) for uid, fs in origins.items()}
    (HERE / "async_origins.json").write_text(json.dumps(request_list, indent=2) + "\n", encoding="utf8")
    if args.origins_only:
        print("origins", [(k, len(v)) for k, v in request_list.items()])
        return
    assert real and all(
        r.get("other_action", 0) == 0 and r["learned_action"] == r["software_sent"] for r in results.values()
    )
    assert all(row["payload"] == "trained_A" for row in packets)
    summary = {
        "pinned_upstream": PIN,
        "methods": receipts,
        "queue_injections": trials,
        "local_owner_injections": existing_owner_examples(),
        "mode_guard_examples": guard_examples(),
        "latency_source": "b601-algorithm-round2-20261201/network/requests-V100.csv",
        "upstream_default_aggregate": "30% old + 70% new",
        "consumer_target_hz": 50,
        "episodes": {uid: {c[0]: results[uid, c[0]] for c in configs} for uid in eps},
    }
    writecsv(HERE / "async_ticks.csv", ticks)
    writecsv(HERE / "async_packets.csv", packets)
    (HERE / "async_results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    for (uid, label), r in results.items():
        print(
            uid,
            label,
            r["software_sent"],
            "/",
            r["physical_frames"],
            "first",
            r["first_sent_frame"],
            "empty/blocked",
            r["empty_ticks"],
            r["blocked_upload_ticks"],
            "age med",
            r["source_age_ms_quantiles"][1],
            "skew med",
            r["frame_skew_quantiles"][1],
            r["air"],
        )


if __name__ == "__main__":
    main()
