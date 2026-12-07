"""End-to-end event faults on one recorded bottle, final local candidate and memory-only Owner."""

import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT / "examples/force_teacher"))
from b601_system import RUNS, SystemConsumer, Trial
from lerobot.force_control.async_plan import Attempt
from lerobot.robots.rebot_b601_follower.control_protocol import encode_disable


def packet(trial, scope, frame):
    source = trial.frames[frame]
    now = source["decision_anchor_ns"]
    observation = {
        "attempt": vars(scope),
        "sequence": frame,
        "source_ns": now,
        "frame": frame,
        "source_joints_deg": source["state_deg"][:6],
    }
    # Deliberate event/position oracle: no model or network inference is claimed.
    reply = {
        **observation,
        "returned_ns": now,
        "delta_arm_deg": [[0.0] * 6] * 50,
        "grasp_authorization_probability": 1.0,
        "release_permission_probability": 0.0,
        "target_force_N": 5.0,
    }
    return observation, reply


def counts(consumer):
    return Counter(call for call, _ in consumer.owner.runtime.device.calls)


def check_disposition(consumer, trial, receipt, counts_at_stop):
    configured = trial.cfg["b601"]["control"]
    assert receipt["action"] == configured["fault_action"] == "disable_selected"
    assert receipt["status"] == "submitted_to_memory"
    assert receipt["hardware_ack"] == "unknown" and receipt["hardware_stop_confirmed"] is False
    names = configured["fault_joint_names"]
    expected = {name: encode_disable(trial.maps[name][0]).hex() for name in names}
    assert receipt["packets_hex"] == expected
    for wire in receipt["packets_hex"].values():
        assert bytes.fromhex(wire)[-9:-1] == bytes([255] * 7 + [253])
    final = counts(consumer)
    assert final["memory_send"] == counts_at_stop["memory_send"]
    assert final["memory_fault"] == counts_at_stop["memory_fault"] == 1
    return {
        "disable_addresses": {n: trial.maps[n][0] for n in names},
        "receipt": receipt,
        "ordinary_send_calls_after_fault": final["memory_send"] - counts_at_stop["memory_send"],
        "fault_dispositions_encoded": final["memory_fault"],
    }


def exercise(trial, folder, label, revision=0):
    scope = Attempt("manual-test-only", revision, "one-bottle-grasp", 0, trial.meta["config"]["object_id"])
    consumer = SystemConsumer(trial, scope, folder / label)
    at_contact = label in {"withdraw_then_contact", "unexpected_contact", "allowed_contact"}
    first = 380 if at_contact else 1
    injection = 387 if at_contact else 8
    last = injection + 5
    records = []
    pending = {}
    before = 0
    call_snapshot = None
    stopped_frame = None
    for i in range(last + 1):
        t = trial.frames[i]["decision_anchor_ns"]
        obs, reply = packet(trial, scope, i)
        pending[i] = reply
        if i < first:
            consumer.on_tick(i, t, t)
            continue
        if not at_contact and i == injection:
            before = counts(consumer)["memory_send"]
            if label in {"task_cancelled", "task_replaced"}:
                consumer.local_event(label, t)
        if i == 385 and label == "withdraw_then_contact":
            reply = None
        if i == 386 and label == "withdraw_then_contact":
            consumer.local_event("withdraw_grasp", t)
            reply = {**pending[385], "returned_ns": t}
        if i >= 387 and label == "withdraw_then_contact":
            reply = None
        if i == 387 and label == "unexpected_contact":
            assert consumer.events.grasp_allowed(t)
            consumer.local_event("unexpected_contact", t)
        if label == "out_of_order":
            if i == 3:
                reply = None
            elif i == 5:
                older = {**pending[3], "returned_ns": t}
                broken = {**reply, "target_force_N": None}
                reply = [
                    older,
                    broken,
                    {**pending[3], "attempt": {**vars(scope), "revision": 999}, "returned_ns": t},
                ]
            elif i == injection:
                consumer.local_event("link_disconnected", t)
        if label == "new_revision" and i == first:
            old = {**reply, "attempt": {**vars(scope), "revision": revision - 1}}
            reply = [old, reply]
        if label == "new_revision" and i == injection:
            consumer.local_event("task_cancelled", t)
        if label == "allowed_contact" and i == 390:
            consumer.local_event("task_cancelled", t)
        if consumer.stop:
            # Continue offering old and fresh packets through the normal consumer after stop.
            stale = {**pending[first], "returned_ns": t}
            reply = [stale, pending[i]]
        d = consumer.on_tick(i, t, t, obs, reply)
        records.append(
            {
                k: d.get(k)
                for k in (
                    "frame",
                    "phase",
                    "disposition",
                    "plan_sequence",
                    "stop",
                    "send_status",
                    "feedback_stage",
                    "student_used",
                    "gripper_source",
                    "force_N",
                )
            }
        )
        if d.get("stop") and stopped_frame is None:
            assert d["phase"] == "FAULT" and d["send_status"] != "submitted"
            stopped_frame = i
            call_snapshot = counts(consumer)
            assert call_snapshot["memory_send"] > 0
    assert stopped_frame is not None and call_snapshot
    receipt = consumer.owner.runtime.device.fault_receipt
    summary = consumer.close()
    latch = check_disposition(consumer, trial, receipt, call_snapshot)
    end = [r for r in records if r["frame"] >= stopped_frame]
    assert not any(r["send_status"] == "submitted" for r in end)
    assert consumer.queue.phase == "closed" and not consumer.queue.grasp_allowed(
        trial.frames[last]["decision_anchor_ns"]
    )
    events = [r for r in consumer.packet_events if r["frame"] >= (384 if at_contact else 3)]
    if before:
        assert call_snapshot["memory_send"] == before
    if label == "withdraw_then_contact":
        assert stopped_frame == 387 and receipt["reason"] == "contact_without_live_authorization_or_target"
        assert any(r["frame"] == 386 and r.get("grasp") == "revoked" for r in events)
        assert records[-(last - 386 + 1)]["gripper_source"] == "explicit_wait_for_grant"
        assert summary["reset"] is None and summary["gru_ticks"] == 0
    if label == "allowed_contact":
        assert summary["reset"] == 387 and summary["gru_ticks"] > 0
    if label in {"unexpected_contact", "task_replaced", "task_cancelled"}:
        assert stopped_frame == injection and receipt["reason"] == label
    if label == "out_of_order":
        assert [r["arm"] for r in events if r["frame"] == 5] == [
            "superseded",
            "invalid_packet",
            "wrong_attempt",
        ]
        assert next(r for r in records if r["frame"] == 5)["plan_sequence"] == 4
    if label == "new_revision":
        first_replies = [r["arm"] for r in consumer.packet_events if r["frame"] == first]
        assert first_replies == ["wrong_attempt", "accepted"] and summary["submitted_ticks"] > 0
        events = consumer.packet_events[:2] + events
    return {
        "attempt": vars(scope),
        "fault_frame": stopped_frame,
        "ordinary_sent_before_fault": summary["submitted_ticks"],
        "reset": summary["reset"],
        "gru_ticks": summary["gru_ticks"],
        "post_fault_ticks": len(end) - 1,
        "ticks": records,
        "packet_results": events,
        "fault": latch,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial = Trial(RUNS, "7816e7b8")
    cases = (
        "task_replaced",
        "task_cancelled",
        "new_revision",
        "out_of_order",
        "unexpected_contact",
        "withdraw_then_contact",
        "allowed_contact",
    )
    with TemporaryDirectory() as scratch:
        results = {k: exercise(trial, Path(scratch), k, revision=int(k == "new_revision")) for k in cases}
    report = {
        "run_uid": trial.annotation["run_uid"],
        "episode_uid": trial.meta["episode_uid"],
        "clock": "recorded monotonic timelines, virtual consumption",
        "fixture": "artificial zero source-relative six-axis reference, 5 N, explicit grant and suppress release; actual bottle video timeline/joint and native force samples",
        "results": results,
    }
    (OUT / "owner_event_faults.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(
        [
            (
                k,
                r["fault_frame"],
                r["fault"]["receipt"]["reason"],
                r["ordinary_sent_before_fault"],
                r["gru_ticks"],
            )
            for k, r in results.items()
        ]
    )
