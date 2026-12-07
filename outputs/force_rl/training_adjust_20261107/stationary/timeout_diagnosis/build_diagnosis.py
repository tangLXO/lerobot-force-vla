"""Summarize an existing failed run and check fault ordering without hardware I/O."""

import ast
import hashlib
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace


REPO = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
RUN = REPO / "outputs/force_teacher_tuning/66ce5b40aea443b0974d2b4cf9160705/run"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_fault_order():
    # Compile only the two existing methods. No runtime/hardware module is imported.
    path = REPO / "src/lerobot/force_control/runtime.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ForceRuntime")
    methods = [node for node in original.body if isinstance(node, ast.FunctionDef)
               and node.name in {"_fault", "_close_force_subscription"}]
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])), str(path), "exec"), namespace)
    probe_type = type("OfflineFaultOrderProbe", (), {name: namespace[name] for name in ("_fault", "_close_force_subscription")})
    entered, release, stopped = threading.Event(), threading.Event(), threading.Event()
    events = []

    def unsubscribe(_):
        events.append("unsubscribe_enter")
        entered.set()
        if not release.wait(2):
            raise RuntimeError("offline probe did not release its mock barrier")
        events.append("unsubscribe_exit")

    def stop(_):
        events.append("emergency_stop")
        stopped.set()
        return {"status": "offline_mock_only"}

    probe = probe_type()
    probe._fault_disposition = None
    probe.rl_control = object()
    probe.clock = time.perf_counter_ns
    probe.controller = SimpleNamespace(fault=lambda _: events.append("controller_fault"))
    probe.safety = SimpleNamespace(latch_fault=lambda _: events.append("safety_fault"))
    probe.sensor = SimpleNamespace(unsubscribe=unsubscribe)
    probe._force_subscription = object()
    probe._invalidate_reference = lambda **_: events.append("invalidate_reference")
    probe.device = SimpleNamespace(emergency_stop=stop)
    worker = threading.Thread(target=probe._fault, args=("offline_test",))
    worker.start()
    assert entered.wait(2)
    stopped_while_unsubscribe_blocked = stopped.wait(0.03)
    release.set()
    worker.join(2)
    assert not worker.is_alive()
    assert not stopped_while_unsubscribe_blocked and stopped.is_set()
    return {"hardware_io": False, "actual_source_methods_used": True,
            "stop_called_while_mock_unsubscribe_blocked": stopped_while_unsubscribe_blocked,
            "event_order": events,
            "limit": "Verifies the dependency, not the duration of the original unsubscribe."}


def main():
    control = RUN / "stream/control.jsonl"
    raw = RUN / "stream/raw_force.jsonl"
    manifest = json.loads((RUN / "stream/manifest.json").read_text(encoding="utf-8"))
    result = json.loads((RUN / "result.json").read_text(encoding="utf-8"))
    first_fault = first_finished = first_saved = previous = None
    with control.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if first_finished is None and row.get("rl", {}).get("requested_stage") == "finished":
                first_finished = row
            if first_saved is None and row.get("rl", {}).get("saved"):
                first_saved = row
            if row.get("joint_error") and first_fault is None:
                first_fault = row
                prior = previous
                break
            previous = row
    assert first_fault["tick_id"] == 19294
    origin = first_fault["tick_start_ns"]
    offset = lambda value: (value - origin) / 1e6
    fault_time = next(row["fault_timestamp_ns"] for row in first_fault["rl_reward"] if row.get("terminated"))
    disposition = first_fault["fault_disposition"]
    events = first_fault["device_io_evidence"]["events"]
    command_attempt = next(row["timestamp_ns"] for row in events if row["kind"] == "command_attempt")
    native = []
    with raw.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if origin - 20_000_000 <= row["timestamp_ns"] <= origin + 240_000_000:
                native.append(row)
            elif row["timestamp_ns"] > origin + 240_000_000:
                break
    publication_gaps = []
    for previous, row in zip(native, native[1:]):
        gap = (row["arrival_timestamp_ns"] - previous["arrival_timestamp_ns"]) / 1e6
        if gap > 15:
            publication_gaps.append({"sequence": row["sequence"], "gap_ms": gap,
                                     "measurement_offset_ms": offset(row["timestamp_ns"]),
                                     "publication_offset_ms": offset(row["arrival_timestamp_ns"])})
    cadence = [(b["timestamp_ns"] - a["timestamp_ns"]) / 1e6 for a, b in zip(native, native[1:])]
    pause = json.loads((OUT / "offline_pause_probe.json").read_text(encoding="utf-8"))
    gc_events = manifest.get("metadata", {}).get("gc_events", [])
    report = {
        "run_uid": first_fault["run_uid"], "hardware_io_this_diagnosis": False,
        "source_or_configuration_edits": False, "origin_perf_counter_ns": origin,
        "initiating_fault_tick": first_fault["tick_id"], "error": first_fault["joint_error"],
        "timeline_offsets_ms": {
            "query_budget_deadline": offset(first_fault["joint_snapshot"]["deadline_ns"]),
            "device_events": [{"kind": row["kind"], "offset_ms": offset(row["timestamp_ns"]),
                               "data_hex": row["data_hex"]} for row in events],
            "fault_entry": offset(fault_time),
            "emergency_stop_receipt_start": offset(disposition["send_start_ns"]),
            "fault_to_disable_command_attempt": (command_attempt - fault_time) / 1e6,
            "last_healthy_tick": prior["tick_id"],
            "stage_finished": offset(first_finished["tick_start_ns"]),
            "learner_saved_receipt_first_observed": offset(first_saved["tick_start_ns"]),
        },
        "feedback": {
            "query_status_code": disposition["per_joint_results"][0]["intermediate_feedback"][0]["status_code"],
            "disable_status_code": disposition["per_joint_results"][0]["feedback"]["status_code"],
            "disabled_feedback_observed": disposition["disabled_feedback_observed"],
        },
        "sensor_native_cadence_ms": {"minimum": min(cadence), "maximum": max(cadence)},
        "parent_sensor_publication_gaps": publication_gaps,
        "gc_events_recorded": gc_events,
        "offline_fault_order": check_fault_order(),
        "offline_save_probe": [{key: item[key] for key in ("operation", "duration_ms", "heartbeat_max_gap_ms", "heartbeat_gaps_over_15ms")}
                               for item in pause["checks"]],
        "original_dataset_tree_and_mtimes_preserved_by_probe": pause["source_tree_and_mtimes_unchanged"],
        "conclusions": {
            "confirmed": [
                "The first failure was a query observed after its 15 ms absolute deadline.",
                "Parent sensor publication stalled while native child measurements continued.",
                "Fault handling waits for sensor unsubscribe before attempting motor disable.",
                "Same-process Dataset save can delay another Python thread beyond the query budget in an offline replay.",
                "Status 13 was observed in disable feedback after the initial query overrun; disable was not confirmed."
            ],
            "leading_hypothesis": "Same-process Sidecar finalization contended with the Owner and sensor receiver; blocking pre-disable unsubscribe amplified the communication gap.",
            "unresolved": [
                "No native serial/ETW or thread-stack trace exists for the original 41 ms query overrun.",
                "The exact save operation and GIL, OS scheduling, lock, USB contributions cannot be separated retrospectively.",
                "The original 178 ms pre-emergency-stop interval has no unsubscribe entry/exit timestamps.",
                "Offline save reproduces budget violations, not the full original 41/126/179 ms sequence."
            ]
        },
        "saved_run_errors": result["errors"],
        "evidence_sha256": {str(path.relative_to(REPO)): digest(path) for path in (
            control, raw, RUN / "stream/manifest.json", RUN / "result.json",
            REPO / "src/lerobot/force_control/runtime.py", REPO / "src/lerobot/force_rl/sidecar.py",
            REPO / "src/lerobot/sensors/x518/sensor_x518.py")},
    }
    path = OUT / "diagnosis.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"report": str(path), "timeline": report["timeline_offsets_ms"],
                      "sensor_cadence_ms": report["sensor_native_cadence_ms"],
                      "publication_gaps": publication_gaps[:5],
                      "fault_order": report["offline_fault_order"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
