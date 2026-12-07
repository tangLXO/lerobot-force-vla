"""Cross-check every scored input against raw chronological slices and the saved training table."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def same(x, y):
    assert math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-9), (x, y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("C:/Users/BEAR/Desktop/lerobot-force-vla"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from lerobot.force_control.trace import validate_trace
    from lerobot.force_student.causal import CausalRegressionInference, OwnerObservationContext
    from lerobot.force_student.causal_replay import CausalTraceReplay

    torch.set_num_threads(1)
    checks = json.loads((args.output / "receipt.json").read_bytes())
    csv_rows = load_csv(args.output / "ticks.csv")
    scored = {(r["run"], int(r["tick"])): r for r in csv_rows}
    assert len(scored) == len(csv_rows) == 2735
    summary = load_csv(args.output / "by_run_phase.csv") + load_csv(args.output / "pooled_by_phase.csv")
    model = CausalRegressionInference(checks["checkpoint"]["path"])
    assert model.identity["features"] == ["force_left_N", "force_right_N", "force_mean_N", "force_target_N",
        "force_error_N", "reference_lead_deg", "dt_control_s", "force_age_s", "contact_estimate"]
    norm = model.normalization
    verified = set()
    for run in checks["runs"]:
        root = Path(run["root"])
        path, = root.glob("data/chunk-*/*.parquet")
        table = pq.read_table(path, columns=["frame_index", "action", "observation.tactile", "observation.force_target"]).to_pydict()
        assert table["frame_index"] == list(range(run["frames"]))
        actions = np.asarray(table["action"], dtype=np.float32)
        tactile = np.asarray(table["observation.tactile"], dtype=np.float32)
        targets = np.asarray(table["observation.force_target"], dtype=np.float32).reshape(-1)
        raw_path, = root.glob("raw/sensors/gripper_force/*.parquet")
        raw_rows = pq.read_table(raw_path, columns=["sequence", "timestamp_ns", "arrival_timestamp_ns",
            "values", "is_valid"]).to_pylist()
        raw_by_sequence = {x["sequence"]: x for x in raw_rows}
        assert len(raw_by_sequence) == len(raw_rows)
        sync_path, = root.glob("raw/sync/*.parquet")
        sync = pq.read_table(sync_path, columns=["frame_index", "frame_anchor_ns", "sensors"]).to_pylist()
        assert [x["frame_index"] for x in sync] == list(range(run["frames"]))
        buf = deque(maxlen=20)
        ctrl, = root.glob("teacher/*/control.jsonl")
        with ctrl.open("rb") as fp:
            for row in map(json.loads, fp):
                buf.append(row)
                if row.get("gripper_action_source") != "teacher":
                    continue
                key = (run["run"], row["tick_id"])
                record = scored[key]
                f = int(record["frame"])
                assert float(actions[f,-1]) == np.float32(row["q_sent_deg"])
                assert targets[f] == np.float32(row["force_target_effective_N"])
                assert float(record["force_left_N"]) == row["force_left_N"]
                assert float(record["force_right_N"]) == row["force_right_N"]
                sync_sensor = sync[f]["sensors"]["gripper_force"]
                raw = raw_by_sequence[row["force_sequence"]]
                assert sync[f]["frame_anchor_ns"] == row["decision_anchor_ns"]
                assert sync_sensor["sequence"] == raw["sequence"] == row["force_sequence"] and raw["is_valid"]
                for stamp in ("timestamp_ns", "arrival_timestamp_ns"):
                    assert raw[stamp] == sync_sensor[stamp] == row["force_" + stamp]
                for side in ("left", "right"):
                    assert raw["values"][side+".normal_force"] == np.float32(float(record["force_"+side+"_N"]))
                np.testing.assert_array_equal(tactile[f], np.float32([row["force_left_N"], row["force_right_N"]]))
                same(row["q_prev_sent_deg"], buf[-2]["q_sent_deg"])
                same(record["teacher_delta_deg"], row["close_sign"]*(row["q_sent_deg"] - buf[-2]["q_sent_deg"]))
                signal = []
                for offset, r in enumerate(buf):
                    assert r["tick_id"] == row["tick_id"] - 19 + offset
                    assert r["send_status"] == "submitted" and r["feedback_stage"] in ("pre_contact", "reset", "force_feedback")
                    mean = (r["force_left_N"] + r["force_right_N"])/2
                    target = r["force_target_effective_N"]
                    signal.append([r["force_left_N"], r["force_right_N"], mean, target, target - mean,
                        r["close_sign"]*(r["q_prev_sent_deg"]-r["q_measured_deg"]),r["dt_control_s"],
                        (r["decision_anchor_ns"]-r["force_timestamp_ns"])/1e9, float(mean >= r["contact_force_threshold_N"])])
                # All retained decisions in these ten files have 20 valid contiguous inputs.
                window = np.ones((20,10), dtype=np.float32)
                window[:,:9] = (np.asarray(signal)-norm["feature_mean"])/norm["feature_scale"]
                assert hashlib.sha256(window.tobytes()).hexdigest() == record["window_sha256"]
                with torch.inference_mode():
                    output = model.model(torch.from_numpy(window[None])).item()
                rate = output*norm["action_scale_deg_s"]+norm["action_mean_deg_s"]
                same(rate, record["gru_rate_deg_s"])
                same(rate*row["dt_control_s"], record["gru_delta_deg"])
                verified.add(key)
    assert verified == set(scored)
    for s in summary:
        group = [r for r in csv_rows if s["run"] in ("ALL", r["run"]) and (s["phase"]=="all" or r[s["phase"]]=="True")]
        assert len(group) == int(s["n"])
        if not group:
            assert s["mae_gru_deg"] == s["mae_zero_deg"] == ""
            continue
        same(statistics.fmean(abs(float(r["gru_delta_deg"]) - float(r["teacher_delta_deg"])) for r in group), s["mae_gru_deg"])
        same(statistics.fmean(abs(float(r["teacher_delta_deg"])) for r in group), s["mae_zero_deg"])
        confusion = Counter((r["teacher_direction"],r["gru_direction"]) for r in group)
        for (t,g), count in confusion.items():
            assert int(s[f"teacher_{t}_gru_{g}"]) == count
        worst = max(group, key=lambda r: abs(float(r["gru_delta_deg"]) - float(r["teacher_delta_deg"])))
        for key in ("run", "tick", "frame", "force_left_N", "force_right_N"):
            assert s["worst_"+key] == worst[key]
    for w in load_csv(args.output / "worst_by_run.csv"):
        assert w == scored[w["run"], int(w["tick"])]
    native = args.repo / "outputs/student_closed_loop_20261117/05_comparison_force/run/stream"
    manifest = json.loads((native/"manifest.json").read_bytes())
    result = validate_trace(native)
    assert result["valid"] and manifest["metadata"]["student_checkpoint"]["sha256"] == model.identity["sha256"]
    context = OwnerObservationContext(**manifest["metadata"]["student_observation_context"])
    replay = CausalTraceReplay(model, context, rate_atol=0, candidate_atol=0)
    with (native/"control.jsonl").open("rb") as fp:
        for row in map(json.loads, fp):
            replay.step(row)
    assert replay.counts["reproduced_predictions"] > 0
    output = dict(verified_teacher_windows=len(verified), matched_training_table_feedback_rows=len(verified),
            native_left_and_right_force_pairs_matched=len(verified), sidecar_raw_sync_force_pairs_matched=len(verified),
            verified_metric_groups=len(summary), native_reference=str(native), native_counts=replay.counts,
            max_reference_difference_deg_s=replay.max_rate_difference, max_reference_difference_deg=replay.max_candidate_difference)
    (args.output / "verification.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
