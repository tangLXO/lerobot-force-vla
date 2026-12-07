"""Cross-check recording identity, clocks and action units across four CPU analyses."""
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXTERNAL = ROOT.parent / "pi0-b601-history-concat-20261201"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def main():
    arm = read(ROOT / "arm/verification.json")
    gru = read(ROOT / "gru/receipt.json")
    hand = read(ROOT / "handoff/summary.json")
    weights = read(ROOT / "force/exposure.json")
    external = read(EXTERNAL / "abc_scores.json")
    sig = weights["pi0_current_head_signature"]
    assert external["training"]["A"]["final_parameter_sha"] == sig
    assert weights["sha256"]["nov17_force"] == hand["checkpoint_sha256"] == gru["checkpoint"]["sha256"]
    assert arm["held_annotations_sha256"] == gru["annotations_sha256"]
    aligned = {(r["run"], int(r["frame"])): r for r in rows(ROOT / "arm/aligned_frames.csv")}
    hand_frames = { (r["run"], int(r["frame"])): r for r in rows(ROOT / "handoff/frames.csv")
                   if (r["entry"], r["mode_schedule"], r["ttl"]) == ("jointly_requested", "new_observation", "ideal")}
    assert set(aligned) == set(hand_frames) and len(aligned) == 2667
    axes = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll")
    compared_arms = 0
    for k, a in aligned.items():
        h = hand_frames[k]
        assert (a["tick_id"], a["anchor_ns"], a["source_frame"]) == (h["tick"], h["record_anchor_ns"], h["arm_origin"])
        if h["arm_forwarded"] == "True":
            assert json.loads(h["arm_targets_deg"]) == [float(a[f"{ax}_model_deg"]) for ax in axes]
            compared_arms += 1
    paired = 0
    for r in rows(ROOT / "gru/ticks.csv"):
        k = (r["run"], int(r["frame"]))
        if k in hand_frames:
            h = hand_frames[k]
            assert (r["tick"], r["anchor_ns"]) == (h["tick"], h["record_anchor_ns"])
            assert float(r["force_N"]) == float(h["force_N"])
            assert float(r["q_teacher_sent_deg"]) == float(h["recorded_teacher_gripper"])
            paired += 1
    assert paired == 498
    dev = {r["run_uid"][:8]: r for r in rows(ROOT / "force/development_grasps.csv")}
    assert len(dev) == 10 and sum(int(r["frames"]) for r in dev.values()) == 14117
    gripper = {}
    for e in arm["validated_inputs"]:
        uid = e["run_uid"][:8]
        h = hand["episodes"][uid]
        assert e["run_uid"] == h["run_uid"] == external["episodes"][uid]["run_uid"] == dev[uid]["run_uid"]
        assert dev[uid]["pi0_split"] == "development_replay"
        assert e["current_head_signature"] == sig == h["arm_signature"]
        assert h["frames"] == e["frames"] == external["episodes"][uid]["frames"]
        assert dev[uid]["control_sha256"] in e["evidence_sha256"].values()
        assert h["joint_sha256"] in e["evidence_sha256"].values()
        gripper[uid] = external["episodes"][uid]["trajectory"]["hold_from_hold_refill"]
    suite = ET.parse(ROOT / "handoff/checks.xml").getroot().find("testsuite")
    assert int(suite.get("tests")) == 8 and all(int(suite.get(key)) == 0 for key in ["failures", "errors", "skipped"])
    verification = read(ROOT / "gru/verification.json")
    assert verification["verified_teacher_windows"] == gru["scored"] == 2735
    result = dict(recording_frames=sum(int(r["frames"]) for r in dev.values()), aligned_two_recording_frames=len(aligned),
                  joined_gru_feedback_frames=paired, jointly_authorized_forwarded_arm_vectors_compared=compared_arms,
                  independent_gru_window_checks=verification["verified_teacher_windows"], handoff_checks_passed=8,
                  other_chat_gripper_primary=gripper,
                  other_chat_score_sha256=hashlib.sha256((EXTERNAL / "abc_scores.json").read_bytes()).hexdigest())
    (ROOT / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("Cross-analysis checks passed.", len(aligned), paired, compared_arms)


if __name__ == "__main__":
    main()

