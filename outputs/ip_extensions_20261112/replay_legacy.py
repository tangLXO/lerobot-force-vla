"""Read-only numerical comparison against the captured pre-change controller."""

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lerobot.force_control.config import TeacherConfig
from lerobot.force_control.teacher import ForceTeacher
from lerobot.force_control.types import ControlInputs, ForceObservation

OUT = Path(__file__).parent
baseline = OUT / "before/src/lerobot/force_control/teacher.py"
namespace = {"__name__": "lerobot.force_control._ip_baseline", "__package__": "lerobot.force_control"}
exec(compile(baseline.read_text(encoding="utf-8"), str(baseline), "exec"), namespace)
OldTeacher = namespace["ForceTeacher"]
audit = Path("C:/Users/BEAR/.codex/visualizations/2026/11/12/01a1cdbd-907e-7d12-82c0-3f328b1ef1d8/contact_audit")
report = json.loads((audit / "contact_peak_audit.json").read_text())
compared = contacts = 0
differences, recorded_differences, checks = [], [], []
names = ["delta_i_deg", "delta_p_deg", "delta_contact_deg", "delta_raw_deg", "q_candidate_deg", "u_raw_deg_s", "phase", "next_phase", "transition"]


def observation(row, index):
    return ControlInputs(
        now_ns=row["decision_anchor_ns"], dt_control_s=row["dt_control_s"],
        q_measured_deg=row["q_measured_deg"], q_prev_sent_deg=row["q_prev_sent_deg"],
        force=ForceObservation(row["force_left_N"], row["force_right_N"], row["force_timestamp_ns"],
            row["force_arrival_timestamp_ns"], row["force_sequence"]),
        joint_received_ns=row["joint_receive_timestamp_ns"], joint_sequence=index,
        leader_gripper_deg=1.0, leader_raw_gripper_deg=1.0,
        leader_sequence=index, leader_captured_ns=row["decision_anchor_ns"],
    )


for uid in sorted({event["run"] for event in report["events"]}):
    path = audit / (uid + "_reduced.json")
    before = path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()
    data = json.loads(path.read_text())
    rows = data["rows"]
    config = TeacherConfig(**data["config"]["teacher"])
    sign = data["config"]["close_sign"]
    for index, row in enumerate(rows):
        if row["transition"] != "FOLLOW->FORCE_TRACK":
            continue
        contacts += 1
        old, new = OldTeacher(config, sign), ForceTeacher(config, sign)
        for controller in (old, new):
            controller.arm()
            controller.start(0, rows[index - 1]["q_measured_deg"], mode="hybrid")
        for j in range(index - 1, min(len(rows), index + 26)):
            current = rows[j]
            if j >= index and current["phase"] != "FORCE_TRACK":
                break
            state = observation(current, j + 1)
            for controller in (old, new):
                if controller.config.force_target_N != current["force_target_effective_N"]:
                    controller.set_target(current["force_target_effective_N"])
            a, b = old.propose(state), new.propose(state)
            for name in names:
                if getattr(a, name) != getattr(b, name):
                    differences.append([uid, current["line"], name, getattr(a, name), getattr(b, name)])
            if new.contact_alignment_pending != old.contact_alignment_pending:
                differences.append([uid, current["line"], "pending"])
            if j >= index:
                compared += 1
                for name in ("delta_i_deg", "delta_p_deg", "delta_contact_deg", "q_candidate_deg"):
                    if not math.isclose(getattr(b, name), current[name], rel_tol=0, abs_tol=1e-10):
                        recorded_differences.append([uid, current["line"], name, getattr(b, name), current[name]])
            for controller, proposal in ((old, a), (new, b)):
                controller.commit(proposal, q_sent_deg=current["q_sent_deg"],
                    q_accepted_deg=current["q_after_safety_deg"], software_success=True,
                    i_blocked=bool(current["i_blocked"]))
        assert new.contact_alignment_pending == old.contact_alignment_pending
    after = path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()
    checks.append({"source": str(path), "unchanged": before == after})

result = {
    "contacts": contacts, "compared_force_ticks": compared, "old_new_differences": differences,
    "recorded_candidate_differences": len(recorded_differences),
    "recorded_difference_examples": recorded_differences[:8], "source_checks": checks,
    "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
    "note": "Optional parameters zero. Replay recorded force/position inputs and final submissions. Synthetic constant leader suppresses unrelated release decisions; compare contact/force phase only. Not an end-to-end original trace validator or closed-loop performance test.",
}
(OUT / "legacy_contact_replay.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False))
assert not differences and all(check["unchanged"] for check in checks)
