"""Check measured school A6 replies at their actual consumption ages against current recorded arm feedback."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from lerobot.force_control.async_plan import ArmReply, AsyncExecution, Attempt, Observation
from lerobot.force_control.local_arm_plan import ArmFeedback, LocalArmTracker

from .coordination import CoordinationLimits
from .school_probe import CORPUS, ROOT


def check(corpus, directory):
    evidence = json.loads((directory / "school_a6.json").read_bytes())
    index = json.loads((ROOT / "outputs/model_development_20261126/teacher_pilot_index.json").read_bytes())
    episodes = {e["run_uid"]: e for e in index["episodes"]}
    records = {}
    with np.load(directory / "school_a6_predictions.npz", allow_pickle=False) as saved:
        arrays = saved["absolute_arm_deg"]
    rows = []
    for sample, arm in zip(evidence["samples"], arrays, strict=True):
        uid = sample["uid"]
        if uid not in records:
            e = episodes[uid]
            folder = corpus / Path(e["root"]).relative_to("outputs")
            frames = [
                json.loads(line)
                for line in (folder / "teacher" / e["episode_uid"] / "frames.jsonl").read_bytes().splitlines()
            ]
            anchors = np.array([r["decision_anchor_ns"] for r in frames])
            limits = CoordinationLimits.from_run_config(
                json.loads((folder / e["manifest"]).read_bytes())["provenance"]["run_config"]
            )
            records[uid] = (frames, anchors, limits)
        frames, anchors, limits = records[uid]
        f = sample["frame"]
        src_ns, consume = sample["source_ns"], sample["consumed_ns"]
        offset = src_ns - int(anchors[f])
        target_frame = int(np.searchsorted(anchors, consume - offset, side="right") - 1)
        measured = frames[target_frame]
        by_joint = {r["name"]: r for r in measured["joint_feedback"]}
        joints = [by_joint[p["name"]] for p in limits.arm_profiles]
        feedback = ArmFeedback(
            tuple(r["position_deg"] for r in joints),
            tuple(r["receive_timestamp_ns"] + offset for r in joints),
            tuple(r["receive_sequence"] for r in joints),
            all(r["is_valid"] for r in joints),
        )
        attempt = Attempt(uid, 1, f"snapshot-{sample['sequence']}", 1, episodes[uid]["object_id"])
        policy = AsyncExecution(
            attempt, grant_age_ns=limits.command_ttl_ns, release_age_ns=limits.command_ttl_ns
        )
        local = LocalArmTracker(
            policy,
            limits.arm_profiles,
            feedback_age_ns=round(limits.safety.joint_feedback_max_age_ms * 1e6),
            decision_age_ns=round(limits.safety.decision_max_age_ms * 1e6),
            ttl_ns=limits.command_ttl_ns,
        )
        obs = Observation(attempt, 0, src_ns, tuple(frames[f]["state_deg"][:6]))
        policy.observe(obs, src_ns)
        result = policy.offer_arm(ArmReply(attempt, 0, src_ns, "absolute", tuple(map(tuple, arm))), consume)
        candidate, reason = local.propose(consume, feedback)
        rows.append(
            {
                "sequence": sample["sequence"],
                "run": uid,
                "frame": f,
                "consumer_feedback_frame": target_frame,
                "cold": sample["cold"],
                "plan": result,
                "reason": reason,
                "within_direct_ttl": sample["within_direct_ttl"],
                "candidate": candidate is not None and local.valid_for_submit(candidate, consume, feedback),
            }
        )
    summary = {
        "warm_reasons": dict(Counter(r["reason"] for r in rows[1:])),
        "warm_candidates": sum(r["candidate"] for r in rows[1:]),
        "warm_rows": len(rows) - 1,
    }
    (directory / "school_a6_local_arm.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf8"
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", default=CORPUS, type=Path)
    p.add_argument("--directory", default=ROOT / "outputs/b601_stage7_engineering/deployment", type=Path)
    check(**vars(p.parse_args()))
