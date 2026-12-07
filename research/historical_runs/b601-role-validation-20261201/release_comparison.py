"""Test whether improving the opening motion can rescue a bad release decision under fixed feedback."""

import json
from pathlib import Path

import numpy as np
import torch

from corpus_oracle import HERE, NAMES, base, load_trials
from release_stroke import learn_stroke
from role_replay import replay_entry


def compare():
    torch.set_num_threads(1)
    annotations = load_trials()
    stroke, _ = learn_stroke(annotations)
    network = base.load_inference(
        Path(base.REPO) / "models/force_student/force_feedback_20261117/force.pt",
        history_contract=base.CONTRACT,
    )
    assert network.identity["sha256"] == base.SHA
    result = {}
    for ann in annotations:
        if ann["split"] != "held_out":
            continue
        meta, _, c = base.load_recording(ann)
        sign = meta["provenance"]["run_config"]["close_sign"]
        with np.load(base.PREVIOUS / f"joint_{ann['run']}.npz") as data:
            goals = data["current"].astype("float64")
        # Give the simulation human arm motion to isolate the gripper decision and its consequence.
        goals[:, :6] = [[r["submitted_action"][name] for name in NAMES[:6]] for r in c]
        with np.load(base.MODES / f"mode_{ann['run']}.npz") as data:
            predicted = data["probabilities"][1]
        contact = next(
            i
            for i, r in enumerate(c)
            if r["force_mean_N"] >= r["contact_force_threshold_N"]
        )
        grant = c[0]["decision_anchor_ns"]
        origin = np.array([r["phase_after"] == "FORCE_TRACK" for r in c])
        oracle = np.broadcast_to(origin[:, None], (len(c), 50))
        cases = {}
        for key, mode, schedule in (
            ("oracle", oracle, "new_observation"),
            ("A_now", predicted, "new_observation"),
            ("A_50_queued", predicted, "queued_50"),
        ):
            kwargs = {
                "contacts": [contact],
                "entry": "prior",
                "model": network,
                "schedule": schedule,
                "arrival": grant,
                "issued": grant,
            }
            s, rows = replay_entry(ann, meta, c, goals, mode, **kwargs)
            exit_at = s["exit"]
            assert s["reset"] == contact and exit_at is not None
            # The first pass logs the first accepted RELEASE and the previous own target. The next pass
            # is identical through that instant; the relative stroke can start online on the same event.
            stop = exit_at + len(stroke)
            modified = goals.copy()
            anchor = rows[exit_at]["previous_own_q"]
            modified[exit_at:stop, 6] = anchor - sign * stroke
            detail, replay = replay_entry(ann, meta, c, modified, mode, **kwargs)
            assert detail["exit"] == exit_at
            assert all(
                x["wire_q"] == y["wire_q"] and x["action_source"] == y["action_source"]
                for x, y in zip(rows[:exit_at], replay[:exit_at], strict=True)
            )
            segment = replay[exit_at:stop]
            sent = [r for r in segment if r["arm_forwarded"]]
            cases[key] = {
                "release": exit_at,
                "first_open": next(
                    (r["frame"] for r in sent if r["delta_close_deg"] < -1e-6), None
                ),
                "open_steps": sum(r["delta_close_deg"] < -1e-6 for r in sent),
                "count_sent": len(sent),
                "ms_from_visible_settled": (
                    c[exit_at]["decision_anchor_ns"]
                    - c[int(ann["stable_start"])]["decision_anchor_ns"]
                )
                / 1e6,
                "first_fault": next((r["fault"] for r in segment if r["fault"]), None),
                "last_accepted_travel_deg": -sign * (sent[-1]["wire_q"] - anchor)
                if sent
                else None,
            }
            print(ann["run"], key, cases[key])
        result[ann["run"]] = cases
    (HERE / "release_comparison.json").write_text(
        json.dumps(
            {
                "conditions": "Oracle permission at task start; demo six axes and recorded feedback; A follow jaw before release; shared train-only opening stroke after release; fixed 50-step queue or instant current mode are separate diagnostic schedules.",
                "held": result,
            },
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    compare()
