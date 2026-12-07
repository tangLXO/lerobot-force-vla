"""Every generated receipt here is synthetic and lives only in a temporary directory."""

import copy
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parents[3] / "examples/force_teacher"))
from first_round_semantic_join import ENDPOINTS, join
from first_round_semantics import METHODS, digest, grade, read


def check():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        uid = "synthetic-grasp"
        aid = "synthetic-task"

        def save(name, obj):
            p = root / name
            p.write_text(json.dumps(obj, sort_keys=True))
            return {"path": name, "sha256": digest(p)}

        data = {n: {"sha256": save(n, {})["sha256"]} for n in ("control.jsonl", "raw_force.jsonl")}
        manifest = save(
            "manifest.json",
            {"metadata": {"backend": "b601"}, "run_uid": uid, "complete": True, "files": data},
        )["sha256"]
        observer = {
            "run_uid": uid,
            "support_mode": "suspended",
            "held": True,
            "dropped": False,
            "actually_released": True,
            "landing_correct": True,
        }
        observer["source_file_sha256"] = save("physical_observation.json", observer)["sha256"]
        semantic = read(FOLDER / "decisions.json")[0]
        semantic["kind"] = "actual_executed_prediction"
        packet = copy.deepcopy(semantic["software_owner"]["packet"])
        stamp = packet["stamp"]
        stamp["attempt"].update(task=aid, grasp=uid)
        at = stamp["source_ns"] + 1
        physical = {
            "schema": "b601.first_round_physical/1",
            "attempts": [
                {
                    "run_uid": uid,
                    "source_files": {"manifest_sha256": manifest, **data},
                    "run_root": str(root),
                    "errors": [],
                    "trace_complete": True,
                    "physical_control_pass": True,
                    "backend": "b601",
                    "protective_abort": False,
                    "observation": observer,
                    "windows": [
                        {
                            "index": 0,
                            "target_activation_ns": at,
                            "start_ns": at,
                            "target_n": semantic["active_n"],
                            "mean_force_n": 5.0,
                            "tracking_pass": True,
                        }
                    ],
                }
            ],
        }
        evidence = save("observer_notes.txt", {"synthetic_only": True})
        truth = {
            "attempt_id": aid,
            "grasp_groups": {"g": uid},
            "kind": "independent_observer",
            "evidence_file": evidence,
            "outcomes": dict.fromkeys(ENDPOINTS["transfer"], True),
        }
        rec = {
            "schema": "b601.applied_owner_language/1",
            "run_uid": uid,
            "manifest_sha256": manifest,
            "events": [
                {
                    "id": "one",
                    "owner_packet": packet,
                    "owner_status": "accepted",
                    "applied_ns": at,
                    "window_index": 0,
                    "effective_target_n": semantic["active_n"],
                }
            ],
        }
        event = {
            "id": "one",
            "raw_prediction": semantic,
            "owner_packet": packet,
            "revision": 0,
            "source_ns": stamp["source_ns"],
            "run_uid": uid,
            "window_index": 0,
            "trace_manifest_sha256": manifest,
            "owner_receipt_file": save("owner.json", rec),
        }
        live = {
            "schema": "b601.executed_language_events/1",
            "attempts": [
                {
                    "attempt_id": aid,
                    "method": "B1_rule",
                    "execution": "shared_planner",
                    "instruction": semantic["instruction"],
                    "events": [event],
                    "status": "completed",
                    "observation_file": save("truth.json", truth),
                }
            ],
        }
        keys = {aid: {"_task_kind": "transfer", "one": {**semantic["score_key"], "grasp_group": "g"}}}

        def run(content=live, score=physical, key=keys):
            save("ledger.json", content)
            return join(root / "ledger.json", key, score, grade, METHODS)["attempts"][0]["complete_task_pass"]

        assert run() is True
        names = []
        for label in [
            "unknown grasp score",
            "raw permission disagrees",
            "wrong track",
            "unbound observer",
            "individual failure",
            "trace errors",
            "wrong manifest",
            "input checksum changed",
            "expired packet",
            "force mismatch",
            "wrong revision",
        ]:
            l, s = copy.deepcopy(live), copy.deepcopy(physical)
            act = l["attempts"][0]
            ev = act["events"][0]
            p = s["attempts"][0]
            if label == "unknown grasp score":
                p["physical_control_pass"] = None
            if label == "raw permission disagrees":
                ev["raw_prediction"]["raw"]["grasp_probability"] = 0.0
            if label == "wrong track":
                ev["raw_prediction"]["track"]["id"] = "other"
            if label == "unbound observer":
                act["observation_file"] = None
            if label == "individual failure":
                p["observation"]["dropped"] = True
            if label == "trace errors":
                p["errors"] = ["truncated"]
            if label == "wrong manifest":
                ev["trace_manifest_sha256"] = "changed"
            if label == "input checksum changed":
                p["source_files"]["control.jsonl"]["sha256"] = "changed"
            if label == "expired packet":
                altered = copy.deepcopy(rec)
                new_at = stamp["valid_until_ns"] + 1
                altered["events"][0]["applied_ns"] = new_at
                p["windows"][0].update(start_ns=new_at, target_activation_ns=new_at)
                ev["owner_receipt_file"] = save("expired.json", altered)
            if label == "force mismatch":
                p["windows"][0]["target_n"] += 1
            if label == "wrong revision":
                ev["revision"] += 1
            try:
                result = run(l, s)
            except ValueError:
                result = None
            assert result is not True, label
            names.append(label)
        for label in ["one grasp split across runs", "two groups share one run", "duplicate window"]:
            l, k = copy.deepcopy(live), copy.deepcopy(keys)
            second = copy.deepcopy(event)
            second["id"] = "two"
            l["attempts"][0]["events"].append(second)
            k[aid]["two"] = dict(k[aid]["one"])
            if label == "one grasp split across runs":
                second["run_uid"] = "another"
            if label == "two groups share one run":
                k[aid]["two"]["grasp_group"] = "second"
            try:
                run(l, physical, k)
            except ValueError:
                names.append(label)
            else:
                raise AssertionError(label)
        print(json.dumps({"synthetic_positive_reference": True, "rejected_or_unproven": names}, indent=2))


if __name__ == "__main__":
    check()
