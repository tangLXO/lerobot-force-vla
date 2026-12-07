"""Regression tests for observational labels, sparse coverage and whole-trial isolation."""

import hashlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def labels_api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_teacher"))
    import collection_labels

    return collection_labels


@pytest.fixture
def trial(labels_api):
    manifest = {
        "episode_uid": "test-episode",
        "files": {"frames": {"sha256": "1" * 64}, "control": {"sha256": "2" * 64}},
        "config": {"task": "Hold the bottle at 4 N and the plush at 3 N."},
        "task_result": "success",
    }
    x = labels_api.template(manifest, "test-run")
    x.update(
        session_id="test-session",
        trial_id="one-attempt",
        role="sealed",
        purposes=["object_force_binding"],
        objects=["bottle", "plush"],
    )
    x["bindings"] = [
        {
            "start": 0,
            "stop": 8,
            "task_version": 3,
            "active_object": "bottle",
            "object_targets_N": {"bottle": 4, "plush": 3},
            "source": "task_record",
            "evidence": "fixture instruction #1",
        }
    ]
    return x


def test_distinct_grant_and_release_sources(labels_api, trial):
    trial["purposes"] += ["grasp_authorization", "delayed_release"]
    grant = {
        "start": 0,
        "stop": 3,
        "object": "bottle",
        "value": "allow",
        "source": "operator_marker",
        "evidence": "fixture prompt marker",
        "task_version": 3,
        "grasp_id": "try-1",
    }
    deny = {**grant, "start": 3, "stop": 4, "value": "revoked"}
    trial["authorization"] = [grant, deny]
    trial["stages"] = [
        {
            "start": 4,
            "stop": 7,
            "value": "stable",
            "source": "dual_camera_review",
            "evidence": "fixture paired views",
        }
    ]
    trial["release"] = [{**grant, "start": 4, "stop": 7, "source": "dual_camera_review"}]
    trial["events"] = [
        {
            "frame": 6,
            "type": "hand_open",
            "object": "bottle",
            "source": "control_log",
            "evidence": "fixture leader",
        }
    ]
    for row in trial["events"] + trial["stages"]:
        row.update(object="bottle", grasp_id="try-1", task_version=3)
    assert labels_api.assess_labels(trial, trial, range(8)) == []
    trial["events"][0]["grasp_id"] = "another-attempt"
    assert labels_api.assess_labels(trial, trial, range(8))
    trial["events"][0]["grasp_id"] = "try-1"
    grant["source"] = "control_log"
    with pytest.raises(ValueError, match="matching evidence source"):
        labels_api.assess_labels(trial, trial, range(8))
    grant["source"] = "operator_marker"
    trial["stages"][0]["value"] = "carry"
    with pytest.raises(ValueError, match="unready"):
        labels_api.assess_labels(trial, trial, range(8))


def test_unknowns_and_failed_attempts_remain_observations(labels_api, trial):
    trial["purposes"] = ["delayed_release", "recovery"]
    trial["task_outcome"] = "failure"
    gaps = labels_api.assess_labels(trial, trial, range(8))
    assert len(gaps) == 2
    assert not any("outcome" in s for s in gaps)
    trial["stages"] = [
        {"start": 0, "stop": 9, "value": "unknown", "source": "unknown", "evidence": "occluded"}
    ]
    with pytest.raises(ValueError, match="range"):
        labels_api.assess_labels(trial, trial, range(8))


def test_marker_uses_first_available_frame_and_matching_clock(labels_api):
    from collection_markers import align

    sample = {"clock": "capture_host_perf_counter_ns", "host": "recorder", "session_id": "s", "trial_id": "t"}
    markers = [{**sample, "marker_ns": t} for t in (90, 100, 101, 140, 141)]
    frames = [{"decision_anchor_ns": t} for t in (100, 120, 140)]
    aligned = align(markers, frames, "s", "t", "recorder")
    assert [r["first_eligible_frame"] for r in aligned] == [None, 0, 1, 2, None]
    with pytest.raises(ValueError, match="another workstation"):
        align(markers, frames, "s", "t", "remote")


def test_recovery_needs_submitted_action_in_requested_direction(labels_api):
    from check_collection_trial import feedback_summary

    row = {
        "tick_id": 12,
        "prev_successful_tick_id": 11,
        "send_status": "submitted",
        "gripper_action_source": "teacher",
        "label_valid": True,
        "action_label_valid": True,
        "delta_i_deg": 0.2,
        "delta_p_deg": -0.1,
        "force_target_effective_N": 5.0,
        "force_mean_N": 4.0,
        "close_sign": 1,
        "q_prev_sent_deg": 10.0,
        "q_measured_deg": 2.0,
        "q_sent_deg": 10.1,
        "u_label_deg_s": 5.0,
        "dt_control_s": 0.02,
    }
    frames = [{"control_tick_id": 12}]
    labels = {
        "purposes": ["recovery"],
        "recovery": [{"value": "under", "start": 0, "stop": 1, "event_id": "e"}],
    }
    metrics, gaps = feedback_summary(frames, [row], labels)
    assert metrics["max_closing_lead_deg"] == 8 and not gaps
    labels["recovery"][0]["value"] = "over"
    assert feedback_summary(frames, [row], labels)[1]
    row["send_status"] = "failed"
    with pytest.raises(ValueError, match="successful command"):
        feedback_summary(frames, [row], labels)


def registry(trial, folder):
    def key(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    record = {
        k: trial[k]
        for k in (
            "role",
            "run_uid",
            "episode_uid",
            "trial_id",
            "session_id",
            "control_sha256",
            "frames_sha256",
        )
    }
    artifact = folder / "fixture-exposure.json"
    artifact.write_text(
        json.dumps(
            {
                "initialization": [3, 5],
                "training": [3, 5],
                "development": [5],
                "normalization": [3, 5],
                "runs": ["older"],
            }
        )
    )

    def make_node(name, stages, parents):
        file = folder / name
        file.write_text("synthetic weights: " + name)
        return key(file), {
            "parents": parents,
            "weight_path": name,
            "source_complete": True,
            "trial_sources": [
                {"path": artifact.name, "sha256": key(artifact), "json_keys": ["runs"], "identity": "run_uid"}
            ],
            "exposure": [
                {"stage": s, "path": artifact.name, "sha256": key(artifact), "json_keys": [s]} for s in stages
            ],
        }

    parent, a = make_node("parent.weights", ["initialization"], [])
    child, b = make_node("child.weights", ["training", "normalization", "development"], [parent])
    return {
        "trials": [record],
        "strict_unseen_N": 4,
        "frozen_model_sha256": [child],
        "weights": {child: b, parent: a},
    }


@pytest.mark.parametrize(
    "bad",
    [
        "parent_force",
        "development_force",
        "normalized_force",
        "seen_trial",
        "split_session",
        "unknown_parent",
        "changed_source",
        "changed_weight",
    ],
)
def test_force_and_whole_trial_lineage(labels_api, trial, tmp_path, bad):
    setup = registry(trial, tmp_path)
    child, parent = setup["weights"].values()
    gaps, _ = labels_api.isolation(trial, setup, tmp_path)
    assert not gaps
    if bad == "unknown_parent":
        parent["source_complete"] = False
    elif bad == "split_session":
        other = {
            **setup["trials"][0],
            "run_uid": "newrun",
            "trial_id": "newtrial",
            "episode_uid": "newuid",
            "frames_sha256": "3" * 64,
            "control_sha256": "4" * 64,
            "role": "development",
        }
        setup["trials"].append(other)
    elif bad == "changed_weight":
        (tmp_path / "parent.weights").write_text("different bytes")
    else:
        path = tmp_path / "fixture-exposure.json"
        data = json.loads(path.read_bytes())
        field = {
            "parent_force": "initialization",
            "development_force": "development",
            "normalized_force": "normalization",
            "seen_trial": "runs",
            "changed_source": "training",
        }[bad]
        data[field].append(trial["run_uid"] if bad == "seen_trial" else 4)
        path.write_text(json.dumps(data))
        if bad != "changed_source":
            for node in (parent, child):
                for item in node["exposure"] + node["trial_sources"]:
                    item["sha256"] = labels_api.digest(path)
    if bad in {"changed_source", "changed_weight"}:
        with pytest.raises(ValueError, match="SHA256|digest|hash"):
            labels_api.isolation(trial, setup, tmp_path)
    else:
        assert labels_api.isolation(trial, setup, tmp_path)[0]
