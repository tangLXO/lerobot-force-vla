"""Stage 8 collection regressions; all operator actions here are local bookkeeping."""

import json
from collections import Counter
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from examples.force_teacher.stage8 import (
    collection as app,
    collection_fixture as generated,
    collection_qc as qc,
)
from examples.force_teacher.stage8.collection_views import VLAView


def setup(tmp_path, plan):
    sheet = tmp_path / "sheet.json"
    sheet.write_text(json.dumps(plan), encoding="utf8")
    work = tmp_path / "acquisition"
    app.initialize(
        work, sheet, app.ROOT / "b601_capture_parameters.json", app.ROOT / "b601_camera_bindings.json"
    )
    return work


def test_two_separate_pilots_and_counterbalanced_semantic_conditions():
    p = app.read(app.DEFAULT_SHEET)
    rows = app.expanded(p, app.read(app.ROOT / "b601_capture_parameters.json"))
    fb = [r for r in rows if r["module"] == "feedback"]
    sem = [r for r in rows if r["module"] == "semantics"]
    assert len(fb) == 10 and len(sem) == 6
    assert Counter(r["session_id"] for r in fb) == {"fb-01": 5, "fb-02": 5}
    assert Counter(r["object_id"] for r in fb) == {"A": 5, "B": 5}
    assert {r["scenario"] for r in fb} == {"site", "real", "sham", "loading", "retarget"}
    seq = [r for r in sem if r["scenario"] == "sequence"]
    factors = [(r["scene"][0], r["goals"][0][0], dict(r["goals"])["A"]) for r in seq]
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        assert len({(r[i], r[j]) for r in factors}) == 4
    with pytest.raises(ValueError, match="field-verified"):
        app.preflight(p, p["tasks"][0])


def test_actual_phrase_preparation_and_failure_resumption_without_any_hardware(tmp_path, monkeypatch):
    p = generated.configured()
    work = setup(tmp_path, p)
    out = app.read(work / "schedule.json")
    trial = next(r for r in out["assignments"] if r["scenario"] == "cancel")
    stdin = iter(["原样记录的取消试次。", "prepare A g1 0", "cancel A g1 1 取消本次抓取", "pause"])
    monkeypatch.setattr("builtins.input", lambda _: next(stdin))
    flags = [
        "run",
        "--work",
        str(work),
        "--session",
        trial["session_id"],
        "--trial",
        trial["trial_id"],
        "--operator",
        "fixture",
    ]
    assert app.main(flags) == 0
    with closing(app.connect(work, readonly=True)) as db:
        dest = app.trial_folder(work, db, trial["trial_id"])
        config = app.read(dest / "teacher_record.json")
        assert config["task"] == "原样记录的取消试次。" and set(config["camera_configs"]) == {
            "front",
            "wrist",
        }
        assert not (dest / "dataset").exists()
        assert [r["event"] for r in app.markers(db, trial["trial_id"], "event8")] == ["prepare", "cancel"]
    stdin = iter(["fail", "模拟相机未启动", "unknown", "", ""])
    assert app.main(flags) == 0
    assert app.main(["audit", "--work", str(work)]) == 0
    summary = app.read(work / "quality_summary.json")
    assert summary["coverage"]["started"] == 1 and summary["coverage"]["states"]["unsaved"] == 1
    failed = next(r for r in summary["trials"] if r["state"] == "unsaved")
    assert failed["reason"] == "模拟相机未启动" and failed["raw_instruction"] == config["task"]
    assert not (dest / "dataset").exists()


def test_fixed_physical_trial_marker_clock_versions_and_target_values(tmp_path):
    p = generated.configured()
    work = setup(tmp_path, p)
    t = next(r for r in app.read(work / "schedule.json")["assignments"] if r["scenario"] == "retarget")
    trial = t["trial_id"]
    with closing(app.connect(work)) as db:
        dest = app.start(work, db, trial, "fixture", "模拟调力")
        initial = app.read(dest / "settings.json")["values"]
        assert initial["target_N"] == "5.0" and initial["kp_deg_per_N"] == str(t["teacher"]["kp_deg_per_N"])
        app.marker(db, trial, "contact", t["object_id"], "g", 1)
        with pytest.raises(ValueError, match="regressed"):
            app.marker(db, trial, "target", t["object_id"], "g", 0, "3")
        with pytest.raises(ValueError, match="outside approved"):
            app.marker(db, trial, "target", t["object_id"], "g", 2, "10")
        rec = app.marker(db, trial, "target", t["object_id"], "g", 2, "3")
        assert rec["target_N"] == 3
        assert app.finish(work, db, trial, reason="operator stopped")["state"] == "unsaved"


def test_independent_stimulus_start_and_end_are_joined_by_actual_id(tmp_path):
    plan = generated.configured()
    work = setup(tmp_path, plan)
    t = next(r for r in app.read(work / "schedule.json")["assignments"] if r["scenario"] == "sham")
    with closing(app.connect(work)) as db:
        app.start(work, db, t["trial_id"], "operator", "mock sham")
        onset = app.marker(
            db, t["trial_id"], "sham", t["object_id"], "g", 0, "sham matched approach with no applied force"
        )
        with pytest.raises(ValueError, match="earlier onset"):
            app.marker(db, t["trial_id"], "stimulus_end", t["object_id"], "other-grasp", 0, onset["event_id"])
        end = app.marker(db, t["trial_id"], "stimulus_end", t["object_id"], "g", 0, onset["event_id"])
        assert end["onset_event_id"] == onset["event_id"] and end["marker_ns"] > onset["marker_ns"]
        with pytest.raises(ValueError, match="already linked"):
            app.marker(db, t["trial_id"], "stimulus_end", t["object_id"], "g", 0, onset["event_id"])


def test_customer_first_save_is_read_back_and_corrupt_sources_are_not_lost(tmp_path):
    p = generated.configured()
    work = setup(tmp_path, p)
    trial = app.read(work / "schedule.json")["assignments"][0]["trial_id"]
    uid = "0ac3c9de-f15f-4f0c-8520-23629c73c002"
    with closing(app.connect(work)) as db:
        dest = app.start(work, db, trial, "tester", "synthetic")
        report = app.finish(work, db, trial, uid=uid, reason="simulated save reported", regrasp="fixture 1")
        assert report["state"] == "saved" and not report["technical_valid"] and report["gaps"]
        assert not (dest / "dataset").exists() and app.read(dest / "quality.json")["gaps"]
    assert app.main(["views", "--work", str(work), "--trial", trial]) == 2


def test_saved_normal_cli_automatically_validates_then_accepts_completed_visual_review(tmp_path, monkeypatch):
    p = generated.configured()
    work = setup(tmp_path, p)
    args = generated.fixture("sequence")
    assigned, _, _, good_labels, info, frames, rows, base, run, native, events, _, reg = args
    trial = assigned["trial_id"]
    uid = "0ac3c9de-f15f-4f0c-8520-23629c73c002"
    base["episode_uid"] = uid
    good_labels["episode_uid"] = uid
    info.update(
        technical_valid=True,
        run_uid=base["run_uid"],
        episode_uid=uid,
        frames_sha256=base["frames_sha256"],
        control_sha256=base["control_sha256"],
    )
    reads = []

    def after_writer_closes(root, uid):
        reads.append(uid)
        if len(reads) == 1:
            raise RuntimeError("active writer")
        return info, frames, rows, base, run, native

    monkeypatch.setattr(qc, "capture", after_writer_closes)
    clock = [0]
    monkeypatch.setattr(app.time, "perf_counter_ns", lambda: clock[0])
    with closing(app.connect(work)) as db:
        dest = app.start(work, db, trial, "fixture", reg["phrase"])
        for e in events:
            clock[0] = e["marker_ns"]
            app.marker(db, trial, e["event"], e["object"], e["grasp_id"], e["task_version"], e["detail"])
        clock[0] = reg["end_ns"]
        initial = app.finish(
            work,
            db,
            trial,
            uid=uid,
            reason="injected saved source",
            physical="success",
            note="synthetic camera review",
        )
        assert initial["state"] == "saved" and initial["gaps"] == ["active writer"] and len(reads) == 1
        recovered = qc.audit(work, db, trial)
        assert recovered["technical_valid"] and recovered["gaps"] and (dest / "companion.json").is_file()
        good_labels["trial_id"] = trial
        (dest / "companion.json").write_text(json.dumps(good_labels))
        finished = qc.campaign(work, db)
    assert finished["coverage"]["usable_semantic_sequences_or_negatives"] == 1
    assert finished["coverage"]["usable_feedback_regrasps"] == 0


@pytest.mark.parametrize("scenario", ["sequence", "cancel", "deny", "retarget"])
def test_independent_labels_support_their_declared_purpose(scenario):
    result = qc.evaluate(*generated.fixture(scenario))
    assert not result["gaps"]


def test_semantic_and_feedback_counterexamples_do_not_count():
    result = generated.simulate()
    neg = [v for v in result["cases"].values() if "rejected_for" in v]
    assert len(neg) == 9 and all(v["rejected_for"] for v in neg)


def test_no_sealed_distractor_or_unregistered_formal_group():
    p = generated.configured()
    p["holdout"]["objects"]["B"] = "sealed"
    with pytest.raises(ValueError, match="held-out|holdout"):
        app.expanded(p, app.read(app.ROOT / "b601_capture_parameters.json"))
    p = generated.configured()
    p["tasks"][0]["counts"] = {"sealed-next": 1}
    with pytest.raises(ValueError, match="preassign sealed"):
        app.expanded(p, app.read(app.ROOT / "b601_capture_parameters.json"))
    p = generated.configured()
    p["objects"]["B"]["instance_tag"] = p["objects"]["A"]["instance_tag"]
    with pytest.raises(ValueError, match="same physical"):
        app.expanded(p, app.read(app.ROOT / "b601_capture_parameters.json"))


def test_views_refuse_training_from_any_nontraining_role():
    view = VLAView.__new__(VLAView)
    for role in ["development", "sealed"]:
        view.meta = {"role": role}
        with pytest.raises(ValueError, match="cannot be consumed"):
            view.item(0, "V0", use="train")


def test_new_spoken_instruction_is_causal_and_previous_action_chunk_is_masked():
    view = VLAView.__new__(VLAView)
    view.meta = {"role": "train", "raw_instruction": "准备抓甲。"}
    view.supervision = {"instruction_events": [{"frame": 2, "source_ns": 40, "verbatim": "取消，别抓甲。"}]}
    view.frames = pd.DataFrame(
        [
            {
                "submitted_deg": [0.0] * 7,
                "submitted_valid": True,
                "feedback_delta_close_deg": None,
                "teacher_i_deg": None,
                "teacher_p_deg": None,
                "feedback_label_valid": False,
            }
            for _ in range(4)
        ]
    )
    view.observation = lambda i: SimpleNamespace(
        state=np.zeros(7), source=SimpleNamespace(captured_ns=i * 20)
    )
    assert view.language_at(1, 20) == ("准备抓甲。", [])
    assert view.language_at(2, 39) == ("准备抓甲。", [])
    assert view.language_at(2, 40)[0] == "准备抓甲。\n取消，别抓甲。"
    sample = view.item(0, "V0", use="train", horizon=4)
    assert sample["action_mask"][:, 0].tolist() == [True, True, False, False]
    assert sample["known_instruction_updates"] == [] and sample["original_instruction"] == "准备抓甲。"
