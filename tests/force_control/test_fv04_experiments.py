"""Test the offline split, diagnostics and deterministic resume without accessing any real recording."""

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from lerobot.force_student.fv04 import WIDTH


@pytest.fixture
def code(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module


def test_manifest_never_crosses_grasps(code):
    m = code("fv04_recordings")
    base = {
        "instance": "train_1",
        "session": "s",
        "object_id": "bottle",
        "gain_source": "pilot",
        "grasp_point": "center",
        "purpose": "teacher_demonstration",
        "intervention": False,
        "dropped": False,
        "held": True,
        "lift_tick": 11,
        "transport_tick": 12,
        "supported_tick": 31,
        "release_tick": 43,
        "target_N": 2.0,
        "band_N": 0.1,
        "dwell_s": 0.5,
        "width_mm": 30.0,
    }
    a, b = (
        dict(
            base,
            split=split,
            run_uid=split,
            episode_uid=split,
            control_sha256=str(i) * 64,
            grasp_uid="g" + split,
        )
        for i, split in enumerate(("train", "dev"))
    )
    doc = {"schema": m.SCHEMA, "episodes": [a, b], "excluded_instances": ["test_1"]}
    assert m.validate_plan(doc) == [a, b]
    for mod in (
        {"grasp_uid": a["grasp_uid"]},
        {"instance": "test_1"},
        {"dropped": True},
        {"session": ""},
        {"purpose": "calibration"},
        {"run_uid": next(iter(m.historical_ids()))},
        {"transport_tick": 31},
        {"width_mm": 0.0},
        {"intervention": True},
    ):
        with pytest.raises(ValueError):
            m.validate_plan({**doc, "episodes": [a, {**b, **mod}]})


def test_query_after_stop_is_never_counted(code):
    diagnostic = code("fv04_interventions").Intervention("remove_lead", (-1, 1))
    diagnostic.changes = np.ones((2, 2), dtype=bool)
    diagnostic.differences = np.array([[1.0, 2.0], [10.0, 0.0]])
    reported = diagnostic.stats(pd.DataFrame({"accepted_steps": [1, 2]}))
    assert reported == {
        "actual_decisions": 3,
        "interventions": 3,
        "changed_outputs": 2,
        "action_abs_change_deg": 1.0,
    }


def test_pause_same_state_and_future_shuffle(code, tmp_path, monkeypatch):
    m = code("fv04_train")
    data = code("fv04_data")
    for module in (m, data):
        monkeypatch.setattr(module, "revision", lambda: "unit-test")
    root = tmp_path / "data"
    rng = np.random.default_rng(902)
    features = rng.normal(size=(96, WIDTH)).astype("f4")
    meta = pd.DataFrame(
        {
            "split": ["train"] * 72 + ["dev"] * 24,
            "run_uid": np.arange(96) // 24,
            "tick_id": np.arange(96),
            "phase": "loading",
            "delta_deg": rng.normal(size=96),
        }
    )
    with pytest.raises(ValueError, match="disjoint"):
        data.checked_cache(root, features, meta.assign(run_uid=1), {"source": "fixture"})
    data.checked_cache(root, features, meta, {"source": "fixture"})
    config = m.Schedule("MLP-Summary", 42, batch=17, minimum=4, validation=2, patience=2)
    a, b = tmp_path / "full", tmp_path / "resumed"
    m.fit(root, a, config, until=6)
    assert m.fit(root, b, config, until=2) is None
    with pytest.raises(ValueError, match="Resume"):
        m.fit(root, b, m.Schedule("MLP-Summary", 43), resume=True, until=6)
    m.fit(root, b, config, resume=True, until=6)
    x, y = (torch.load(p / "last.pt", map_location="cpu", weights_only=True) for p in (a, b))
    assert x["updates"] == y["updates"] == 30
    assert x["track"] == y["track"]
    for i, j in zip(x["curve"], y["curve"], strict=True):
        assert {k: v for k, v in i.items() if k != "seconds"} == {
            k: v for k, v in j.items() if k != "seconds"
        }
    assert torch.equal(x["shuffle_rng"], y["shuffle_rng"])
    assert all(torch.equal(v, y["model"][k]) for k, v in x["model"].items())
    assert torch.equal(x["before_reload"], y["before_reload"])
    for i, params in x["optimizer"]["state"].items():
        assert all(torch.equal(v, y["optimizer"]["state"][i][k]) for k, v in params.items())


def test_many_grasps_in_same_owner_process(code):
    train = code("fv04_train")
    meta = pd.DataFrame(
        {"run_uid": ["owner"] * 3, "grasp_uid": ["graspA", "graspA", "graspB"], "phase": ["loading"] * 3}
    )
    truth = np.asarray([0.1, 0.1, 0.4])
    rows = train.predict_table(meta, truth, np.zeros_like(truth))
    all_phases = rows[rows.phase == "ALL"].set_index("uid")
    assert all_phases.loc["ALL", "mae_deg"] == pytest.approx(0.2)
    assert all_phases.loc["graspA", "rows"] == 2
    assert all_phases.loc["graspB", "rows"] == 1

    class Zero:
        def predict(self, x):
            return np.zeros(len(x))

    key, _, _ = train.validate(Zero(), np.zeros((3, WIDTH)), truth, meta, False)
    assert key[0] == pytest.approx(0.25)


def test_signed_subset_requires_actual_availability(code):
    fit = code("fv04_train").fitting_rows
    table = pd.DataFrame({"phase": ["loading"] * 1000, "split": ["train"] * 999 + ["dev"]})
    y = np.ones(1000)
    y[-1] = -0.5
    with pytest.raises(ValueError, match="Insufficient signed"):
        fit(table, y)
    y[500] = -0.1
    picks = fit(table, y)
    assert 500 in picks and 999 not in picks


def test_lexical_grasp_ids_survive_round_trip(code, tmp_path, monkeypatch):
    data = code("fv04_data")
    monkeypatch.setattr(data, "revision", lambda: "test")
    ids = ["001", "1", "NA"]
    rows = pd.DataFrame(
        {
            "run_uid": ["first", "first", "second"],
            "episode_uid": ["01", "02", "03"],
            "tick_id": [3, 30, 4],
            "split": ["train", "train", "dev"],
            "grasp_uid": ids,
            "phase": ["loading"] * 3,
            "delta_deg": [0.1, -0.2, 0.3],
        }
    )
    data.checked_cache(
        tmp_path, np.zeros((3, WIDTH)), rows, {"source": "new", "runs": [{"grasp_uid": i} for i in ids]}
    )
    _, _, table, _ = data.load_cache(tmp_path)
    assert list(table.grasp_uid) == ids
    counts = pd.read_csv(tmp_path / "coverage.csv").set_index("split")
    assert counts.loc["train", "runs"] == 1 and counts.loc["train", "grasps"] == 2


def test_event_ticks_must_be_inside_same_physical_hold(code, monkeypatch):
    m = code("fv04_recordings")
    monkeypatch.setattr(m, "successful_write", lambda row: row.get("write"))
    shared = {
        "target_source": "episode",
        "target_version": 1,
        "force_target_effective_N": 2.0,
        "force_target_requested_N": 2.0,
        "write": 123,
        "send_end_ns": 124,
        "decision_anchor_ns": 130,
        "close_sign": 1,
        "q_sent_deg": 4.0,
        "epoch": 0,
        "segment_id": 1,
    }
    pre = {**shared, "tick_id": 1, "feedback_stage": "pre_contact", "phase": "FOLLOW", "q_sent_deg": 4.02}
    reset = {
        **shared,
        "tick_id": 2,
        "feedback_stage": "reset",
        "phase": "FORCE_TRACK",
        "gripper_action_source": "transition",
        "teacher_active": False,
        "contact_estimate_valid": True,
        "contact_estimate": "contact",
        "clip_flags": [],
        "delta_i_deg": 0.0,
        "delta_p_deg": 0.0,
        "phase_at_tick_start": "FOLLOW",
        "phase_before": "FOLLOW",
        "transition": "FOLLOW->FORCE_TRACK",
        "hybrid_transition": "FOLLOW->FORCE_TRACK",
        "phase_after": "FORCE_TRACK",
        "q_prev_sent_deg": 4.02,
        "prev_successful_tick_id": 1,
        "contact_force_threshold_N": 0.1,
        "force_left_N": 0.2,
        "force_right_N": 0.2,
        "delta_contact_deg": -0.02,
        "delta_raw_deg": -0.02,
    }
    feedback = [
        {
            **shared,
            "tick_id": i,
            "feedback_stage": "force_feedback",
            "phase": "FORCE_TRACK",
            "gripper_action_source": "teacher",
            "teacher_active": True,
        }
        for i in range(3, 8)
    ]
    release = {
        **shared,
        "tick_id": 8,
        "feedback_stage": "inactive",
        "phase_before": "FORCE_TRACK",
        "phase": "FOLLOW_WAIT_CLEAR",
        "phase_after": "FOLLOW_WAIT_CLEAR",
        "transition": "FORCE_TRACK->FOLLOW_WAIT_CLEAR",
        "hybrid_transition": "FORCE_TRACK->FOLLOW_WAIT_CLEAR",
        "phase_at_tick_start": "FORCE_TRACK",
        "prev_successful_tick_id": 7,
        "gripper_action_source": "teleop",
        "q_sent_deg": 3.0,
        "q_prev_sent_deg": 4.0,
        "close_sign": 1,
    }
    rows = [pre, reset, *feedback, release]
    record = {"target_N": 2.0, "lift_tick": 3, "transport_tick": 4, "supported_tick": 6, "release_tick": 8}
    m.check_stages(rows, record, False)
    for index, change in (
        (0, {"force_target_effective_N": 1.8}),
        (1, {"teacher_active": True}),
        (1, {"clip_flags": ["clip"]}),
        (1, {"phase_before": "FORCE_TRACK"}),
        (1, {"transition": None}),
        (1, {"contact_force_threshold_N": 1.0}),
        (1, {"delta_i_deg": 0.2}),
        (1, {"q_prev_sent_deg": 4.1}),
        (0, {"q_sent_deg": 4.03}),
        (7, {"q_prev_sent_deg": 4.1}),
        (7, {"prev_successful_tick_id": 5}),
        (7, {"decision_anchor_ns": 122}),
        (4, {"gripper_action_source": "student"}),
        (7, {"q_sent_deg": 4.0}),
        (7, {"write": None}),
    ):
        bad = list(rows)
        bad[index] = {**rows[index], **change}
        with pytest.raises(ValueError):
            m.check_stages(bad, record, False)
    for key in ("lift_tick", "transport_tick", "supported_tick", "release_tick"):
        with pytest.raises(ValueError):
            m.check_stages(rows, {**record, key: 9}, False)


def test_archive_exemption_does_not_allow_arbitrary_split_or_change_other_sources(code):
    check = code("fv04_data").validate_split
    frame = pd.DataFrame({"run_uid": ["shared", "shared"], "tick_id": [1, 2], "split": ["train", "dev"]})
    for source in ("new", "archive", "pilot"):
        with pytest.raises(ValueError):
            check(frame, {"source": source, "runs": []})


def test_full_factorial_design_is_paired_and_timing_masks_are_crossed(code):
    module = code("fv04_factorial")
    bank = module.design()
    assert len(bank) == 3456
    assert len(list(module.jobs(False))) == 37
    assert len(list(module.jobs(True))) == 15
    assert len(list(module.jobs(False, True))) == 45
    for i in range(0, len(bank), 16):
        each = bank[i : i + 16]
        assert len({(s.trial, s.initial) for s in each}) == 1
        assert len({(s.opening, s.age, s.cold) for s in each}) == 16
    env = code("fv04_workspace").Workcell(bank[:16])
    obs = env.observation()
    np.testing.assert_allclose(obs.force_now[:8], obs.force_now[8:])
    assert obs.force_mask[0].sum() > obs.force_mask[4].sum()
    assert (obs.anchor_ns[0] - obs.position_time_ns[0, -1]) == 500000
    assert (obs.anchor_ns[3] - obs.position_time_ns[3, -1]) == 18000000


def test_randomization_preserves_interim_denominators_and_never_activates(code):
    m = code("fv04_field_plan")
    demo, plan = m.orders()
    assert [len(plan.iloc[:32]), len(plan.iloc[32:])] == [32, 16]
    assert set(demo[demo.split == "dev"].session_slot).isdisjoint(demo[demo.split == "train"].session_slot)
    assert (demo.groupby(["object_slot", "target_slot"]).size() == 6).all()
    keys = ["object_slot", "target_slot", "method"]
    for frame, n in ((plan.iloc[:32], 2), (plan.iloc[32:], 1), (plan, 3)):
        assert len(frame.groupby(keys)) == 16
        assert (frame.groupby(keys).size() == n).all()
    assert (plan.groupby("block").method.nunique() == 4).all()
    assert (plan.groupby(["position", "method"]).size() == 3).all()
    assert plan.status.eq("planned_only").all() and demo.status.eq("planned_only").all()
    with pytest.raises(ValueError):
        m.check_site(m.blank_site())
    pd.testing.assert_frame_equal(plan, m.orders()[1])


def test_common_force_envelope_and_independent_instances(code):
    m = code("fv04_field_plan")
    site = m.blank_site()
    site.update(
        operator_reference="test_record",
        common_targets_N={"F1": 1, "F2": 2},
        band_N=0.2,
        dwell_s=0.3,
        pair_width_and_response_review="test",
    )
    for key, obj in site["objects"].items():
        obj.update(dict.fromkeys(obj, key))
        obj.update(width_mm=60, approved_min_N=0.5, approved_max_N=2.5)
    m.check_site(site)
    site["objects"]["B"]["approved_max_N"] = 1.9
    with pytest.raises(ValueError):
        m.check_site(site)
    site["objects"]["B"]["approved_max_N"] = 2.5
    site["excluded_instances"] = ["A"]
    with pytest.raises(ValueError):
        m.check_site(site)
    site["excluded_instances"] = []
    site["objects"]["B"]["instance"] = "A"
    with pytest.raises(ValueError):
        m.check_site(site)
