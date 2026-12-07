"""The timing, exposure and comparator contracts are exercised without any device or policy server."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from examples.force_student.stage9a_response import MATCH, ProbeTrial, read_manifest
from lerobot.force_student.contact_response import (
    MS,
    ContactFeedbackGRU,
    ContactResponse,
    Samples,
    encode_history,
    load_response,
)

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT / "outputs/b601_stage9a/protocol.json").read_text(encoding="utf-8"))["response"]


def recording(uid, delta):
    # Clock fixture deliberately separates proposal, write, delayed position reception and tactile publication.
    times = 1_000_000_000 + np.arange(33, dtype=np.int64) * 20 * MS
    anchor = int(times[12])
    sent = np.where(times >= anchor, delta, 0.0)
    rx = times - 5 * MS
    ticks = pd.DataFrame(
        {
            "run_uid": uid,
            "tick_id": np.arange(len(times)),
            "decision_anchor_ns": times,
            "physical_context": "g1",
            "grip_rx_ns": rx,
            "grip_rx_seq": np.arange(len(times)),
            "q_measured_deg": np.where(rx > anchor + 30 * MS, delta * 0.4, 0),
            "feedback_valid": True,
            "send_status": "submitted",
            "submission_complete": True,
            "close_sign": 1,
            "grip_send_start_ns": times + 2 * MS,
            "grip_send_end_ns": times + 3 * MS,
            "q_sent_deg": sent,
            "safety_override": False,
            "clip_flags": "",
            "force_valid": True,
            "contact": True,
        }
    )
    ts = np.arange(times[0] - 20 * MS, times[-1] + MS, 2_500_000)
    raw = pd.DataFrame(
        {
            "run_uid": uid,
            "sequence": np.arange(len(ts)),
            "timestamp_ns": ts,
            "arrival_timestamp_ns": ts + 200_000,
            "is_valid": True,
            "force_left_N": 2 + (ts > anchor + 30 * MS) * 0.3 * delta,
            "force_right_N": 1.5 + (ts > anchor + 30 * MS) * 0.2 * delta,
        }
    )
    block = {
        "tick_id": 12,
        "known_at_ns": anchor - MS,
        "candidate_delta_deg": delta,
        "hold_until_ns": anchor + 210 * MS,
        "match_group": "matched",
        "minimum_distinct_command_deg": 0.01,
        "external_intervention_intervals_ns": [],
    }
    raw["episode_uid"] = uid
    return ticks, raw, block


def trial(t, r):
    return ProbeTrial.read(t, r, max_gap_ms=CFG["max_control_gap_ms"])


def test_asof_ignores_future_force_late_earlier_measurement_and_pending_command():
    times = np.array([10, 20, 30, 40], dtype="int64") * MS
    f = Samples(times, np.array([12, 35, 32, 45]) * MS, np.array([[1, 3], [900, 900], [2, 4], [800, 800]]))
    q = Samples(times, times, np.array([[1], [2], [3], [8000]]))
    u = Samples(times, times + 3 * MS, np.array([[0], [1], [2], [7000]]))

    def at(s, p, c, decision):
        return encode_history(s, p, c, decision_ns=decision * MS, start_ns=0, max_age_ms=(50, 50, 60))

    before = at(f, q, u, 32)
    np.testing.assert_array_equal(before.baseline, [2, 4, 3])
    assert before.reference_deg == 1
    cut = Samples(times[[0, 2]], f.available_ns[[0, 2]], f.value[[0, 2]])
    after = at(cut, q, u, 32)
    np.testing.assert_array_equal(before.bins, after.bins)
    np.testing.assert_array_equal(before.state, after.state)
    with pytest.raises(ValueError, match="stale"):
        at(f, q, u, 110)


def test_realized_hold_three_separate_observed_labels_and_long_window_censoring():
    ticks, raw, plan = recording("one", 1.0)
    h, _, y, diag = trial(ticks, raw).probe(plan, CFG)
    np.testing.assert_array_equal(h.baseline, [2, 1.5, 0])
    np.testing.assert_allclose(y, [[0, 0, 0], [0.3, 0.2, 0.4], [0.3, 0.2, 0.4]], atol=1e-10)
    assert [r["position_offset_ms"] for r in diag] == [-5] * 3
    # A new reference was selected at +20 ms, but entered the bus only at +22 ms.
    ticks.loc[13:, "q_sent_deg"] = -1.0
    _, _, y, info = trial(ticks, raw).probe(plan, CFG)
    np.testing.assert_array_equal(y[0], 0)
    assert np.isnan(y[1:]).all() and info[1]["status"] == "hold_changed_or_unconfirmed"
    with pytest.raises(ValueError, match="registered before"):
        trial(ticks, raw).probe({**plan, "known_at_ns": int(ticks.decision_anchor_ns.iat[12]) + 1}, CFG)


@pytest.mark.parametrize(
    "issue", ["failed", "safety", "wrong_action", "context", "gap", "stale_angle", "short_hold"]
)
def test_unobserved_or_unexecuted_outcomes_never_become_training_zeros(issue):
    t, r, s = recording("one", 1.0)
    if issue == "failed":
        t.loc[12, ["send_status", "submission_complete"]] = ["partial", False]
    if issue == "safety":
        t.loc[12, "safety_override"] = True
    if issue == "wrong_action":
        s["candidate_delta_deg"] = -0.5
    if issue == "context":
        t.loc[14:, "physical_context"] = "regrasp"
    if issue == "gap":
        t = t.drop(index=14)
    if issue == "stale_angle":
        t.loc[13:, "feedback_valid"] = False
    if issue == "short_hold":
        s["hold_until_ns"] = int(t.decision_anchor_ns.iat[12]) + 45 * MS
    _, _, labels, _ = trial(t, r).probe(s, CFG)
    assert np.isnan(labels[1:]).all()


def manifest_fixture(folder):
    trials, ticks, native = [], [], []
    for split in ("train", "dev"):
        for i, delta in enumerate([-1.0, 0.0, 1.0]):
            uid = f"{split}-{i}"
            t, r, p = recording(uid, delta)
            ticks.append(t)
            native.append(r)
            trials.append(
                {
                    "run_uid": uid,
                    "episode_uid": uid,
                    "session_id": split,
                    "split": split,
                    "condition_id": "fixture",
                    "minimum_distinct_command_deg": 0.01,
                    "external_intervention_intervals_ns": [],
                    "ticks": "ticks.parquet",
                    "native_force": "native.parquet",
                    "probes": [p],
                }
            )
    pd.concat(ticks).to_parquet(folder / "ticks.parquet", index=False)
    pd.concat(native).to_parquet(folder / "native.parquet", index=False)
    data = {"schema": "b601.response.probes/1", "match_max_span": dict.fromkeys(MATCH, 0.1), "trials": trials}
    path = folder / "manifest.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return data, path


def test_grouped_training_entry_point_equal_origins_reloads_without_backbone(tmp_path):
    _, path = manifest_fixture(tmp_path)
    source = tmp_path / "config.json"
    source.write_text(json.dumps({"response": {**CFG, "updates": 1}}), encoding="utf-8")
    output = tmp_path / "fit"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples/force_student/stage9a_response.py"),
            "--config",
            str(source),
            "--manifest",
            str(path),
            "--output",
            str(output),
        ],
        check=True,
    )
    score = pd.read_csv(output / "per_grasp_mae.csv")
    assert set(score.model) == {"P0", "trend", "local_action", "P1", "P2"}
    assert score.groupby(["dev_run_uid", "horizon_ms", "output"]).n.nunique().eq(1).all()
    samples, _ = read_manifest(path, CFG)
    z1, p1 = load_response(output / "P1.pt")(samples[0][1], [-1, 0, 1])
    z2, p2 = load_response(output / "P2.pt")(samples[0][1], [-1, 0, 1])
    assert z1.shape == z2.shape == (16,)
    np.testing.assert_array_equal(p1[100][0], p1[100][2])
    assert not np.allclose(p2[100][0], p2[100][2])


def test_anti_leakage_session_reuse_and_initial_state_matching(tmp_path):
    data, path = manifest_fixture(tmp_path)
    data["trials"][-1]["session_id"] = "train"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="disjoint"):
        read_manifest(path, CFG)
    data["trials"][-1]["session_id"] = "dev"
    path.write_text(json.dumps(data), encoding="utf-8")
    raw = pd.read_parquet(tmp_path / "native.parquet")
    raw.loc[raw.run_uid.eq("dev-2"), "force_left_N"] += 1
    raw.to_parquet(tmp_path / "native.parquet", index=False)
    _, audit = read_manifest(path, CFG)
    assert {row["status"] for row in audit if row["split"] == "dev"} == {"unmatched_initial_state"}


def test_auxiliary_gradients_reach_same_physical_encoder_goal_only_affects_action():
    torch.manual_seed(2)
    model = ContactFeedbackGRU()
    bins, state, candidate = torch.ones(1, 8, 7), torch.zeros(1, 7), torch.ones(1)
    z = model.dynamics.encode(bins).detach()
    a = model(bins, state, torch.zeros(1))
    b = model(bins, state, torch.ones(1) * 5)
    assert not torch.equal(a, b)
    torch.testing.assert_close(z, model.dynamics.encode(bins))
    model.auxiliary(bins, state, candidate).square().mean().backward()
    assert model.dynamics.history.weight_ih_l0.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.action.parameters())
    assert isinstance(model.dynamics, ContactResponse)


def test_realized_direction_prehistory_and_contact_are_all_required():
    t, r, p = recording("one", 1.0)
    t.loc[12:, "q_sent_deg"] = 0.0
    _, _, _, reasons = trial(t, r).probe({**p, "candidate_delta_deg": 1e-6}, CFG)
    assert all(v["status"] == "unresolved_submitted_direction" for v in reasons)
    t.loc[12, "contact"] = False
    _, _, _, reasons = trial(t, r).probe(p, CFG)
    assert all(v["status"] == "no_confirmed_contact_at_origin" for v in reasons)
    t.loc[11, "grip_send_end_ns"] = t.loc[12, "decision_anchor_ns"] + 1
    with pytest.raises(ValueError, match="flight"):
        trial(t, r)
    t, r, _ = recording("one", 1.0)
    t.loc[13:, "grip_rx_seq"] = 12
    with pytest.raises(ValueError, match="repeated position"):
        trial(t, r)


def test_loss_of_contact_with_held_reference_remains_an_outcome():
    t, r, p = recording("one", 1.0)
    t.loc[14:, "contact"] = False
    t["history_context"] = np.where(t.tick_id < 15, 0, 1)
    r.loc[r.timestamp_ns >= t.decision_anchor_ns.iat[14], ["force_left_N", "force_right_N"]] = 0.0
    _, _, labels, _ = trial(t, r).probe(p, CFG)
    np.testing.assert_allclose(labels[1, :2], [-2.0, -1.5])


def test_missing_dev_support_does_not_release_unscored_long_heads(tmp_path):
    data, path = manifest_fixture(tmp_path)
    for meta in data["trials"]:
        if meta["split"] == "dev":
            spec = meta["probes"][0]
            spec["hold_until_ns"] = spec["known_at_ns"] + 50 * MS
    path.write_text(json.dumps(data), encoding="utf-8")
    from examples.force_student.stage9a_response import fit_comparators

    samples, _ = read_manifest(path, CFG)
    assert fit_comparators(samples, {**CFG, "updates": 1}, tmp_path, {}) == [20]
    saved = torch.load(tmp_path / "P2.pt", map_location="cpu", weights_only=True)
    assert saved["trained_horizons_ms"] == [20, 100, 200]
    _, pred = load_response(tmp_path / "P2.pt")(samples[0][1], [0, 1])
    assert set(pred) == {20}
    scores = pd.read_csv(tmp_path / "action_vs_hold.csv")
    blind = scores.model.isin(["P0", "P1", "trend"])
    assert (scores[blind].predicted_same_history_difference == 0.0).all()


def test_prior_is_calibration_only_paired_by_regrasp_and_frozen_before_lookup(tmp_path, monkeypatch):
    import importlib

    from lerobot.force_student.pilot_data import sha256_file

    monkeypatch.syspath_prepend(str(ROOT / "examples/force_student"))
    oracle = importlib.import_module("stage9a_oracle")
    data, path = manifest_fixture(tmp_path)
    with pytest.raises(ValueError, match="disjoint"):
        oracle.build_prior(path, CFG)
    for meta in data["trials"]:
        meta["split"] = "oracle_calibration"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="disjoint"):
        read_manifest(path, CFG)
    prior = oracle.build_prior(path, CFG)
    out = tmp_path / "prior.json"
    out.write_text(json.dumps(prior), encoding="utf-8")
    identity = {"new_run_uid": "blind", "new_episode_uid": "blind-recording", "new_session": "independent"}
    route = {"frozen_sha256": sha256_file(out), "condition_id": "fixture", "match_group": "matched"}
    receipt = tmp_path / "issued.json"
    digest = oracle.issue_prior(out, receipt, **identity, **route)
    issued = json.loads(receipt.read_text())
    args = {
        **identity,
        "ledger_receipt_sha256": digest,
        "ledger_ns": issued["issued_ns"] + 1,
        "decision_ns": issued["issued_ns"] + 2,
        "decision_host": issued["host"],
    }
    cells = oracle.prior_for_attempt(out, receipt, **args)
    assert len(cells) == 9 and {c["n_sessions"] for c in cells} == {2}
    for update in (
        {"decision_ns": issued["issued_ns"] - 1},
        {"new_run_uid": "dev-1"},
        {"new_session": "train"},
        {"new_episode_uid": "dev-1"},
        {"ledger_receipt_sha256": "wrong"},
    ):
        with pytest.raises(ValueError):
            oracle.prior_for_attempt(out, receipt, **{**args, **update})
    with pytest.raises(ValueError, match="independent"):
        oracle.issue_prior(out, tmp_path / "reused.json", **{**identity, "new_episode_uid": "dev-1"}, **route)
    with pytest.raises(FileExistsError):
        oracle.issue_prior(out, receipt, **identity, **route)
