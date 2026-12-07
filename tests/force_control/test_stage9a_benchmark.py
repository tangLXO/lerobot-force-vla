"""Exercise shared scoring, causal identification and privileged calibration without hardware."""

import importlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from lerobot.force_student.contact_response import ContactFeedbackGRU
from lerobot.force_student.contact_simulation import ContactBatch, Trial
from lerobot.force_student.pilot_data import sha256_file

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "outputs/b601_stage9a/protocol.json").read_text(encoding="utf-8"))


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples/force_student"))
    return importlib.import_module("stage9a_benchmark")


def test_joint_scoring_keeps_sustained_return_later_relapse_and_stop(bench):
    case = Trial(bench.PROFILES[0], 4.0, 1, 42)
    clocks = np.arange(1, 251) * 20_000_000
    raw = np.arange(1, 2001) * 2_500_000
    finger = np.ones((len(raw), 2)) * 4
    finger[(raw >= 2e9) & (raw < 2.8e9)] = 3
    finger[(raw >= 3.6e9) & (raw < 3.8e9)] = 3.2
    finger[raw == 4e9, 1] = 13
    values = finger[7::8].mean(1)
    row = bench.score(case, clocks, values, raw, finger, np.zeros(250), clocks <= 4e9, CONFIG["benchmark"])
    assert (row["confirmed_return"], row["relapsed_after_return"], row["protection"], row["recovered"]) == (
        True,
        True,
        True,
        False,
    )
    assert row["return_confirm_after_end_s"] == 0.20 and row["trigger_right_N"] == 13
    assert row["valid_ticks"] == 200 and row["mae_planned_penalized_N"] > row["mae_observed_N"]
    gap = np.array([1, 300_000_001])
    assert bench.first_confirmed(gap, np.ones(2, bool), np.ones(2, bool), 200_000_000) == (None, None)


def test_identification_requires_observed_motion_and_cannot_read_true_profile(bench):
    cases = [Trial(bench.PROFILES[i], 4.0, 0, 90) for i in (0, 3)]
    obs = ContactBatch(cases).observation()
    gains = [1.25, 36.0]
    cfg = CONFIG["benchmark"]
    cal = {"excitation_deg": 0.927827, "contact_proxy_N": 0.0604}
    c2 = bench.AdaptiveIP(2, gains, 0.4, cal, cfg)
    plain = bench.IncrementalIP(np.tile(gains, (2, 1)))
    np.testing.assert_array_equal(c2(obs), plain(obs))
    assert not np.any(c2.valid | c2.usable)
    # All learned arms consume the same seven-channel physical history, state and explicit goal.
    torch.manual_seed(93)
    learned = bench.Learned(ContactFeedbackGRU(), CONFIG["response"]["current_max_age_ms"])
    assert learned(obs).shape == (2,)
    np.testing.assert_array_equal(learned(obs), learned(obs))


def test_new_names_noise_or_reused_seed_cannot_open_an_existing_contact(bench, tmp_path):
    cfg = dict(CONFIG["benchmark"])
    profile = asdict(bench.PROFILES[4])
    profile.update(name="different_name", noise_n=profile["noise_n"] + 0.00001)
    suite = {
        "role": "sealed_unknown_contact",
        "session_id": "unused_session",
        "profiles": [profile],
        "evaluation_definition_sha256": bench.evaluation_digest(cfg, CONFIG["response"]),
        "trials": [{"profile": profile["name"], "target_N": 4, "pulse": 1, "seed": cfg["development_seed"]}],
    }
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(suite), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        bench.cases_from_file(path, cfg, CONFIG["response"])
    cfg["sealed_suite"] = {
        "sha256": sha256_file(path),
        "additional_development_suites": [],
        "contact_separation": dict.fromkeys(bench.CONTACT_AXES, 0.005),
    }
    with pytest.raises(ValueError, match="seed"):
        bench.cases_from_file(path, cfg, CONFIG["response"])
    suite["trials"][0]["seed"] = 212121
    path.write_text(json.dumps(suite), encoding="utf-8")
    cfg["sealed_suite"]["sha256"] = sha256_file(path)
    with pytest.raises(ValueError, match="indistinguishable"):
        bench.cases_from_file(path, cfg, CONFIG["response"])


def test_matched_bc_provenance_rejects_relabelled_grasp_and_aux_extra_data(bench):
    common = {
        "init_sha256": "init",
        "bc_labels_sha256": "labels",
        "minibatch_order_sha256": "order",
        "session_ids": ["s1"],
        "seed": 42,
        "batch_size": 8,
        "updates": 10,
        "optimizer": "Adam",
        "learning_rate": 0.001,
    }
    arms = {
        "C3": {"training": {**common, "ordinary_uids": ["a", "b"], "recovery_uids": [], "aux_weight": 0}},
        "C4": {"training": {**common, "ordinary_uids": ["a"], "recovery_uids": ["c"], "aux_weight": 0}},
        "C5": {
            "training": {
                **common,
                "ordinary_uids": ["a"],
                "recovery_uids": ["c"],
                "aux_uids": ["c"],
                "aux_weight": 0.2,
            }
        },
    }
    assert set(bench.training_receipts(arms)) == set(arms)
    arms["C5"]["training"]["aux_uids"] = ["unknown"]
    with pytest.raises(ValueError, match="Auxiliary"):
        bench.training_receipts(arms)
    arms.pop("C5")
    arms["C4"]["training"]["recovery_uids"] = ["b"]
    with pytest.raises(ValueError, match="replace"):
        bench.training_receipts(arms)


def test_all_six_arms_reach_the_same_runner_with_fixture_weights(bench, tmp_path):
    import pandas as pd

    profile = asdict(bench.PROFILES[4])
    suite = {
        "role": "development",
        "profiles": [profile],
        "trials": [{"profile": profile["name"], "target_N": 4, "pulse": 0, "seed": 722}],
    }
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps(suite), encoding="utf-8")
    torch.manual_seed(21)
    model = ContactFeedbackGRU().state_dict()
    common = {
        "init_sha256": "fixture-init",
        "bc_labels_sha256": "fixture-labels",
        "minibatch_order_sha256": "fixture-order",
        "session_ids": ["fixture"],
        "seed": 42,
        "batch_size": 8,
        "updates": 1,
        "optimizer": "Adam",
        "learning_rate": 0.001,
    }
    entries = []
    for method in ("C3", "C4", "C5"):
        saved = {
            "schema": "b601.response_bc/1",
            "method": method,
            "unit": "delta_close_deg_per_decision",
            "model": model,
            "training": {
                **common,
                "ordinary_uids": ["a", "b"] if method == "C3" else ["a"],
                "recovery_uids": [] if method == "C3" else ["c"],
                "aux_weight": 0.2 if method == "C5" else 0,
                "aux_uids": ["c"] if method == "C5" else [],
            },
        }
        path = tmp_path / f"{method}.pt"
        torch.save(saved, path)
        entries.append(f"{method}={path}")
    out = tmp_path / "result"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples/force_student/stage9a_benchmark.py"),
            "--suite",
            str(cases),
            "--output",
            str(out),
            "--weights",
            *entries,
        ],
        check=True,
    )
    runs = pd.read_csv(out / "trials.csv").set_index("method")
    assert set(runs.index) == {"C0", "C1", "C2", "C3", "C4", "C5", "C3_historical_anchor"}
    assert (
        runs.loc[["C3", "C4", "C5"], ["mae_observed_N", "command_travel_deg", "peak_left_N"]]
        .nunique()
        .eq(1)
        .all()
    )
    assert json.loads((out / "receipt.json").read_text())["pending_weights"] == []
