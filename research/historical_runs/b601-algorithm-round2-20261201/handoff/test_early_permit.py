import json
from dataclasses import replace

import numpy as np
import pytest

from early_permit import HERE, TTL_NS, Lease, Permission, Router, base, offset_for


def fixture_with(oracle):
    controls = [
        {"decision_anchor_ns": i * 20_000_000, "send_start_ns": i * 20_000_000 + 1, "epoch": 1}
        for i in range(30)
    ]
    return Router(
        controls, {"episode_uid": "u"}, np.zeros((30, 50)), "oracle", "new_observation", False, oracle
    )


def grant_at(t):
    return Permission("u", 1, t, t * 20_000_000, True)


def test_no_contact_never_engages_even_with_false_grant():
    router = fixture_with({0: grant_at(0)})
    assert all(router.route(base.FOLLOW, False, False, False, False) == base.FOLLOW for _ in range(30))
    assert router.log[0]["live"] and not router.log[-1]["live"]


def test_false_grant_plus_spurious_contact_is_a_real_failure_mode():
    router = fixture_with({0: grant_at(0)})
    assert router.route(base.FOLLOW, False, False, False, False) == base.FOLLOW
    # Input intentionally represents accidental collision; this two-signal interface cannot identify the object.
    assert router.route(base.FOLLOW, True, False, False, False) == base.HOLD


def test_grant_used_once_and_post_contact_hold_persists_until_new_follow():
    router = fixture_with({0: grant_at(0)})
    assert router.route(base.FOLLOW, False, False, False, False) == base.FOLLOW
    assert router.route(base.FOLLOW, True, False, False, False) == base.HOLD
    assert router.lease.consumed
    for _ in range(15):
        assert router.route(base.HOLD, True, False, False, False) == base.HOLD
    assert router.route(base.HOLD, True, True, False, False) == base.HOLD
    assert router.route(base.HOLD, True, False, True, False) == base.EXIT
    assert router.route(base.EXIT, True, True, True, False) == base.EXIT


@pytest.mark.parametrize(
    "mode",
    ["missing", "revoked", "duplicate_after_cancel", "expired", "arrived_after_contact", "wrong_epoch"],
)
def test_no_admission_from_nonqualifying_events(mode):
    early = grant_at(0)
    scripts = {
        "missing": {},
        "revoked": {0: early, 1: replace(grant_at(1), grant=False)},
        "duplicate_after_cancel": {0: early, 1: replace(grant_at(1), grant=False), 2: early},
        "expired": {0: early},
        "arrived_after_contact": {12: grant_at(11)},
        "wrong_epoch": {10: replace(grant_at(10), epoch=0)},
    }
    router = fixture_with(scripts[mode])
    for i in range(16):
        assert router.route(base.FOLLOW, i >= 12, True, False, False) == base.FOLLOW


def test_wrong_identity_reordered_and_stale_cannot_cancel_current_permit():
    l = Lease("u", 1)
    last = Permission("u", 1, 5, 20, True)
    assert l.accept(last, 25) == "grant"
    assert l.accept(replace(last, grasp="v", grant=False, sequence=6), 26) == "wrong_identity"
    assert l.accept(replace(last, grant=False, sequence=4), 26) == "duplicate_or_old"
    assert l.accept(replace(last, sequence=6, observed_ns=40), 26) == "future"
    assert l.at_contact(20 + TTL_NS) and not l.at_contact(21 + TTL_NS)
    assert l.accept(replace(last, sequence=6), 21 + TTL_NS) == "stale"


def test_forecast_is_not_an_explicit_authorization():
    forecast = np.zeros(50)
    forecast[32] = 0.7
    assert offset_for(forecast, "now") is None
    assert offset_for(forecast, "any_50") == 32


def test_archives_match_and_oracle_is_a_separate_positive_control():
    s = json.loads((HERE / "summary.json").read_text())
    for uid, n, lo, hi, exit0, exitq in (
        ("7816e7b8", 387, 387, 388, 660, 476),
        ("9d6d8602", 451, 451, 452, 690, 512),
    ):
        ep = s["episodes"][uid]
        assert ep["precontact_source_scores"]["new_observation"]["scores"] == 50 * n
        for schedule in ("new_observation", "queued_50"):
            audit = ep["precontact_source_scores"][schedule]
            assert audit["max_p_any50"] < s["threshold"] and audit["origin_with_any_hold"] == 0
            v = ep["variants"]
            for case in (
                "now",
                "any_50",
                "expired",
                "early_expired",
                "delivered_after_contact",
                "revoked",
                "replay_after_cancel",
                "wrong_grasp",
                "none",
            ):
                result = v[f"{schedule}/{case}/prior_only/ideal_arm"]
                assert result["reset"] is None and result["first_GRU"] is None
            oracle = v[f"{schedule}/oracle/prior_only/ideal_arm"]
            assert (oracle["reset"], oracle["first_GRU"]) == (lo, hi)
            assert oracle["exit"] == (exit0 if schedule == "new_observation" else exitq)
            assert oracle["entry_to_release_pass"] == (schedule == "new_observation")
            assert v[f"{schedule}/oracle/prior_only/ttl200"]["fault"] == "arm_intent_expired@10"
