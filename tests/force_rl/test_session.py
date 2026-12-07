"""Supervisor facts can outlive the final control tick."""

from types import SimpleNamespace

from lerobot.force_rl.session import RLSession


def test_status_row_merges_shutdown_save_receipt_without_changing_owner_evidence():
    session = object.__new__(RLSession)
    session.learner = SimpleNamespace(
        status={"updates": 1010},
        saved={
            "path": "last.pt",
            "deployment_path": "deployment.pt",
            "updates": 1016,
            "actor_updates": 16,
        },
        error=None,
    )
    session.sidecar = SimpleNamespace(status={"state": "saved"})
    frozen_tick = {
        "phase": "FAULT",
        "failure_reason": "rl_contact_lost",
        "rl": {"stage": "train", "saved": None},
    }
    final = session.status_row(frozen_tick)
    assert final["phase"] == "FAULT" and final["failure_reason"] == "rl_contact_lost"
    assert final["rl"]["stage"] == "train" and final["rl"]["learner"]["updates"] == 1016
    assert final["rl"]["learner"]["actor_updates"] == 16
    assert final["rl"]["saved"]["path"] == "last.pt"
    assert final["rl"]["saved"]["deployment_path"] == "deployment.pt"
    assert final["rl_sidecar"]["state"] == "saved"
    session.learner.saved["path"] = "changed"
    assert final["rl"]["saved"]["path"] == "last.pt"
    assert frozen_tick["rl"]["saved"] is None
