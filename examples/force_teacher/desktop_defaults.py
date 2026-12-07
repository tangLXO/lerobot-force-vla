"""Pinned local deployment defaults; reading them never connects hardware."""

import hashlib
import json
from pathlib import Path

DEFAULT_PROFILE = Path(__file__).resolve().parents[2] / "b601_student_default.json"


def load_defaults(path):
    """Resolve profile-relative artifacts and reject an altered default model."""
    path = Path(path).resolve()
    profile = json.loads(path.read_text(encoding="utf-8"))
    if profile.get("schema") != 1 or profile.get("mode") != "student":
        raise ValueError("Invalid default Student deployment profile")
    checkpoint = (path.parent / profile["checkpoint"]).resolve()
    settings = (path.parent / profile["settings_file"]).resolve()
    if not settings.is_file():
        raise ValueError("Default deployment settings are missing")
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != profile["sha256"]:
        raise ValueError("Default Student checkpoint SHA256 mismatch")
    return {**profile, "checkpoint": checkpoint, "settings_file": settings}


def apply_defaults(window, profile):
    """Select and inspect the pinned default; leave device start to the operator."""
    page = window.student_deployment
    page.default_model_pin = (str(profile["checkpoint"]), profile["sha256"])
    page.mode.setCurrentIndex(page.mode.findData(profile["mode"]))
    page.set_checkpoint(profile["checkpoint"], page.python)
