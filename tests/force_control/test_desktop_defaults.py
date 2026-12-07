"""Offline startup defaults and checkpoint pin checks."""

import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from lerobot.scripts.lerobot_force_teacher import StudentDeploymentConfig


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop launchers")
@pytest.mark.parametrize("teacher", [True, False])
def test_batch_launchers_select_distinct_profiles(tmp_path, monkeypatch, teacher):
    # Echo the arguments at the uv boundary without launching Qt or a device.
    (tmp_path / "uv.cmd").write_text("@echo %*\n", encoding="ascii")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    launcher = "run_force_pos_teacher.bat" if teacher else "run_force_student.bat"
    repo = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [os.environ["COMSPEC"], "/d", "/c", launcher, "--smoke-test"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "b601_desktop.py" in result.stdout and "--smoke-test" in result.stdout
    assert ("--no-deployment-defaults" in result.stdout) == teacher


@pytest.fixture
def defaults_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_teacher"))
    return importlib.import_module("desktop_defaults")


def test_profile_resolves_relative_paths_and_rejects_changed_model(tmp_path, defaults_module):
    model = tmp_path / "model.pt"
    model.write_bytes(b"original")
    (tmp_path / "settings.json").write_text("{}")
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "mode": "student",
                "checkpoint": "model.pt",
                "sha256": hashlib.sha256(b"original").hexdigest(),
                "settings_file": "settings.json",
            }
        )
    )
    result = defaults_module.load_defaults(path)
    assert result["checkpoint"] == model
    model.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        defaults_module.load_defaults(path)


def test_default_selection_does_not_connect_or_start(defaults_module):
    calls = []
    page = SimpleNamespace(
        python=sys.executable,
        mode=SimpleNamespace(findData=lambda mode: 2, setCurrentIndex=lambda index: calls.append(index)),
        set_checkpoint=lambda path, python: calls.append((path, python)),
    )
    profile = {"mode": "student", "checkpoint": Path("model.pt"), "sha256": "a" * 64}
    defaults_module.apply_defaults(SimpleNamespace(student_deployment=page), profile)
    assert calls == [2, (Path("model.pt"), sys.executable)]
    assert page.default_model_pin == ("model.pt", "a" * 64)


def test_replaced_checkpoint_rejected_before_runtime_attachment(tmp_path, monkeypatch):
    path = tmp_path / "model.pt"
    path.write_bytes(b"placeholder")
    from lerobot.force_student import inference

    monkeypatch.setattr(
        inference, "load_inference", lambda *a, **k: SimpleNamespace(identity={"sha256": "b" * 64})
    )
    config = StudentDeploymentConfig(path, "student", checkpoint_sha256="a" * 64)
    with pytest.raises(ValueError, match="changed after model inspection"):
        config.attach(SimpleNamespace())


@pytest.mark.parametrize("pin", ["x" * 64, "a", 42])
def test_malformed_pin_rejected(tmp_path, pin):
    path = tmp_path / "model.pt"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="SHA256 pin"):
        StudentDeploymentConfig(path, "student", checkpoint_sha256=pin).validate()
