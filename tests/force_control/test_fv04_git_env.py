"""The provenance reader must preserve empty environment values on Windows."""

from __future__ import annotations

import importlib
import os
import shutil
from pathlib import Path


def test_revision_preserves_empty_environment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    bench = importlib.import_module("fv04_bench")
    monkeypatch.setenv("FV04_EMPTY_PROBE", "")
    seen = []

    def capture(*args, **kwargs):
        seen.append((args, kwargs))
        return "recorded-revision\n"

    monkeypatch.setattr(bench.subprocess, "check_output", capture)
    assert bench.revision() == "recorded-revision"
    ((args, kwargs),) = seen
    assert args == ([shutil.which("git"), "rev-parse", "HEAD"],)
    assert kwargs["cwd"] == bench.ROOT
    assert kwargs["env"] == dict(os.environ) and kwargs["env"] is not os.environ
    assert kwargs["env"]["FV04_EMPTY_PROBE"] == ""
