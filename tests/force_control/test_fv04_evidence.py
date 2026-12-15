"""No devices. Exact time base, failed-attempt and complete-series checks for the field results."""

import hashlib
import importlib
import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def ui(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    return importlib.import_module("fv04_physical_view")


def test_receipt_integrity_and_html_json(ui, tmp_path):
    p = tmp_path / "stream"
    value = b"first observation"
    p.write_bytes(value)
    expected = hashlib.sha256(value).hexdigest()
    assert ui.checked(p, expected) == value
    p.write_bytes(value + b" ")
    with pytest.raises(ValueError):
        ui.checked(p, expected)
    raw = [{"text": "</script> & <script>"}]
    text = ui.render(raw)
    assert raw[0]["text"] not in text
    assert json.loads(text.split('type="application/json">')[1].split("</script>")[0]) == raw
    with pytest.raises(ValueError):
        ui.render([float("nan")])


def test_differentiate_servo_write_and_qualified_send(ui, monkeypatch):
    monkeypatch.setattr(ui, "successful_write", lambda r: r["write_ns"])
    q = {"write_ns": 2_000_000, "send_end_ns": 2_100_000, "q_sent_deg": -230.25}
    assert ui.coordinates(q, 1_000_000) == [1.1, -230.25, 1.0]
    q["write_ns"] = None
    assert ui.coordinates(q, 1_000_000) is None


def test_require_all_trials_including_interruptions(ui):
    full = [
        {
            "station": f"V{i:02}",
            "ordinal": i,
            "run_uid": str(i),
            "slot": slot,
            "target_N": n,
            "cycle": cycle,
            "group": role,
        }
        for i, (slot, n, cycle, role) in enumerate(product("AB", [2, 3], [1, 2, 3], ui.ROLES), 1)
    ]
    ui.validate_series(full)
    with pytest.raises(ValueError):
        ui.validate_series(full[:13] + full[14:])
    with pytest.raises(ValueError):
        ui.validate_series([*full[:-1], {**full[-1], "run_uid": "1"}])
    with pytest.raises(ValueError):
        ui.validate_series([*full[:-1], {**full[-1], "group": full[-2]["group"]}])
    for n in [0, 49]:
        with pytest.raises(ValueError):
            ui.v_folder(n)
