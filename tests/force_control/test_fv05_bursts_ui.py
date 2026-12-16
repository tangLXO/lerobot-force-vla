"""Exercise the operator's per-stage probe preview with an in-memory worker."""

import json
from dataclasses import asdict

import pytest

from tests.force_control.test_fv05_continuous_ui import panel as continuous_panel

panel = continuous_panel


def test_activating_bursts_excludes_single_probe_controls(panel):
    p, _ = panel
    assert p.probe_mode.currentData() == "single"
    p.probe1.setCurrentIndex(1)
    p.probe2.setCurrentIndex(3)
    p.width.setCurrentIndex(2)
    single = p.program()
    assert single.bursts is None and single.probe1 == "step" and single.probe2 == "hold"
    p.probe_mode.setCurrentIndex(1)
    plan = p.program()
    assert p.single_controls.isHidden() and not p.burst_controls.isHidden()
    assert plan.probe1 == plan.probe2 == "build"
    assert plan.bursts["amplitudes"] == [0.04] * 4
    assert plan.bursts["counts"] == [2] * 4 and plan.bursts["ticks"] == [5] * 4
    assert plan.burst_total_deg() == pytest.approx(0.96)
    assert p.settings(plan)["half_width"] == 0.04
    assert "0.96" in p.confirmation.text() and "每抓共 8 次" in p.probe_summary.text()
    p.burst_fields["counts"].setText("bad")
    p.probe_mode.setCurrentIndex(0)
    assert p.program() == single and p.settings(single)["half_width"] == 0.1
    assert p.burst_controls.isHidden() and p.burst_preview.isHidden()
    assert "探针种子" not in p.confirmation.text()


def test_all_pairs_on_both_pages_show_the_exact_events_and_odd_tail(panel):
    p, _ = panel
    p.total.setText("9")
    p.probe_mode.setCurrentIndex(1)
    plan = p.program()
    t = p.burst_table
    p.group.setValue(2)
    assert p.burst_pair.value() == 3
    for pair in (4, 1, 2, 3, 5):
        p.burst_pair.setValue(pair)
        assert p.group.value() == (pair + 1) // 2
        number = 2 * pair - 1
        events = plan.events(number)
        goals = plan.cycle(number).goals
        assert t.rowCount() == len(events)
        assert t.isColumnHidden(7) == (number == 9)
        assert plan.slot(number).version in p.burst_pair_info.text()
        for i, event in enumerate(events):
            cells = [t.item(i, col).text() for col in range(7)]
            assert cells == [
                str(event.stage + 1),
                str(goals[event.stage]),
                str(event.offset_ms),
                str(event.amplitude),
                str(event.ticks),
                str(20 * event.ticks),
                "＋ 闭向" if event.sign > 0 else "− 开向",
            ]
            if number != 9:
                other = plan.events(number + 1)[i]
                assert event.offset_ms == other.offset_ms
                assert (event.sign != other.sign) == (i == 0)
                assert t.item(i, 7).text() == ("＋ 闭向" if other.sign > 0 else "− 开向")
    assert p.program() == plan


def test_fixed_targets_with_distinct_settings_per_stage(panel):
    p, _ = panel
    p.mode.setCurrentIndex(1)
    p.probe_mode.setCurrentIndex(1)
    for key, value in {
        "counts": "1，2,1",
        "amplitudes": ".04, .05，.06",
        "ticks": "3,4,5",
        "seed": "89",
    }.items():
        p.burst_fields[key].setText(value)
    plan = p.program()
    assert plan.bursts == {
        "seed": 89,
        "counts": [1, 2, 1],
        "amplitudes": [0.04, 0.05, 0.06],
        "ticks": [3, 4, 5],
    }
    assert p.settings(plan)["half_width"] == 0.06
    for pair, targets in ((1, [2, 3, 3, 2]), (2, [3, 2, 2, 3])):
        p.burst_pair.setValue(pair)
        assert [float(p.burst_table.item(i, 1).text()) for i in range(4)] == targets
    assert "0.04 → 0.05 → 0.06" in p.confirmation.text()


@pytest.mark.parametrize(
    "key, value",
    [
        ("counts", "1,2"),
        ("counts", "0"),
        ("counts", "1.5"),
        ("counts", "1000000000"),
        ("ticks", "151"),
        ("ticks", "1,1,,1"),
        ("amplitudes", "nan"),
        ("amplitudes", "0.41"),
        ("seed", "-1"),
        ("seed", "4294967296"),
        ("seed", ""),
    ],
)
def test_invalid_bursts_clear_preview_and_block_preparation(panel, key, value):
    p, _ = panel
    p.probe_mode.setCurrentIndex(1)
    p.burst_fields[key].setText(value)
    assert p.burst_table.rowCount() == 0 and p.probe_summary.text()
    p.prepare()
    assert p.site is None and not p.worker.active and not p.launch.isEnabled()
    assert p.status.text() == p.probe_summary.text()
    assert p.tabs.currentIndex() == 1


def test_fit_respects_waveform_even_for_even_ticks(panel):
    p, _ = panel
    p.probe_mode.setCurrentIndex(1)
    p.burst_fields["counts"].setText("3")
    p.burst_fields["ticks"].setText("5,4,6,5")
    assert "1.2°" in p.probe_summary.text() and p.burst_table.rowCount() == 0
    p.burst_fit.click()
    plan = p.program()
    assert p.burst_table.rowCount() == 12 and len(set(plan.bursts["amplitudes"])) == 1
    assert 1.1999 <= plan.burst_total_deg() <= 1.2 + 1e-12


@pytest.mark.parametrize("multi", [True, False])
def test_authorization_matches_displayed_mode(panel, multi):
    p, _ = panel
    p.probe_mode.setCurrentIndex(int(multi))
    plan = p.program()
    p.prepare()
    p.read()
    assert not p.probe_controls.isEnabled()
    assert p.worker.settings["program"] == asdict(plan)
    assert p.worker.settings["half_width"] == p.settings(plan)["half_width"]
    if multi:
        p.burst_pair.setValue(5)
        assert p.program() == plan and "多次" in p.boxes["training"].text()
    p.person.setText("fixture")
    p.history.setText("simulation")
    for key, box in p.boxes.items():
        if key != "training":
            box.setChecked(True)
    p.start()
    assert not p.launch.isEnabled() and not p.worker.writes
    p.boxes["training"].setChecked(True)
    p.start()
    command = json.loads(p.worker.writes[0])
    assert command["training"] is True
    if multi:
        assert command["bursts_confirmed"] is True
    else:
        assert "bursts_confirmed" not in command


def test_independent_probe_seed_and_post_prepare_mutation_cancel(panel, monkeypatch):
    p, ui = panel
    p.probe_mode.setCurrentIndex(1)
    p.burst_fields["seed"].setText("17")
    plan = p.program()
    monkeypatch.setattr(ui.secrets, "randbits", lambda _: 1234)
    p.burst_fixed.setChecked(True)
    p.burst_redraw.click()
    assert plan == p.program()
    p.burst_fixed.setChecked(False)
    p.burst_redraw.click()
    assert plan.random == p.program().random and p.program().bursts["seed"] == 1234
    assert "探针种子 1234" in p.confirmation.text()
    p.prepare()
    p.read()
    p.person.setText("fixture")
    p.history.setText("fixture")
    for box in p.boxes.values():
        box.setChecked(True)
    p.burst_fields["seed"].setText("22")
    p.start()
    assert p.worker.writes == [b"STOP\n"] and p.stopped
