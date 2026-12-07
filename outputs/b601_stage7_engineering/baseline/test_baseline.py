"""CPU regression checks for the two asymmetric inequalities and the historical training branch."""

from prepare import audit
from score import registered_gates


def test_historical_control_has_every_required_update_and_recording_position():
    """The real control must be reusable without another training allocation."""
    result = audit()
    assert result["tested_uniform_updates"] == 500
    assert result["matched_recording_positions"] == 1000


def test_registration_uses_strict_shape_and_amplitude_and_zero_degradation_guards():
    """An equally static trajectory or an increased physical error must fail the named gate."""
    common = {"uid": "recording", "prefix_slots": 50, "seed": 417, "denoise": 10}
    uniform = dict(
        common, arm="uniform", subset="all", proximal_shape_relative_to_static=1.1, mae_deg=3.0, fk_mm=40
    )
    balanced = dict(uniform, arm="balanced", proximal_shape_relative_to_static=0.9)
    uniform_high = dict(common, arm="uniform", subset="high_motion", proximal_amplitude=0.25)
    balanced_high = dict(uniform_high, arm="balanced", proximal_amplitude=1.25)
    hold = dict(uniform, arm="source_hold", mae_deg=4)
    rows = [uniform, balanced, uniform_high, balanced_high, hold]
    assert all(registered_gates(rows, "recording").values())
    balanced["proximal_shape_relative_to_static"] = 1.0
    balanced["mae_deg"] = 3.000001
    balanced["fk_mm"] = 40.000001
    balanced_high["proximal_amplitude"] = 1.75
    assert not any(registered_gates(rows, "recording").values())
