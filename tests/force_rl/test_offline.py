"""Verify the standalone synthetic BC workflow and its evidence artifacts."""

import csv
import json
from dataclasses import replace

import pytest
import torch

from lerobot.force_control.tuning import OPTIONAL_GROUPS, default_values, save_settings
from lerobot.force_rl.config import RLConfig
from lerobot.force_rl.learner import BCConfig, load_policy
from lerobot.force_rl.model import ModelConfig
from lerobot.force_rl.offline import run_offline
from lerobot.force_rl.process import load_cpu_policy
from lerobot.force_rl.session import RLSession


@pytest.mark.parametrize("relative", [False, True])
def test_synthetic_demo_writes_reloadable_checkpoint_and_timeline(tmp_path, relative):
    """A one-epoch software run produces the same artifacts as Teacher training."""
    config = replace(
        RLConfig(),
        model=ModelConfig(gru_width=4, state_widths=(4,), actor_widths=(4,), critic_widths=(4,)),
        bc=BCConfig(epochs=1, batch_size=100, relative_force_rate=relative),
    )
    output = tmp_path / "demo"
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        report = run_offline(config, output, demo=True, device="cpu")
    finally:
        torch.set_num_threads(threads)

    assert report["evaluation_scope"] == "synthetic_demo"
    assert not report["independent_validation"]
    assert report["teacher_forced_speed_error"]["val"]["count"] == 200
    _, _, scale, contract = load_policy(output / "best.pt")
    assert scale == config.action
    assert contract["source"] == "synthetic_demo"
    assert RLConfig.load(output / "config.json") == config
    policy = load_cpu_policy(output / "best.pt", "synthetic")
    session = object.__new__(RLSession)
    session.backend = "fake"
    session.config = config
    session.validate_policy(policy)
    session.config = replace(config, bc=replace(config.bc, relative_force_rate=not relative))
    with pytest.raises(ValueError, match="Checkpoint input"):
        session.validate_policy(policy)
    assert json.loads((output / "bc_report.json").read_text(encoding="utf-8")) == report
    with (output / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 600
    assert all(row["predicted_speed_deg_s"] for row in rows)
    assert any(float(row["submitted_speed_deg_s"]) < 0 for row in rows)


def test_offline_output_cannot_be_created_in_source_dataset(tmp_path):
    """Reject output paths within any Teacher source before creating files."""
    root = tmp_path / "source"
    output = root / "nested"
    root.mkdir()
    with pytest.raises(ValueError, match="outside the source"):
        run_offline(RLConfig(), output, train_roots=[root], check_only=True)
    assert not output.exists()


def test_ip_settings_only_pin_the_action_scale(tmp_path):
    """Inherit both saved directional speed limits without modifying the I-P profile."""
    settings = tmp_path / "ip.json"
    values = default_values() | {"max_open_speed_deg_s": "700", "max_close_speed_deg_s": "650"}
    save_settings(settings, values, dict.fromkeys(OPTIONAL_GROUPS, False), tmp_path / "calibration.json")
    before = settings.read_bytes()
    output = tmp_path / "demo"
    config = RLConfig()
    run_offline(config, output, demo=True, check_only=True, ip_settings=settings)
    assert settings.read_bytes() == before
    assert RLConfig.load(output / "config.json") == replace(
        config, action=replace(config.action, opening_deg_s=700, closing_deg_s=650)
    )
    report = json.loads((output / "data_report.json").read_text(encoding="utf-8"))
    assert report["action_scale_ip_settings"] == str(settings)
    values["max_close_speed_deg_s"] = "350"
    save_settings(settings, values, dict.fromkeys(OPTIONAL_GROUPS, False), tmp_path / "calibration.json")
    with pytest.raises(ValueError, match="within both hardware limits"):
        run_offline(config, tmp_path / "incompatible", demo=True, check_only=True, ip_settings=settings)
