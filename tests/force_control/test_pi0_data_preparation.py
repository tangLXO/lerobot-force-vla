"""Explicit session splits and official episode-stat aggregation, without training."""

import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from examples.force_teacher.prepare_pi0_ab import prepare, resolve_sessions
from lerobot.datasets.factory import _use_selected_force_stats, selected_episode_stats


def dataset(tmp_path):
    root = tmp_path / "source"
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "teacher_episodes").mkdir()
    fields = {"observation.state": 7, "observation.force_target": 1, "observation.tactile": 2, "action": 7}
    records = []
    for index, value in enumerate((2.0, 100.0, 900.0)):
        control = root / "teacher" / f"ep{index}" / "control.jsonl"
        control.parent.mkdir(parents=True)
        control.write_text(json.dumps({"run_uid": f"run{index}"}) + "\n")
        record = {"episode_index": index}
        for key, width in fields.items():
            for stat in ("mean", "min", "max"):
                record[f"stats/{key}/{stat}"] = [value] * width
            record[f"stats/{key}/std"] = [1.0] * width
            record[f"stats/{key}/count"] = [10]
        records.append(record)
        (root / "meta" / "teacher_episodes" / f"ep{index}.json").write_text(
            json.dumps({"episode_uid": f"ep{index}", "episode_index": index, "complete": True})
        )
    pq.write_table(pa.Table.from_pylist(records), root / "meta/episodes/chunk-000/file-000.parquet")
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "fps": 50,
                "features": {
                    key: {"dtype": "float32", "shape": [width], "names": [str(i) for i in range(width)]}
                    for key, width in fields.items()
                },
            }
        )
    )
    document = {
        "repo_id": "local/test",
        "sessions": [
            {"session_id": "one", "split": "train", "episode_uids": ["ep0"]},
            {"session_id": "two", "split": "validation", "episode_uids": ["ep1"]},
            {"session_id": "three", "split": "test", "episode_uids": ["ep2"]},
        ],
    }
    return root, document


def test_selected_stats_exclude_heldout_and_leave_source_unchanged(tmp_path):
    root, _ = dataset(tmp_path)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    stats = selected_episode_stats(root, [0])
    np.testing.assert_array_equal(stats["observation.tactile"]["mean"], [2, 2])
    fake = SimpleNamespace(root=root, meta=SimpleNamespace(stats={"original": True}))
    _use_selected_force_stats(
        SimpleNamespace(trainable_config=SimpleNamespace(force_conditioning="none")), fake, [0]
    )
    assert fake.meta.stats == {"original": True}
    _use_selected_force_stats(
        SimpleNamespace(trainable_config=SimpleNamespace(force_conditioning="language_tactile")), fake, [0]
    )
    np.testing.assert_array_equal(fake.meta.stats["observation.force_target"]["mean"], [2])
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("legacy", [False, True])
def test_pi05_teacher_subsets_fit_only_training_episodes(tmp_path, legacy):
    root, _ = dataset(tmp_path)
    if legacy:
        (root / "meta/teacher_capture.json").write_text("{}")
    meta = SimpleNamespace(
        root=root,
        stats={"original": True},
        total_episodes=3,
        storage_format="lerobot",
        features={} if legacy else {"teacher.action_pre_safety": {}},
    )
    ds = SimpleNamespace(meta=meta, root=root)
    cfg = SimpleNamespace(trainable_config=SimpleNamespace(type="pi05"))
    assert not _use_selected_force_stats(cfg, ds, None)
    assert not _use_selected_force_stats(cfg, ds, [0, 1, 2])
    assert meta.stats == {"original": True}
    assert _use_selected_force_stats(cfg, ds, [0, 1])
    np.testing.assert_array_equal(meta.stats["action"]["count"], [20])
    np.testing.assert_array_equal(meta.stats["action"]["mean"], np.full(7, 51.0))


def test_configs_share_data_target_and_training_settings(tmp_path):
    root, doc = dataset(tmp_path)
    mapping = tmp_path / "sessions.json"
    mapping.write_text(json.dumps(doc))
    output = tmp_path / "prepared"
    prepare(root, mapping, output, base="lerobot/pi0_base", steps=10, seed=42, batch_size=2)
    a, b = (json.loads((output / f"train_{label}.json").read_text()) for label in ("A", "B"))
    assert a["dataset"] == b["dataset"]
    assert a["dataset"]["episodes"] == [0] and a["dataset"]["eval_split"] == 0
    assert a["policy"]["force_conditioning"] == "language"
    assert b["policy"]["force_conditioning"] == "language_tactile"
    assert "observation.force_target" not in a["policy"]["input_features"]
    assert "observation.force_target" not in b["policy"]["input_features"]
    assert a["policy"]["input_features"]["observation.state"]["shape"] == [7]
    assert a["steps"] == b["steps"] == 10
    assert a["seed"] == b["seed"] == 42
    assert a["policy"]["pretrained_path"] == b["policy"]["pretrained_path"] == "lerobot/pi0_base"


@pytest.mark.parametrize("damage", ["duplicate_episode", "duplicate_session", "unknown_episode"])
def test_session_map_does_not_silently_cross_splits(tmp_path, damage):
    root, doc = dataset(tmp_path)
    if damage == "duplicate_episode":
        doc["sessions"][1]["episode_uids"] = ["ep0"]
    elif damage == "duplicate_session":
        doc["sessions"][1]["session_id"] = "one"
    else:
        doc["sessions"][1]["episode_uids"] = ["not_saved"]
    with pytest.raises(ValueError):
        resolve_sessions(root, doc)


def test_renaming_sessions_does_not_split_one_actual_run(tmp_path):
    root, doc = dataset(tmp_path)
    (root / "teacher/ep1/control.jsonl").write_text(json.dumps({"run_uid": "run0"}) + "\n")
    with pytest.raises(ValueError, match="acquisition run"):
        resolve_sessions(root, doc)
