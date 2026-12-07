"""Prepare official PI0 train configs from an explicit session split; never train or connect."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import selected_episode_stats
from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.utils.feature_utils import dataset_to_policy_features


def resolve_sessions(root: Path, document: dict) -> dict[str, list[int]]:
    """Resolve real episode identities, keeping every acquisition session in one split."""
    manifests = {
        item["episode_uid"]: item
        for path in (root / "meta" / "teacher_episodes").glob("*.json")
        if (item := json.loads(path.read_text(encoding="utf-8"))).get("complete") is True
    }
    splits = {"train": [], "validation": [], "test": []}
    sessions, episodes = set(), set()
    run_splits = {}
    for session in document["sessions"]:
        name, split = session["session_id"], session["split"]
        if not name or name in sessions or split not in splits:
            raise ValueError("Each named acquisition session must have one split")
        sessions.add(name)
        for uid in session["episode_uids"]:
            if uid not in manifests or uid in episodes:
                raise ValueError(f"Unknown, incomplete or repeated episode: {uid}")
            with (root / "teacher" / uid / "control.jsonl").open(encoding="utf-8") as stream:
                run_uid = json.loads(next(stream))["run_uid"]
            if not run_uid or (run_uid in run_splits and run_splits[run_uid] != split):
                raise ValueError("One recorded acquisition run cannot cross training/evaluation splits")
            run_splits[run_uid] = split
            episodes.add(uid)
            splits[split].append(manifests[uid]["episode_index"])
    if not splits["train"]:
        raise ValueError("Fill the session map with actual training episode UIDs first")
    return {key: sorted(values) for key, values in splits.items()}


def prepare(
    root: Path,
    session_map: Path,
    output: Path,
    *,
    base: str,
    steps: int,
    seed: int,
    batch_size: int,
    device: str = "cpu",
):
    """Write A/B configs and a split/statistics receipt outside the dataset."""
    root, output = root.resolve(), output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Preparation outputs must be outside the read-only source dataset")
    document = json.loads(session_map.read_text(encoding="utf-8"))
    splits = resolve_sessions(root, document)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    features = dataset_to_policy_features(info["features"])
    for key, shape in (
        ("observation.state", (7,)),
        ("action", (7,)),
        ("observation.tactile", (2,)),
        ("observation.force_target", (1,)),
    ):
        if tuple(features[key].shape) != shape:
            raise ValueError(f"Expected the B601 capture feature {key} {shape}")
    stats = selected_episode_stats(root, splits["train"])
    output.mkdir(parents=True, exist_ok=False)
    for label, mode in (("A", "language"), ("B", "language_tactile")):
        inputs = {
            key: feature
            for key, feature in features.items()
            if key == "observation.state" or key.startswith("observation.images.")
        }
        policy = PI0Config(
            pretrained_path=Path(base),
            force_conditioning=mode,
            input_features=inputs,
            output_features={"action": features["action"]},
            device=device,
            push_to_hub=False,
            use_relative_actions=False,
        )
        policy.validate_features()
        config = TrainPipelineConfig(
            dataset=DatasetConfig(
                repo_id=document["repo_id"], root=str(root), episodes=splits["train"], eval_split=0
            ),
            policy=policy,
            output_dir=output / f"train_{label}",
            steps=steps,
            seed=seed,
            batch_size=batch_size,
        )
        payload = config.to_dict()
        # Keep Hub IDs portable when preparing configs on Windows for Linux training.
        payload["policy"]["pretrained_path"] = base
        (output / f"train_{label}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    receipt = {
        "root": str(root),
        "sessions": document["sessions"],
        "episode_indices": splits,
        "training_stats": {
            key: {name: value.tolist() for name, value in values.items()} for key, values in stats.items()
        },
        "base_checkpoint": base,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "action_fps": info["fps"],
        "trained": False,
        "device": policy.device,
        "note": "Validation/test lists are for separate evaluation, not automatic per-task eval_split.",
    }
    (output / "split_and_stats.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--session-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--base", required=True, help="Official PI0 base checkpoint path/repo, not an old SO-101 task policy"
    )
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu", help="Training device; resolved by the official config")
    args = parser.parse_args()
    receipt = prepare(
        args.root,
        args.session_map,
        args.output,
        base=args.base,
        steps=args.steps,
        seed=args.seed,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(json.dumps({"episode_indices": receipt["episode_indices"], "trained": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
