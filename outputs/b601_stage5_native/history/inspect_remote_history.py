"""Run via SSH stdin on a CPU with the archived B601 interpreter. Only reads originals."""

import contextlib
import hashlib
import inspect
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file


def file_hash(path):
    """Stream large shared checkpoint files without allocating a model-sized buffer."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_hash(value):
    """Hash tensor values in contiguous row-major order and their actual dtype."""
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def read_json(path):
    """Read a JSON file from the archived remote run."""
    return json.loads(path.read_text(encoding="utf-8"))


def inspect_run(arm):
    """Recreate the archived module roster on CPU and verify the saved parameter deltas."""
    project = Path.home() / "work/force-vla"
    runs = project / "runs"
    prior = runs / "pi0-b601-tactile-20261127-7a21"
    processors = prior / "training-v2/checkpoints/000016/pretrained_model"
    control = runs / "pi0-b601-release-sampling-20261201"
    temporal = runs / "pi0-b601-history-learning-20261201"
    concat = runs / "pi0-b601-history-concat-20261201"
    stage = runs / "b601-algorithm-stage3-arm"
    blind = runs / "pi0-b601-no-tactile-20261201"
    source = (prior if arm == "blind" else temporal) / "source/src"
    sys.path[:0] = [
        str(source),
        str(control),
        str(blind if arm == "blind" else stage),
        str(concat),
        str(temporal),
    ]

    from comparison import BASE, SEED, load_base, tensor_hash as signature

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.teacher_pilot import TeacherPilotDataset
    from lerobot.optim.factory import make_optimizer_and_scheduler
    from lerobot.optim.optimizers import AdamWConfig
    from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
    from lerobot.policies.pi0.modeling_pi0 import PI0Policy
    from lerobot.policies.pi0.processor_pi0 import make_pi0_pre_post_processors
    from lerobot.scripts.lerobot_train import _preprocess_dataset_batch

    assert not torch.cuda.is_available()
    cfg = PreTrainedConfig.from_pretrained(processors, cli_overrides=["--device=cpu"])
    torch.set_num_threads(1)
    source_files = [
        Path(inspect.getfile(cls))
        for cls in (
            TeacherPilotDataset,
            PI0Policy,
            make_pi0_pre_post_processors,
            make_optimizer_and_scheduler,
            AdamWConfig,
            CosineDecayWithWarmupSchedulerConfig,
            _preprocess_dataset_batch,
            load_base,
        )
    ]
    source_files += [
        processors / "config.json",
        BASE / "config.json",
        processors / "policy_preprocessor.json",
        processors / "policy_postprocessor.json",
        project / "code/examples/force_teacher/teacher_pilot_index.json",
    ]
    if arm == "blind":
        from no_tactile import INITIAL_SHA, load_no_tactile

        policy = load_no_tactile(cfg)
        receipt = read_json(blind / "training.json")
        learned = receipt["parameters"]
        final = load_file(blind / "no_tactile_heads.safetensors")
        assert signature(final) == receipt["head_signature"]
        initial_head_signature = signature({n: p for n, p in policy.named_parameters() if p.requires_grad})
        assert initial_head_signature == INITIAL_SHA
        saved = torch.load(blind / "progress.pt", map_location="cpu", weights_only=True)
        state = saved["optimizer"]
        groups = state["param_groups"]
        names = [n for n, _ in policy.named_parameters()]
        # Historical factory passes policy.parameters() in registration order to AdamW.
        assert len(groups) == 1 and groups[0]["params"] == list(range(len(names)))
        moments = {names[i]: int(values["step"].item()) for i, values in state["state"].items()}
        assert set(moments) == set(learned) and set(moments.values()) == {512}
        assert signature(saved["weights"]) == signature(final)
        assert len(saved["records"]) == 512
        group_names = set(names)
        optimizer = {key: val for key, val in groups[0].items() if key != "params"}
        scheduler = saved["scheduler"]
        source_files += [
            blind / f
            for f in (
                "train_no_tactile.py",
                "no_tactile.py",
                "run.sbatch",
                "training.json",
                "no_tactile_heads.safetensors",
                "progress.pt",
                "no_tactile_training.csv",
                "run-1890302.log",
            )
        ]
        source_files += [
            control / f for f in ("sampling.csv", "new_training.csv", "protocol.json", "make_schedule.py")
        ]
    else:
        from concat_model import ConcatStateProjection, PooledHistoryReadout
        from history_tools import INIT_ENCODER

        from lerobot.policies.pi0.tactile_history import NativeForceHistoryEncoder

        directory = stage / "all_history_rel"
        receipt = read_json(directory / "receipt.json")
        learned = receipt["trained_parameters"]
        policy = load_base(cfg)
        initial_head_signature = signature({n: p for n, p in policy.named_parameters() if p.requires_grad})
        assert initial_head_signature == receipt["initial_heads_sha256"]
        # CPU reconstruction of open_model / open_concat_model: transplant exactly the
        # stored B encoder tensor values and reuse the original shared projection parameter.
        init = load_file(INIT_ENCODER)
        encoder = NativeForceHistoryEncoder(
            init["mean"], init["denominator"], 0.0, policy.model.state_proj.out_features
        )
        encoder.load_state_dict(init)
        b_weights = load_file(concat / "b_heads.safetensors")
        for name, param in encoder.named_parameters():
            with torch.no_grad():
                param.copy_(b_weights["history_encoder." + name])
        encoder.projection = PooledHistoryReadout(encoder.projection)
        policy.model.state_proj = ConcatStateProjection(policy.model.state_proj, encoder.projection)
        policy.history_encoder = encoder.requires_grad_(False)
        assert signature(dict(encoder.named_parameters())) == receipt["history_encoder_sha"]
        block = policy.model.paligemma_with_expert.gemma_expert.model
        for layer in block.layers[-2:]:
            layer.requires_grad_(True)
        block.norm.requires_grad_(True)
        final = load_file(directory / "weights.safetensors")
        assert signature(final) == receipt["weights_sha256"]
        final.update(
            {
                "history_encoder." + n: v
                for n, v in load_file(directory / "history_encoder.safetensors").items()
            }
        )
        group_names = {n for n, p in policy.named_parameters() if p.requires_grad}
        moments = {}
        opt = torch.optim.AdamW(
            [p for p in policy.parameters() if p.requires_grad],
            lr=receipt["lr"],
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )
        optimizer = {k: v for k, v in opt.param_groups[0].items() if k != "params"}
        scheduler = None
        source_files += [
            stage / f
            for f in (
                "train_b601_arm_plan.py",
                "arm_plan_encoding.py",
                "run_b601_arm_history.sbatch",
                "arm-history-1891349.log",
                "selection.json",
                "origins.json",
            )
        ]
        source_files += [
            directory / f
            for f in (
                "weights.safetensors",
                "history_encoder.safetensors",
                "draws.csv",
                "training.csv",
                "receipt.json",
            )
        ]
        source_files += [
            concat / "concat_model.py",
            concat / "b_heads.safetensors",
            temporal / "history_tools.py",
            Path(inspect.getfile(NativeForceHistoryEncoder)),
            INIT_ENCODER,
        ]

    rows = []
    for name, param in policy.named_parameters():
        assert param.requires_grad == (name in learned)
        item = {
            "name": name,
            "shape": list(param.shape),
            "numel": param.numel(),
            "requires_grad": param.requires_grad,
            "optimizer_group": (0 if name in group_names else None),
            "moment_step": moments.get(name),
        }
        if name in final:
            initial = param.detach()
            end = final[name]
            assert end.dtype == initial.dtype and end.shape == initial.shape
            item["initial_sha256"] = tensor_hash(initial)
            if name.startswith("history_encoder."):
                # The stage-three script writes this file before entering fit().
                item["archived_setup_sha256"] = tensor_hash(end)
                assert item["archived_setup_sha256"] == item["initial_sha256"]
            else:
                item.update(
                    final_sha256=tensor_hash(end),
                    changed_elements=int(torch.count_nonzero(end != initial)),
                    max_abs_change=float((end - initial).abs().max()),
                )
        rows.append(item)
    return {
        "experiment": arm,
        "method": "read-only CPU reconstruction from actual archived runtime",
        "torch": str(torch.__version__),
        "package_source": str(source),
        "replay_device": "cpu",
        "base_model_path": str(BASE / "model.safetensors"),
        "initialization_seed": SEED,
        "initial_head_signature": initial_head_signature,
        "base_model_sha256": file_hash(BASE / "model.safetensors") if arm == "blind" else None,
        "inherited_policy_config": read_json(processors / "config.json"),
        "optimizer_group": optimizer,
        "optimizer_evidence": "saved progress.pt"
        if arm == "blind"
        else "source replay with recorded parameter roster",
        "scheduler_final_state": scheduler,
        "parameters": rows,
        "files_sha256": {str(p.relative_to(project)): file_hash(p) for p in sorted(set(source_files))},
    }


if __name__ == "__main__":
    if sys.argv[1:] not in (["blind"], ["history"]):
        raise SystemExit("usage: inspect_remote_history.py blind|history")
    with contextlib.redirect_stdout(sys.stderr):
        report = inspect_run(sys.argv[1])
    print(json.dumps(report, ensure_ascii=True, allow_nan=False))
