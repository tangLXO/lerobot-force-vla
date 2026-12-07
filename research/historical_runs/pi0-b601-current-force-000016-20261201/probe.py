"""Offline first-action paired probe for the B601 step-16 pilot."""
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.collate import lerobot_collate_fn
from tail_probe import check_tail

PROJECT = Path.home() / "work/force-vla"
PILOT = PROJECT / "runs/pi0-b601-tactile-20261127-7a21"
CKPT = PILOT / "training-v2/checkpoints/000016/pretrained_model"
OUT = Path(__file__).resolve().parent
EPISODE = "0ac3c9de-f15f-4f0c-8520-23629c73c002"
TACTILE = "observation.tactile"
CAMERAS = {"observation.images.front": "observation.images.base_0_rgb",
           "observation.images.wrist": "observation.images.left_wrist_0_rgb"}


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def fingerprint(v):
    if torch.is_tensor(v):
        t = v.detach().cpu().contiguous()
        return [str(t.dtype), list(t.shape), hashlib.sha256(t.numpy().tobytes()).hexdigest()]
    return v


def dump(report):
    path = OUT / "measurements.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def indexed(rows, key):
    return {row[key]: row for row in (json.loads(line) for line in rows.read_text().splitlines())}


@torch.inference_mode()
def main():
    source = Path(inspect.getfile(PI0Policy))
    assert source.resolve().is_relative_to((PILOT / "source").resolve())
    cfg = PreTrainedConfig.from_pretrained(CKPT, cli_overrides=["--device=cuda"])
    assert cfg.b601_tactile_mode and cfg.dtype == "float32" and cfg.chunk_size == 50 and cfg.num_inference_steps == 10
    held = json.loads((CKPT / "train_config.json").read_text())["dataset"]["held_out_run_uids"]
    index = PROJECT / "code/examples/force_teacher/teacher_pilot_index.json"
    entry = next(e for e in json.loads(index.read_text(encoding="utf-8-sig"))["episodes"] if e["episode_uid"] == EPISODE)
    dc = DatasetConfig("local/b601_demos", root=str(PROJECT / "data/b601_demos"),
                       teacher_pilot_index=str(index), held_out_run_uids=held, video_backend="pyav",
                       use_imagenet_stats=False)
    train, val = make_train_eval_datasets(TrainPipelineConfig(policy=cfg, dataset=dc, rename_map=CAMERAS, num_workers=0))
    part = train.run_uids.index(entry["run_uid"])
    offset = train.ends[part - 1] if part else 0
    ds = train.parts[part]
    assert len(ds) == 1392 and (len(train), len(val)) == (11450, 2667)
    axes = ds.meta.features["action"]["names"]
    assert axes.index("gripper.pos") == 6
    force_log = ds.root / "teacher" / EPISODE
    frame_log = force_log / "frames.jsonl"
    control_log = force_log / "control.jsonl"
    fr = indexed(frame_log, "frame_index")
    ctrl = indexed(control_log, "tick_id")
    samples = {}
    for f in [619, 921, 922, 1390, 1391]:
        samples[f] = lerobot_collate_fn([train[offset + f]])
        assert int(samples[f]["frame_index"].item()) == f
    torch.manual_seed(417)
    policy = PI0Policy.from_pretrained(CKPT, config=cfg, local_files_only=True).eval().requires_grad_(False)
    pre, post = make_pre_post_processors(cfg, pretrained_path=CKPT)
    noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=torch.Generator().manual_seed(417)).cuda()
    preproc = lambda sample: _preprocess_dataset_batch(dict(sample), list(CAMERAS), CAMERAS, pre)
    inputs = [*CAMERAS, "task", "observation.state", TACTILE]
    report = dict(job=os.environ["SLURM_JOB_ID"], node=os.uname().nodename, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, model_file=str(source), source_sha256=sha(source),
                  checkpoint=str(CKPT), checkpoint_config_sha256=sha(CKPT / "config.json"),
                  checkpoint_index_sha256=sha(CKPT / "model.safetensors.index.json"),
                  root=str(ds.root), episode_uid=EPISODE, run_uid=entry["run_uid"], split="train",
                  train_frames=len(train), held_out_frames=len(val), source_hashes={p.name: sha(p) for p in
                  (index, frame_log, control_log, ds.root / "data/chunk-000/file-000.parquet")},
                  task=entry["task"], axes=axes, seed=417, noise=fingerprint(noise), steps=cfg.num_inference_steps,
                  chunk=cfg.chunk_size, comparisons={}, labels={})
    assert report["source_sha256"] == "20898e0ed77ae66b9174d47a6e4380a66cc13b7793b23c5a43bd8fb7af1357e9"
    assert report["source_hashes"]["control.jsonl"] == entry["control_sha256"] and report["source_hashes"]["frames.jsonl"] == entry["frames_sha256"]
    archive = {}

    def evaluate(frame, variant, raw):
        batch = preproc(raw)
        projected = []
        def capture(module, args):
            projected.append(args[0].detach().clone())
        h = policy.model.state_proj.register_forward_pre_hook(capture)
        try:
            a, m = policy.predict_action_and_mode_chunk(batch, num_steps=cfg.num_inference_steps, noise=noise.clone())
        finally:
            h.remove()
        q = post(a).detach().cpu()
        m = m.detach().cpu()
        assert q.shape == (1, 50, 7) and m.shape == (1, 50) and torch.isfinite(q).all() and torch.isfinite(m).all()
        for token in projected:
            assert torch.equal(token[:, :7], batch["observation.state"]) and torch.equal(token[:, 7:9], batch[TACTILE])
            assert torch.count_nonzero(token[:, 9:]) == 0
        assert len(projected) == cfg.num_inference_steps and raw["task"] == [entry["task"]]
        actual = batch[TACTILE].cpu()
        stats = train.meta.stats[TACTILE]
        expected = (raw[TACTILE] - torch.as_tensor(stats["mean"]).float()) / (torch.as_tensor(stats["std"]).float() + 1e-8)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        archive[f"frame_{frame}_{variant}_actions_deg"] = q[0].numpy()
        archive[f"frame_{frame}_{variant}_hold_prob"] = m[0].numpy()
        return q, m, dict(raw={k:fingerprint(v) for k,v in raw.items()},
                          processed={k:fingerprint(v) for k,v in batch.items()},
                          force_N=raw[TACTILE][0].tolist(), normalized_force=actual[0].tolist(),
                          projection_input=projected[0][0].tolist(), projection_calls=len(projected),
                          first_gripper_deg=q[0,0,6].item(), first_hold_probability=m[0,0].item())

    for f, donor in ((619, 922), (922, 619)):
        raw = {k:samples[f][k] for k in inputs}
        switched = {**raw, TACTILE:samples[donor][TACTILE].clone()}
        q, m, a = evaluate(f, "original", raw)
        qr, mr, repeat = evaluate(f, "repeat", raw)
        same = torch.equal(q,qr) and torch.equal(m,mr) and a == repeat
        row = dict(baseline=a, repeat=repeat, repeat_exact=same, max_repeat_action_deg=(qr-q).abs().max().item(),
                   max_repeat_hold=(mr-m).abs().max().item(), donor_frame=donor)
        report["comparisons"][str(f)] = row
        if same:
            qs, ms, swapped = evaluate(f, "swapped", switched)
            qsr, msr, sr = evaluate(f, "swapped_repeat", switched)
            row.update(swapped=swapped, swapped_repeat_exact=(torch.equal(qs,qsr) and torch.equal(ms,msr) and sr == swapped),
                       changed_raw=[k for k in a["raw"] if a["raw"][k]!=swapped["raw"][k]],
                       changed_processed=[k for k in a["processed"] if a["processed"][k]!=swapped["processed"][k]],
                       changed_projection_indices=[i for i,(x,y) in enumerate(zip(a["projection_input"],swapped["projection_input"],strict=True)) if x!=y],
                       first_gripper_delta_deg=qs[0,0,6].item()-q[0,0,6].item(),
                       first_hold_delta=ms[0,0].item()-m[0,0].item())
        dump(report)

    for f in [619, 921, 922, 1390, 1391]:
        s = samples[f]
        b = preproc(s)
        recorded = fr[f]
        ctl = ctrl[recorded["control_tick_id"]]
        submitted = torch.tensor([ctl["submitted_action"][axis] for axis in axes], dtype=torch.float32)
        torch.testing.assert_close(s["action"][0,0],submitted,rtol=0,atol=0)
        assert recorded["decision_anchor_ns"] == ctl["decision_anchor_ns"]
        assert torch.equal(s["action_is_pad"].cpu(), b["action_is_pad"].cpu())
        assert torch.equal(s["gripper_hold"].cpu(), b["gripper_hold"].cpu())
        future = [min(f+i,len(ds)-1) for i in range(cfg.chunk_size)]
        reference_action = torch.tensor([fr[j]["action_deg"] for j in future], dtype=torch.float32)
        reference_hold = [ctrl[fr[j]["control_tick_id"]]["phase_after"] == "FORCE_TRACK" for j in future]
        assert torch.equal(reference_action, s["action"][0]) and reference_hold == s["gripper_hold"][0].tolist()
        assert (torch.arange(cfg.chunk_size)+f >= len(ds)).tolist() == s["action_is_pad"][0].tolist()
        report["labels"][str(f)] = dict(tick=ctl["tick_id"], decision_anchor_ns=ctl["decision_anchor_ns"],
            q_prev_deg=ctl["q_prev_sent_deg"], q_submitted_deg=ctl["q_sent_deg"],
            delta_deg=ctl["q_sent_deg"]-ctl["q_prev_sent_deg"], force_mean_N=ctl["force_mean_N"],
            mode_before=ctl["phase_before"], mode_after=ctl["phase_after"], source=ctl["gripper_action_source"],
            transition=ctl["transition"], feedback_stage=ctl["feedback_stage"], action_valid=ctl["action_label_valid"],
            local_teacher_label_valid=ctl["label_valid"], hold_chunk=s["gripper_hold"][0].tolist(),
            pad_chunk=s["action_is_pad"][0].tolist(), raw_gripper_deg=s["action"][0,0,6].item(),
            normalized_gripper=b["action"][0,0,6].item(), all_chunk_values_verified=True)
    np.savez_compressed(OUT/"chunks.npz", **archive)
    dump(report)
    report["tail"] = check_tail(policy, preproc(samples[1391]))
    dump(report)
    print("Probe complete", flush=True)


if __name__ == "__main__":
    main()
