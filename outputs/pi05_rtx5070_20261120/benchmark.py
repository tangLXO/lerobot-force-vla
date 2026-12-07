"""Compare CPU and synchronized CUDA replay at the first in-memory Owner publication."""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

CPU = Path(__file__).resolve().parent.parent / "pi05_offline_bottle_20261120"
sys.path.insert(0, str(CPU))
import replay as base
import numpy as np
import torch


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def place_policy(policy, profile):
    if profile == "cpu":
        return {}
    assert torch.cuda.is_available() and "RTX 5070" in torch.cuda.get_device_name()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    stack = policy.model.paligemma_with_expert
    # These two output heads are never invoked by the continuous-action path.
    # Keep them loaded, on the host, while moving every active module to cuda:0.
    owners = (stack.paligemma, stack.gemma_expert)
    heads = [m.lm_head for m in owners]
    for m in owners:
        del m.lm_head
    if profile == "cuda-bf16":
        stack.to_bfloat16_for_selected_params("bfloat16")
    policy.to("cuda:0")
    for m, head in zip(owners, heads, strict=True):
        m.lm_head = head
    # PI05 locates images via the first parameter. Active modules must precede the parked heads.
    assert next(policy.parameters()).is_cuda, next(iter(policy.named_parameters()))[0]
    host = [k for k, p in policy.named_parameters() if p.device.type != "cuda"]
    assert set(host) == {"model.paligemma_with_expert.paligemma.lm_head.weight",
                         "model.paligemma_with_expert.gemma_expert.lm_head.weight"}
    policy.config.device = "cuda"
    dtypes = Counter()
    for p in policy.parameters():
        if p.is_cuda:
            dtypes[str(p.dtype)] += p.numel()
    torch.cuda.synchronize()
    return dict(device=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                sm=torch.cuda.get_device_capability(), cuda_parameter_elements=dtypes,
                unused_heads_on_cpu=host, matmul_precision=torch.get_float32_matmul_precision(),
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)


class ReceiptMailbox(base.ArmMailbox):
    def put(self, intent):
        accepted = super().put(intent)
        self.published_ns = time.perf_counter_ns()
        return accepted


def run(profile, out):
    out.mkdir(parents=True, exist_ok=True)
    if list(out.glob("*.npy")) or (out/"receipt.json").exists():
        raise FileExistsError(out)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    cpu = base.read(CPU/"receipt.json")
    refs = {f["frame"]: f for f in cpu["frames"]}
    assert cpu["complete"] and tuple(refs) == base.ANCHORS
    manifest = base.read(next((base.RECORDING/"meta/teacher_episodes").glob("*.json")))
    assert cpu["episode_uid"] == manifest["episode_uid"]
    ttl = manifest["provenance"]["communication_policy"]["command_ttl_ms"]
    assert ttl == cpu["recorded_ttl_ms"] == 200
    policy, checkpoint = base.load_policy()
    assert checkpoint == cpu["checkpoint"]
    assert base.digest(base.ROOT/"src/lerobot/policies/pi05/modeling_pi05.py") == cpu["model_source_sha256"]
    assert policy.config.num_inference_steps == cpu["inference_steps"] and base.SEED == cpu["seed_per_anchor"]
    gpu = profile.startswith("cuda")
    device = torch.device("cuda:0" if gpu else "cpu")
    print("Moving model", profile, flush=True)
    environment = place_policy(policy, profile)
    pre, post, mapping = base.processors(policy.config, [j + ".pos" for j in manifest["joint_names"]])
    assert mapping == cpu["mapping"] and base.VIEWS == cpu["view_map"]
    frame_file = base.RECORDING / manifest["files"]["frames"]["path"]
    assert base.digest(frame_file) == cpu["source_frames_sha256"]
    with frame_file.open(encoding="utf8") as stream:
        evidence = {i: json.loads(line) for i,line in enumerate(stream) if i in refs}
    ds = base.LeRobotDataset(manifest["config"]["repo_id"], root=base.RECORDING, episodes=[0], video_backend="pyav")
    inputs = {}
    for ix, ref in refs.items():
        sample = ds[ix]
        assert int(sample["frame_index"]) == ix and sample["task"] == ref["task"] and int(sample["episode_index"]) == 0
        assert sample[base.OBS_STATE].tolist() == ref["state_deg"]
        assert {k: tensor_hash(sample[k]) for k in base.VIEWS} == ref["image_rgb01_float32_sha256"]
        inputs[ix] = {dest: sample[src] for src, dest in base.VIEWS.items()}
        inputs[ix].update({base.OBS_STATE: sample[base.OBS_STATE], "task": sample["task"]})
    mbox = ReceiptMailbox()
    runtime = SimpleNamespace(config=SimpleNamespace(command_ttl_ms=ttl), post_arm_intent=mbox.put)
    bridge = base.OwnerPolicyBridge(base.OwnerService(runtime), {}, None, checkpoint=f"{base.MODEL}@{base.REV}")
    assert list(bridge.action_features) == mapping["joint_names"]
    report = dict(profile=profile, torch=torch.__version__, checkpoint=checkpoint, mapping=mapping,
                  cpu_reference_sha256=base.digest(CPU/"receipt.json"), episode_uid=cpu["episode_uid"],
                  ttl_ms=ttl, seed=base.SEED, noise_origin="original torch.normal FP32 on CPU after manual_seed",
                  inference_steps=policy.config.num_inference_steps, environment=environment, hardware_commands=0,
                  force_mode_object=cpu["learned_semantic_fields"], measurements=[], representative={})
    schedule = [("cpu_check", 0, ix) for ix in refs]
    if gpu:
        schedule = [("cold" if k == 0 else "warmup", 0, ix) for k, ix in enumerate(refs)]
        indexes = list(refs)
        for repeat in range(5):
            offset = repeat % len(indexes)
            schedule.extend(("warm", repeat+1, ix) for ix in indexes[offset:]+indexes[:offset])
    print("Ready", profile, environment, flush=True)
    for stage, repeat, ix in schedule:
        ref = refs[ix]
        if gpu:
            torch.cuda.synchronize()
        mbox.invalidate(evidence[ix]["epoch"])
        anchor = time.perf_counter_ns()
        batch = pre(inputs[ix])
        torch.manual_seed(base.SEED)
        cpu_noise = policy.model.sample_noise((1,policy.config.chunk_size,policy.config.max_action_dim), torch.device("cpu"))
        noise = cpu_noise.to(device)
        if gpu:
            torch.cuda.synchronize()
        before = time.perf_counter_ns()
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if profile == "cuda-bf16" else nullcontext()
        with torch.inference_mode(), amp:
            raw = policy.predict_action_chunk(batch, noise=noise)
        if gpu:
            torch.cuda.synchronize()
        done = time.perf_counter_ns()
        assert raw.device == device and raw.shape == (1,50,32) and torch.isfinite(raw).all()
        mapped = post(raw[:,:,:7]).squeeze(0)
        assert mapped.device.type == "cpu" and mapped.shape == (50,7) and torch.isfinite(mapped).all()
        timed = base.TimedAction(timestamp=time.time(), timestep=ix, action=mapped[0],
                                 metadata={"source_capture_ns":anchor,"owner_epoch":evidence[ix]["epoch"],
                                           "recorded_decision_anchor_ns":evidence[ix]["decision_anchor_ns"],
                                           "observation_id":ix,"action_step":0})
        bridge.consume(timed)
        intent = mbox.latest()
        meta = json.loads(intent.metadata_json)
        assert intent.captured_ns == anchor and meta["source"] == "policy" and intent.ttl_ns == ttl * 1_000_000
        assert dict(intent.goals) == dict(zip(mapping["joint_names"], mapped[0].tolist(), strict=True))
        assert anchor <= meta["client_consume_ns"] <= mbox.published_ns
        mailbox_ms = (mbox.published_ns-anchor)/1e6
        result = dict(frame=ix, stage=stage, repeat=repeat, source_ns=anchor, forward_ms=(done-before)/1e6,
                      pre_and_noise_ms=(before-anchor)/1e6, post_to_mailbox_ms=(mbox.published_ns-done)/1e6,
                      bridge_ms=(meta["client_consume_ns"]-anchor)/1e6, published_ns=mbox.published_ns,
                      mailbox_ms=mailbox_ms, within_ttl=mailbox_ms<=ttl, first_goals=dict(intent.goals),
                      raw_tensor_sha256=tensor_hash(raw), degrees_tensor_sha256=tensor_hash(mapped),
                      cpu_noise_sha256=tensor_hash(cpu_noise))
        tokens = batch[base.OBS_LANGUAGE_TOKENS][batch[base.OBS_LANGUAGE_ATTENTION_MASK].bool()]
        assert tokens.tolist() == ref["model_input_ids"] and batch[base.OBS_STATE].flatten().tolist() == ref["normalized_state"]
        assert all(batch[k].device == device for k in [*base.VIEWS.values(),base.OBS_LANGUAGE_TOKENS])
        if (stage == "cpu_check" or stage == "warm" and repeat == 1):
            block = raw.detach().float().cpu().numpy()
            deg = mapped.numpy()
            for suffix,array in [("raw", block),("degrees", deg)]:
                np.save(out / f"frame_{ix:04d}_{suffix}.npy", array, allow_pickle=False)
            cpu_raw = np.load(CPU/ref["raw"]["file"])
            cpu_deg = np.load(CPU/ref["degrees"]["file"])
            if not gpu:
                np.testing.assert_array_equal(block, cpu_raw)
                np.testing.assert_array_equal(deg, cpu_deg)
            report["representative"][ix] = dict(raw_max_abs_diff=float(np.max(np.abs(block-cpu_raw))),
                raw_mean_abs_diff=float(np.mean(np.abs(block-cpu_raw))),
                first_six_max_abs_diff_deg=float(np.abs(deg[0,:6]-cpu_deg[0,:6]).max()),
                first_six_diff_deg=(deg[0,:6]-cpu_deg[0,:6]).tolist(),
                first_gripper_diff_deg=float(deg[0,6]-cpu_deg[0,6]), first_command=dict(intent.goals))
        report["measurements"].append(result)
        if gpu:
            report["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
        report["complete"] = len(report["measurements"]) == len(schedule)
        tmp = out/"receipt.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        os.replace(tmp,out/"receipt.json")
        print(stage,repeat,ix,"mailbox_ms",round(mailbox_ms,2),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("profile",choices=["cpu","cuda-fp32","cuda-bf16"])
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    run(a.profile, a.out)
