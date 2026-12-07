"""Benchmark two early reads of current-A on the packaged recordings from the earlier RPC."""
import csv
import hashlib
import io
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from comparison import OUT, apply_tensors, load_base, setup, tensor_hash
from evaluate import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, make_att_2d_masks
from evaluate import observed_inputs, prepare_attention_masks_4d

HERE = Path(__file__).resolve().parent
NETWORK = HERE.parent
SIGNATURE = "1fce24be1bb2d0fbe0a0f7e3b0d3fb8b14c611c4d90095c096d39b57b15bce89"
INPUTS = {
    "7816e7b8-350": "591f77cf0dbe50827db103683d3b47465ff842952b02d8a5b9867c18bbfea578",
    "7816e7b8-450": "57a6c0bc91efe4d9adef674616d858f6e90d0944593424926a7cf6287ede722d",
    "9d6d8602-400": "5d76c0c627801ebf3f0038b9bff9466c90889cb219e564cfe787e44294aea44f",
    "9d6d8602-550": "f4ea36b0944ea08c994cb43794ff4b1cda4c71c95fa04a67dde124347e92e152",
}
PATHS = ("native_first_mode", "state_token_only")
clock = time.perf_counter_ns


def unpack(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        raw = {"task": [str(z["task"])]}
        for key in ("state", "tactile"):
            raw["observation." + key] = torch.from_numpy(z[key]).unsqueeze(0)
        for key in ("front", "wrist"):
            img = torch.from_numpy(z[key])
            assert img.shape == (480, 640, 3) and img.dtype == torch.uint8
            raw["observation.images." + key] = img.permute(2, 0, 1).contiguous().unsqueeze(0)
    return raw


class ModeReady(Exception):
    def __init__(self, logits):
        self.logits = logits


def stop_after_mode(module, args, output):
    raise ModeReady(output)


def early_mode(policy, batch, noise, path, mark):
    m = policy.model
    imgs, masks = policy._preprocess_images(batch)
    state = policy.prepare_state(batch)
    pref, pad, groups = m.embed_prefix(imgs, masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK])
    m.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, cache = m.paligemma_with_expert.forward(
        attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, groups)),
        position_ids=pad.cumsum(dim=1) - 1,
        past_key_values=None,
        inputs_embeds=[pref, None],
        use_cache=True,
    )
    mark("fresh_image_text_prefix")
    if path == "native_first_mode":
        # The unmodified denoise_step emits the mode before its action projection.
        try:
            with m.mode_head.register_forward_hook(stop_after_mode):
                m.denoise_step(state, pad, cache, noise, torch.ones(1, device=state.device), mode_output=[])
        except ModeReady as ready:
            logits = ready.logits
        else:
            raise AssertionError("native mode head did not run")
    elif path == "state_token_only":
        # Native suffix group 1 contains only state. Later action tokens are group 2:
        # state sees the fresh prefix and itself. Rebuild the one-row attention mask.
        if m.state_proj.weight.dtype == torch.float32:
            state = state.float()
        state_token = m.state_proj(state)[:, None, :]
        valid = torch.ones_like(pad[:, :1])
        attention = torch.cat((pad, valid), dim=1)[:, None, :]
        m.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"
        embs, _ = m.paligemma_with_expert.forward(
            attention_mask=prepare_attention_masks_4d(attention),
            position_ids=pad.sum(dim=1, keepdim=True),
            past_key_values=cache, inputs_embeds=[None, state_token],
            use_cache=False, adarms_cond=[None, None],
        )
        logits = m.mode_head(embs[1][:, 0].float())
    else:
        raise ValueError(path)
    mark("mode_expert_and_head")
    return logits.sigmoid()[0].float().cpu().numpy()


def check(pred, ref):
    assert pred.shape == ref.shape == (50,) and np.isfinite(pred).all()
    diff = float(abs(pred - ref).max())
    flips = int(((pred >= .5) != (ref >= .5)).sum())
    assert diff <= 5e-5 and flips == 0, (diff, flips)
    return diff, flips


@torch.inference_mode()
def run():
    assert "V100" in torch.cuda.get_device_name()
    torch.set_num_threads(1)
    top, _, _, pre = setup()
    policy = load_base(top.policy).eval()
    heads = load_file(OUT / "new_heads.safetensors")
    assert SIGNATURE == tensor_hash(heads) == json.loads((OUT / "new_train.json").read_text())["final_parameter_sha"]
    apply_tensors(policy, heads)
    noise = torch.randn(1, 50, top.policy.max_action_dim, generator=torch.Generator().manual_seed(417)).cuda()
    blobs, gold, outputs = {}, {}, {}
    frozen = np.load(NETWORK / "audit-V100-1890785.npz", allow_pickle=False)
    for name, sha in INPUTS.items():
        blob = (NETWORK / f"obs-V100-{name}.npz").read_bytes()
        assert hashlib.sha256(blob).hexdigest() == sha
        blobs[name] = blob
        b = observed_inputs(unpack(blob), pre)
        _, ref = policy.predict_action_and_mode_chunk(b, num_steps=10, noise=noise.clone())
        gold[name] = ref[0].float().cpu().numpy().copy()
        check(gold[name], frozen["mode_" + name.replace("-", "_")])
        outputs[name + "_full10"] = gold[name]
    frozen.close()

    def request(blob, path, stages=None):
        marks = []
        def mark(tag):
            if stages is not None:
                torch.cuda.synchronize()
                marks.append((tag, clock()))
        torch.cuda.synchronize()
        start = clock()
        raw = unpack(blob)
        mark("unpack_two_images")
        b = observed_inputs(raw, pre)
        mark("input_processors")
        probs = early_mode(policy, b, noise, path, mark)
        torch.cuda.synchronize()
        end = clock()
        if stages is not None:
            marks.append(("probabilities_on_cpu", end))
            previous = start
            for tag, now in marks:
                stages[tag] = (now - previous) / 1e6
                previous = now
        encoded = json.dumps({"p_hold": probs.tolist()}, allow_nan=False).encode()
        return probs, (end - start) / 1e6, (clock() - end) / 1e6, len(encoded)

    for path in PATHS:
        for name, blob in blobs.items():
            pred, *_ = request(blob, path)
            check(pred, gold[name])
    rows = []
    for rep in range(3):
        for name in (list(INPUTS) if rep % 2 == 0 else list(reversed(INPUTS))):
            for path in (PATHS if rep % 2 == 0 else PATHS[::-1]):
                pred, elapsed, encode, out_bytes = request(blobs[name], path)
                error, flips = check(pred, gold[name])
                rows.append(dict(path=path, repeat=rep, input=name, compute_ms=elapsed,
                                 json_encode_ms=encode, input_bytes=len(blobs[name]),
                                 response_bytes=out_bytes, max_abs=error, decision_flips=flips))
                outputs[f"{name}_{path}_{rep}"] = pred.copy()
    profiles = []
    for name in INPUTS:
        for path in PATHS:
            stages = {}
            pred, *_ = request(blobs[name], path, stages)
            check(pred, gold[name])
            profiles.append(dict(path=path, input=name, **stages))
    with (HERE / "requests.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    np.savez(HERE / "probabilities.npz", **outputs)
    summary = {}
    for path in PATHS:
        sub = [r for r in rows if r["path"] == path]
        times = np.array([r["compute_ms"] for r in sub])
        summary[path] = dict(n=len(times), within_200ms=int((times <= 200).sum()),
                             **dict(zip(("min_ms", "p50_ms", "p95_ms", "max_ms"), np.percentile(times, [0, 50, 95, 100]))),
                             max_abs=max(r["max_abs"] for r in sub), decisions_changed=sum(r["decision_flips"] for r in sub))
    result = dict(job=os.environ["SLURM_JOB_ID"], partition=os.environ["SLURM_JOB_PARTITION"],
                  host=socket.gethostname(), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  head_sha=SIGNATURE, inputs=INPUTS, seed=417, warmup_per_path=4,
                  timed_from="memory-resident NPZ payload", timed_to="50 float probabilities on CPU, CUDA synchronized",
                  history="current-force A", batch_size=1, summary=summary, separate_synchronized_stage_profiles=profiles)
    (HERE / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"]), flush=True)


if __name__ == "__main__":
    run()
