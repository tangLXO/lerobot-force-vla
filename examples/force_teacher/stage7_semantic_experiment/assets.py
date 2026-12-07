"""Extract the frozen language and visual features used by the B601 stage-seven heads."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from b601_semantic_sentences import context_curriculum, make_sentences, program
from safetensors import safe_open
from torch.nn import functional

from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d
from lerobot.policies.pi0.grounded_task import ObservedTaskHead

TOP = Path(__file__).resolve().parents[3]
OUT = TOP / "outputs/b601_algorithm_stage7/semantics"
STAGE4 = TOP / "outputs/b601_system_stage4/semantics"
RUNS = Path.home() / "work/force-vla/runs"
OLD = RUNS / "b601-intent-heads-20261201"
ANN = RUNS / "pi0-b601-history-learning-20261201/annotations.csv"
MODEL = TOP / "outputs/b601_stage6/training/extend/checkpoints/001000/pretrained_model"
INDEX = TOP / "outputs/model_development_20261126/teacher_pilot_index.json"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def programs():
    train = read_json(STAGE4 / "expanded_curriculum.json")
    _, original = make_sentences([])
    _, fresh = context_curriculum()
    extra = []
    for obj, name in enumerate(("red cap bottle", "small plush toy")):
        role = ["absent", "absent"]
        role[obj] = "transfer"
        for force in (2, 3, 4, 5, 6, 3.5, 4.75):
            extra.append(
                program(
                    f"For this transfer, grip the {name} at {force} N and release after setting it down.",
                    role,
                    [obj],
                    group="stage7_single",
                )
            )
        cancel = ["absent", "absent"]
        cancel[obj] = "cancel"
        extra.append(program(f"Cancel the {name}'s 5 N grasp now.", cancel, [obj], group="stage7_cancel"))
    return train, original + fresh + extra


def pack_text(out, device):
    from accelerate import init_empty_weights
    from transformers import CONFIG_MAPPING, AutoTokenizer

    from lerobot.policies.pi_gemma import PiGemmaModel

    train, dev = programs()
    old_prompts = read_csv(OLD / "sentences.csv")
    sentences = list(dict.fromkeys([p["text"] for p in train + dev] + [p["task"] for p in old_prompts]))
    tokenizer = AutoTokenizer.from_pretrained(MODEL / "tokenizer", local_files_only=True)
    config = CONFIG_MAPPING["paligemma"]().text_config
    config.use_adarms, config.adarms_cond_dim = False, None
    config._attn_implementation = "eager"
    with init_empty_weights(include_buffers=False):
        language = PiGemmaModel(config)
    prefix = "model.paligemma_with_expert.paligemma.model.language_model."
    ckpt = MODEL / "model.safetensors"
    with safe_open(str(ckpt), framework="pt", device="cpu") as checkpoint:
        # safe_open exposes keys(), not a Python mapping iterator.
        keys = checkpoint.keys()
        state = {k[len(prefix) :]: checkpoint.get_tensor(k).to(device) for k in keys if k.startswith(prefix)}
    language.load_state_dict(state, assign=True, strict=True)
    del state
    language.to(device).eval().requires_grad_(False)
    indexed = torch.arange(0, 4096, 16, device=device)
    cached = torch.load(OLD / "text_features.pt", weights_only=True, map_location="cpu")
    vectors, masks = [], []
    with torch.inference_mode():
        for start in range(0, len(sentences), 12):
            batch = [s.rstrip("\n") + "\n" for s in sentences[start : start + 12]]
            encoded = tokenizer(
                batch, max_length=48, padding="max_length", truncation=True, return_tensors="pt"
            )
            tokens = encoded.input_ids.to(device)
            mask = encoded.attention_mask.to(device).bool()
            emb = language.get_input_embeddings()(tokens)
            contextual = language(
                inputs_embeds=emb,
                attention_mask=prepare_attention_masks_4d(make_att_2d_masks(mask, torch.zeros_like(mask))),
                position_ids=mask.long().cumsum(1) - 1,
                use_cache=False,
            ).last_hidden_state
            hidden = torch.cat([functional.layer_norm(x.float(), (2048,)) for x in (emb, contextual)], -1)
            vectors.append(hidden.index_select(2, indexed).half().cpu())
            masks.append(mask.cpu())
    features, mask = torch.cat(vectors), torch.cat(masks)
    old_idx = [sentences.index(row["task"]) for row in old_prompts]
    common_mask = mask[old_idx]
    if not torch.equal(common_mask, cached["masks"]):
        raise ValueError("Current tokenizer disagrees with archived unmasked language features")
    previous = cached["tokens"][:, :, ::16][common_mask]
    current = features[old_idx][common_mask].float()
    comparisons = {}
    for label, selection in (("input", slice(0, 128)), ("context", slice(128, 256))):
        a, b = previous[:, selection], current[:, selection]
        comparisons[label] = {
            "mean_cosine": float(functional.cosine_similarity(a, b, dim=1).mean()),
            "max_abs": float((a - b).abs().max()),
        }
    torch.save({"tokens": features, "mask": mask, "sentences": sentences}, out / "unmasked_tokens.pt")
    save_json(
        out / "text_features.json",
        {
            "model": str(ckpt),
            "model_sha256": sha(ckpt),
            "tokenizer_sha256": sha(MODEL / "tokenizer/tokenizer.json"),
            "device": str(device),
            "train_texts": len(train),
            "development_rows": len(dev),
            "unique_texts": len(sentences),
            "token_features": "every 16th dimension of [normalized unmasked input embedding, normalized frozen bidirectional text hidden]",
            "historical_text_rows_matched": len(old_prompts),
            "historical_source": str(OLD / "text_features.pt"),
            "historical_comparison": comparisons,
        },
    )


def pack_visual(out):
    import av
    import cv2
    from safetensors.torch import load_file

    annotations = {v["run_uid"]: v for v in read_csv(ANN)}
    rows = read_csv(STAGE4 / "real_sources.csv")
    old = torch.load(STAGE4 / "observations.pt", map_location="cpu", weights_only=True)["images"]
    observed = ObservedTaskHead().eval()
    observed.load_state_dict(load_file(STAGE4 / "observed.safetensors"))
    visual, object_prob, receipt = {}, {}, []
    for e in read_json(INDEX)["episodes"]:
        uid, views = e["run_uid"], []
        for camera in ("front", "wrist"):
            files = e["videos"][camera]
            if len(files) != 1:
                raise ValueError("Frozen pilot has one contiguous video per view")
            with av.open(str(TOP / e["root"] / files[0])) as reader:
                reader.streams.video[0].thread_type = "AUTO"
                frames = []
                for frame in reader.decode(video=0):
                    rgb = frame.to_ndarray(format="rgb24")
                    if rgb.shape != (480, 640, 3):
                        raise ValueError("Expected 40 by 40 pixels per frozen pooling cell")
                    reduced = (
                        cv2.resize(rgb.astype(np.float32), (16, 12), interpolation=cv2.INTER_AREA) / 255.0
                    )
                    frames.append(reduced.transpose(2, 0, 1).reshape(-1))
            if len(frames) != int(annotations[uid]["frames"]):
                raise ValueError("Decoded video length does not match the source frame index")
            views.append(np.stack(frames))
        grids = torch.from_numpy(np.concatenate(views, axis=1))
        indices = [i for i, s in enumerate(rows) if s["run_uid"] == uid]
        selected = [int(rows[i]["frame_index"]) for i in indices]
        difference = float((grids[selected] - old[indices]).abs().max())
        if difference > 2e-4:
            raise ValueError(f"Frozen image-grid identity failed for {uid}: {difference}")
        with torch.inference_mode():
            visual[uid] = observed.image((grids - observed.image_mean) / observed.image_std)
            object_prob[uid] = observed.object_head(visual[uid]).softmax(-1)
        receipt.append(
            {
                "run_uid": uid,
                "frames": len(grids),
                "sparse_frames_checked": len(indices),
                "max_grid_error": difference,
            }
        )
        print("decoded", uid, len(grids), flush=True)
    torch.save({"visual": visual, "object_prob": object_prob}, out / "visual.pt")
    save_json(
        out / "visual_features.json",
        {"frozen_observed_sha256": sha(STAGE4 / "observed.safetensors"), "source_frames": receipt},
    )
