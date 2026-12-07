"""Use frozen stage-four projections for L2 and the original unmasked text features for frozen L1."""

import json
import time

import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from stage8_binding_cases import BASE, ROOT, S4, S7, digest, dump
from torch.nn import functional

from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d
from lerobot.policies.pi0.grounded_task import LocalLanguageTaskHead
from lerobot.policies.pi0.stage8_binding import masked_sentence, quantities


def load_frozen_text(device):
    from accelerate import init_empty_weights
    from transformers import CONFIG_MAPPING, AutoTokenizer

    from lerobot.policies.pi_gemma import PiGemmaModel

    tokenizer = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    config = CONFIG_MAPPING["paligemma"]().text_config
    config.use_adarms, config.adarms_cond_dim = False, None
    config._attn_implementation = "eager"
    with init_empty_weights(include_buffers=False):
        model = PiGemmaModel(config)
    prefix = "model.paligemma_with_expert.paligemma.model.language_model."
    with safe_open(str(BASE / "model.safetensors"), framework="pt") as src:
        keys = src.keys()
        state = {k[len(prefix) :]: src.get_tensor(k).to(device) for k in keys if k.startswith(prefix)}
    model.load_state_dict(state, assign=True)
    return tokenizer, model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def frozen_tokens(tokenizer, model, texts, device, *, limit):
    sizes = [len(ids) for ids in tokenizer(texts, truncation=False).input_ids]
    if max(sizes) > limit:
        raise ValueError("Whole task, reference names and candidate spans must fit the frozen context")
    width = max(48, max(sizes))
    encoded = tokenizer(
        texts, padding="max_length", max_length=width, return_offsets_mapping=True, return_tensors="pt"
    )
    ids = encoded.input_ids.to(device)
    mask = encoded.attention_mask.to(device).bool()
    emb = model.get_input_embeddings()(ids)
    context = model(
        inputs_embeds=emb,
        attention_mask=prepare_attention_masks_4d(make_att_2d_masks(mask, torch.zeros_like(mask))),
        position_ids=mask.long().cumsum(1) - 1,
        use_cache=False,
    ).last_hidden_state
    features = torch.cat([functional.layer_norm(v.float(), (2048,)) for v in (emb, context)], -1)
    return features, mask, encoded.offset_mapping, sizes


def encode(out, device):
    start = time.monotonic()
    cases = json.loads((out / "frozen_cases.json").read_text(encoding="utf-8"))
    index = json.loads(
        (ROOT / "outputs/model_development_20261126/teacher_pilot_index.json").read_text(encoding="utf-8")
    )["episodes"]
    anchor = list(
        dict.fromkeys(
            [r["task"] for r in index] + pd.read_parquet(S7 / "action_probes.parquet").instruction.tolist()
        )
    )
    training = [r["text"] for r in cases["train"]]
    evaluation = list(dict.fromkeys([r["text"] for s in ["dev", "novel"] for r in cases[s]] + anchor))
    texts = list(dict.fromkeys(training + evaluation))
    skeletons = list(dict.fromkeys(masked_sentence(s, quantities(s)) for s in texts))
    tokenizer, model = load_frozen_text(device)
    old = LocalLanguageTaskHead().to(device).eval().requires_grad_(False)
    old.load_state_dict(load_file(S4 / "local_context/language.safetensors"))
    masked_bank = {}
    with torch.inference_mode():
        for i in range(0, len(skeletons), 12):
            strings = skeletons[i : i + 12]
            vec, mask, offsets, lengths = frozen_tokens(tokenizer, model, strings, device, limit=128)
            projected = old.project(vec) * mask[..., None]
            local = projected + old.local(projected.transpose(1, 2)).transpose(1, 2)
            for j, (text, n) in enumerate(zip(strings, lengths, strict=True)):
                masked_bank[text] = (local[j, :n].half().cpu(), offsets[j, :n].tolist())
    prior = torch.load(S7 / "unmasked_tokens.pt", weights_only=True)
    cached = {s: i for i, s in enumerate(prior["sentences"])}
    raw_bank = {
        s: (prior["tokens"][cached[s]].clone(), prior["mask"][cached[s]].clone())
        for s in evaluation
        if s in cached
    }
    raw_new = [s for s in evaluation if s not in raw_bank]
    rejected = [s for s in raw_new if len(tokenizer(s + "\n").input_ids) > 48]
    to_encode = [s for s in raw_new if s not in rejected]
    for i in range(0, len(to_encode), 12):
        batch = to_encode[i : i + 12]
        vec, mask, _, _ = frozen_tokens(tokenizer, model, [s + "\n" for s in batch], device, limit=48)
        for j, s in enumerate(batch):
            raw_bank[s] = (vec[j, :, ::16].half().cpu(), mask[j].cpu())
    torch.save({"masked_bank": masked_bank, "raw_bank": raw_bank, "anchors": anchor}, out / "features.pt")
    dump(
        out / "features.json",
        {
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "seconds": time.monotonic() - start,
            "full_unique_instructions": len(texts),
            "l2_distinct_masked_inputs": len(skeletons),
            "l1_archived_raw_features_reused": len(evaluation) - len(raw_new),
            "l1_rejected_long": rejected,
            "l2_archived_projection_weights": str(S4 / "local_context/language.safetensors"),
            "projection_sha256": digest(S4 / "local_context/language.safetensors"),
            "pi0_text_checkpoint": str(BASE / "model.safetensors"),
            "pi0_sha256": json.loads((S7 / "text_features.json").read_text(encoding="utf-8"))["model_sha256"],
            "frozen_tokenizer_sha256": digest(BASE / "tokenizer/tokenizer.json"),
        },
    )
