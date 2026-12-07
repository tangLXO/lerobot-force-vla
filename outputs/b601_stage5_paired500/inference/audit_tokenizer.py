"""Compare the deployed tokenizer against the separately cached, pinned official PaliGemma snapshot."""

import hashlib
import json
import sys
from pathlib import Path

import transformers
from transformers import AutoTokenizer


def _signature(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run():
    project = Path.home() / "work/force-vla"
    ref = "35e4f46485b4d07967e7e9935bc3786aad50687c"
    official = Path.home() / "nvme/cache/huggingface/hub/models--google--paligemma-3b-pt-224/snapshots" / ref
    saved = project / "runs/pi0-b601-tactile-20261127-7a21/training-v2/checkpoints/000016/pretrained_model/tokenizer"
    idx = json.loads((project / "code/examples/force_teacher/teacher_pilot_index.json").read_text())
    base_pre = project / "pretrained/pi0_base/policy_preprocessor.json"
    recipe = next(s["config"] for s in json.loads(base_pre.read_text())["steps"] if s["registry_name"] == "tokenizer_processor")
    assert recipe["tokenizer_name"] == "google/paligemma-3b-pt-224"
    assert recipe["max_length"] == 48
    # Public unauthenticated HF tree response at the pinned commit exposes Git blob object IDs.
    # LFS JSON masks its underlying SHA-256 for this gated repository; the public pointer's
    # own Git blob ID independently binds the local bytes, file length and SHA-256.
    pinned_oids = {
        "added_tokens.json": "ff9246e420971b10c510b39a0de289132c2bf23f",
        "special_tokens_map.json": "0c18fdd94629ea652e2ef36ed9a422474ad0a8e8",
        "tokenizer.json": "419d3c8c8da378e1f551d4348a5c2ca7616153d6",
        "tokenizer.model": "22ad048d392b4f5191be7cec47d03eb3cdb360f4",
        "tokenizer_config.json": "960dcec0bccc6e594d865eceb63c8078e164cfb2",
    }
    pinned = {}
    for filename, expected in pinned_oids.items():
        blob = (official / filename).read_bytes()
        size = len(blob)
        sha = hashlib.sha256(blob).hexdigest()
        if filename in {"tokenizer.json", "tokenizer.model"}:
            blob = f"version https://git-lfs.github.com/spec/v1\noid sha256:{sha}\nsize {size}\n".encode()
        oid = hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
        if oid != expected:
            raise ValueError(f"Official snapshot content mismatch at {filename}: {oid} vs {expected}")
        pinned[filename] = {"git_blob_oid": oid, "local_sha256": sha, "size": size}
    original = list(dict.fromkeys(r["task"] for r in idx["episodes"]))
    tests = list(dict.fromkeys(original + [
        "grasp the bottle at 3 N.", "grasp the bottle at 5 N.", "Use 3.5 N for the toy and 5 N for the bottle.",
        "用 3 牛顿抓起玩偶。", "Å   e\u0301\t夹爪", "<image> <loc0001> <seg000> <bos>",
        "word " * 100, "", "A\nB",
    ]))
    tokenizers = {k:AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True) for k,path in [("official",official),("deployed",saved)]}
    details = {}
    vocabularies = {}
    for kind, tok in tokenizers.items():
        path = {"official":official,"deployed":saved}[kind]
        backend = json.loads(tok.backend_tokenizer.to_str())
        vocab = tok.get_vocab()
        vocabularies[kind] = vocab
        specials = {k:str(v) for k,v in tok.special_tokens_map.items()}
        text_keys = ["model","normalizer","pre_tokenizer","post_processor","decoder","added_tokens"]
        details[kind] = dict(path=str(path),class_name=type(tok).__name__,fast=tok.is_fast,vocab_len=len(vocab),
                             vocab_sha256=_signature(vocab), backend_sha256={k:_signature(backend.get(k)) for k in text_keys},
                             special_token_ids=dict(zip(tok.all_special_tokens,tok.all_special_ids)),
                             special_tokens_sha256=_signature(specials),files_sha256={p.name:_file_sha(p) for p in sorted(path.iterdir()) if p.name.startswith(("tokenizer", "special_tokens","added_tokens"))})
    a,b = vocabularies.values()
    diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    rows = []
    for text in tests:
        # Exactly the native newline step followed by the base tokenizer recipe.
        prepared = text if text.endswith("\n") else text+"\n"
        results = {}
        for kind,tok in tokenizers.items():
            tok.padding_side = recipe["padding_side"]
            res = tok(prepared,max_length=recipe["max_length"],truncation=recipe["truncation"],padding=recipe["padding"],return_attention_mask=True)
            results[kind] = {"input_ids":res["input_ids"],"attention_mask":res["attention_mask"]}
        row = {"text":text,"source_instruction":text in original,"equal":results["official"]==results["deployed"],**results}
        rows.append(row)
    all_same = all(x["equal"] for x in rows)
    return {"base_processor_sha256":_file_sha(base_pre),"base_processor_recipe":recipe,"official_repo":"google/paligemma-3b-pt-224",
            "official_tree_url":"https://huggingface.co/api/models/google/paligemma-3b-pt-224/tree/"+ref,"verified_pinned_git_blobs":pinned,
            "official_revision":ref,"transformers":transformers.__version__,"implementations":details,"entire_vocab_equal":not diff,
            "vocab_diff_count":len(diff),"vocab_diff_first_12":[(word,a.get(word),b.get(word)) for word in diff[:12]],
            "backend_component_equal":{k:details["official"]["backend_sha256"][k]==v for k,v in details["deployed"]["backend_sha256"].items()},
            "special_ids_equal":details["official"]["special_token_ids"]==details["deployed"]["special_token_ids"],
            "tested_input_ids_and_masks_equal":all_same,"tested_cases":rows}


if __name__ == "__main__":
    json.dump(_run(),sys.stdout,indent=2,ensure_ascii=True)
