"""Read-only streaming verification of the Stage 6 single/six parameter deltas on the SEU login node."""

import hashlib
import json
import math
import os
import struct
from pathlib import Path


def _load(path):
    return json.loads(path.read_text())


def _file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _table_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def _header(stream):
    prefix = stream.read(8)
    length, = struct.unpack("<Q",prefix)
    assert 0 < length < 100_000_000
    header = stream.read(length)
    assert len(header) == length
    return json.loads(header), prefix + header


def check():
    """Hash all persisted bytes and independently match the header to both base and live-model rosters."""
    project = Path.home() / "work/force-vla"
    stage = project / "runs/b601-stage6-20261202"
    prior = Path(_load(stage/"locations.json")["native"]) / "gpu-1895902"
    before = _load(prior/"A6_parameter_hashes_before.json")
    roster = _load(prior/"A6_parameters.json")
    base = project/"pretrained/pi0_base/model.safetensors"
    initial_fingerprint = _table_sha(before)
    assert initial_fingerprint == "dde2db005c840bcf686a9569902babfced0efe41e6c7c011105b41dcbf2ca9b0"
    assert set(before) == set(roster) and len(before) == 778
    keys = {name for name,row in roster.items() if row["has_grad"] and row["in_optimizer"] and row["requires_grad"]}
    assert len(keys)==173
    base_sha = _file_sha(base)
    assert base_sha=="8229fd9a7c3c2aafc1e223567b61b5fe3e25eef873bb4233928dbee4bd836303"
    with base.open("rb") as stream:
        base_header, _ = _header(stream)
    dtypes = {"torch.bfloat16":("BF16",2),"torch.float32":("F32",4)}
    files = []
    for mode in ("single","six"):
        directory = stage/"training"/mode/"diagnostics"
        initial = _load(directory/"initial.json")
        final = _load(directory/"final.json")
        assert initial["initial_parameter_sha"]==initial_fingerprint and final["actual_updates"]==final["step"]==500
        assert final["passed"] and final["stop"] and final["mode"]==mode
        existing = sorted(directory.glob("*.safetensors"))
        assert existing==[directory/"trainable_000300.safetensors",directory/"trainable_000500.safetensors"]
        for path in existing:
            step=int(path.stem.split("_")[-1])
            score = _load(directory/f"step_{step:06d}"/"score.json")
            expected = score["delta"]
            assert expected["file"] == path.name and score["step"]==score["actual_updates"]==step
            assert expected["tensor_count"]==len(keys) and expected["base_parameter_sha"]==initial_fingerprint
            with path.open("rb") as stream:
                header, raw_header = _header(stream)
                all_bytes = hashlib.sha256(raw_header)
                meta = header.pop("__metadata__")
                assert set(header)==keys and meta["mode"]==mode and int(meta["step"])==step and meta["base_fp"]==initial_fingerprint
                offset=0
                types={}
                names={}
                for name, desc in sorted(header.items(),key=lambda item:item[1]["data_offsets"][0]):
                    dtype, size = dtypes[roster[name]["dtype"]]
                    assert desc["shape"]==roster[name]["shape"]==base_header[name.removeprefix("model.")]["shape"]
                    assert desc["dtype"]==dtype
                    lo,hi=desc["data_offsets"]
                    assert lo==offset and hi-lo==math.prod(desc["shape"])*size
                    types[dtype]=types.get(dtype,0)+1
                    tensor_hash=hashlib.sha256()
                    remaining=hi-lo
                    while remaining:
                        chunk=stream.read(min(remaining,4*1024*1024))
                        if not chunk: raise EOFError(path)
                        tensor_hash.update(chunk)
                        all_bytes.update(chunk)
                        remaining-=len(chunk)
                    names[name]=tensor_hash.hexdigest()
                    offset=hi
                assert stream.read(1)==b"" and offset+len(raw_header)==path.stat().st_size
            actual=all_bytes.hexdigest()
            assert actual==expected["sha256"]
            if step==final["step"]: assert actual==final["delta"]["sha256"]
            model_hashes = {**before,**names}
            files.append({"mode":mode,"actual_update":step,"server_path":str(path.resolve()),"access_path":str(path),
                "bytes":path.stat().st_size,"sha256":actual,"original_training_receipt_sha256_matches":True,
                "dtype_tensor_counts":types,"stored_numel":sum(math.prod(x["shape"]) for x in header.values()),
                "stored_tensor_count":len(header),"data_shape_dtype_and_offsets_verified":True,
                "delta_bytes_matching_base_tensors":sum(names[n]==before[n] for n in names),
                "logical_reconstructed_named_model_sha256":_table_sha(model_hashes),
                "named_tensor_schema_sha256":_table_sha({n:[x["dtype"],x["shape"]] for n,x in header.items()}),
                "stored_tensor_sha256":names,"score_path":str((directory/f"step_{step:06d}"/"score.json").resolve()),
                "safetensors_metadata":meta})
    return {"passed":True,"scope":["single","six"],"read_device":"CPU, read-only streamed file bytes in 4 MiB chunks",
        "host":os.uname().nodename,"base_path":str(base.resolve()),"base_size":base.stat().st_size,"base_sha256":base_sha,
        "initial_named_parameters_sha256":initial_fingerprint,"reference_base_hashes":str((prior/"A6_parameter_hashes_before.json").resolve()),
        "reference_a6_roster":str((prior/"A6_parameters.json").resolve()),"registered_model_parameters":len(before),
        "stored_trained_tensors_per_checkpoint":len(keys),"inherited_tensors_per_checkpoint":len(before)-len(keys),
        "format":"evaluation-only weights: native A6 initialized from pinned base + complete saved trained tensors",
        "verification_scope":"All bytes, file SHA against training receipt, H100 expected parameter names/dtypes, original base shapes, contiguous nonoverlapping complete tensor extents, per-tensor SHA and logical reconstructed model fingerprint.",
        "full_module_instantiated":False,"numerical_forward_replayed":False,"optimizer_or_rng_restore_tested":False,
        "files":files}


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
