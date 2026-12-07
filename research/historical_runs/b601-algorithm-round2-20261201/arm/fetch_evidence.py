"""Copy the original source/processor files and four small base-model tensors from cluster-login."""

import io
import shlex
import subprocess
import tarfile
from pathlib import Path

SERVER = Path(__file__).resolve().parent / "server"
PRIOR = "pi0-b601-tactile-20261127-7a21"
INFER = "pi0-b601-history-learning-20261201"
PROCESSORS = "training-v2/checkpoints/000016/pretrained_model"


def read_remote(command, stdin=None):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "cluster-login", command],
                          input=stdin, stdout=subprocess.PIPE, check=True).stdout


def fetch():
    SERVER.mkdir(exist_ok=True)
    if not (SERVER / PRIOR / "source/src/lerobot").is_dir():
        paths = [f"{PRIOR}/source/src/lerobot"]
        for name in ("config.json", "train_config.json", "policy_preprocessor.json", "policy_postprocessor.json",
                     "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
                     "policy_preprocessor_step_6_normalizer_processor.safetensors", "tokenizer"):
            paths.append(f"{PRIOR}/{PROCESSORS}/{name}")
        for name in ("policies/pi0/modeling_pi0.py", "datasets/teacher_pilot.py", "processor/normalize_processor.py",
                     "policies/pi0/configuration_pi0.py"):
            paths.append(f"{INFER}/source/src/lerobot/{name}")
        command = "cd work/force-vla/runs && tar --exclude=__pycache__ --exclude=*.pyc -czf - "
        with tarfile.open(fileobj=io.BytesIO(read_remote(command + " ".join(map(shlex.quote, paths)))), mode="r:gz") as archive:
            archive.extractall(SERVER, filter="data")
    (SERVER / "teacher_pilot_index.json").write_bytes(read_remote("cat work/force-vla/code/examples/force_teacher/teacher_pilot_index.json"))
    # Read tensor data ranges directly; the frozen 14 GB backbone stays on the server.
    extract = r"""
import sys, struct, json
from pathlib import Path
p = Path.home() / "work/force-vla/pretrained/pi0_base/model.safetensors"
blocks, filtered, offset = [], {}, 0
with p.open("rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    items = json.loads(f.read(n))
    for name in ("action_out_proj.bias","action_out_proj.weight","state_proj.bias","state_proj.weight"):
        info = items[name]
        lo,hi = info["data_offsets"]
        f.seek(8+n+lo)
        data = f.read(hi-lo)
        assert len(data) == hi-lo
        blocks.append(data)
        filtered[name] = {**info,"data_offsets":[offset,offset+len(data)]}
        offset += len(data)
header = json.dumps(filtered,separators=(",",":")).encode()
header += b" " * (-len(header) % 8)
sys.stdout.buffer.write(struct.pack("<Q",len(header))+header+b"".join(blocks))
"""
    (SERVER / "base_projections.safetensors").write_bytes(read_remote("python3 -", extract.encode()))


if __name__ == "__main__":
    fetch()
