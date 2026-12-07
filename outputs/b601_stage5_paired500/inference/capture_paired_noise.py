"""Capture the historical Linux Torch seed-417 tensor and bind its values to the two H100 receipts."""

import base64
import hashlib
import io
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    historical = root.parents[1] / "b601_stage5_native/gpu/gpu-1895902"
    remote = """
import base64, hashlib, json, platform, torch
x = torch.randn(1,50,32,dtype=torch.float32,generator=torch.Generator(device='cpu').manual_seed(417))
raw = x.numpy().astype('<f4',copy=False).tobytes()
print(json.dumps({'torch':torch.__version__, 'cpu':torch.backends.cpu.get_cpu_capability(),'platform':platform.platform(),
    'data':base64.b64encode(raw).decode('ascii'),'sha256':hashlib.sha256(raw).hexdigest()}))
"""
    recovered = subprocess.run(["ssh","-o","BatchMode=yes","cluster-login",
        "env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 "
        "~/work/force-vla/runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python -"],
        input=remote.encode(), stdout=subprocess.PIPE, check=True)
    evidence = json.loads(recovered.stdout)
    raw = base64.b64decode(evidence.pop("data"))
    prior = {arm:json.loads((historical/f"{arm}.json").read_text())["noise_sha256"] for arm in ("A6","A7")}
    assert set(prior.values()) == {hashlib.sha256(raw).hexdigest()} == {evidence["sha256"]}
    linux = np.frombuffer(raw,dtype="<f4").reshape(1,50,32)
    buf = io.BytesIO()
    np.save(buf,linux,allow_pickle=False)
    npy = buf.getvalue()
    output = root / "paired_noise_seed417_linux.npy"
    if output.exists() and output.read_bytes()!=npy:
        raise RuntimeError("Existing noise asset contains different bytes")
    output.write_bytes(npy)
    windows = torch.randn(1,50,32,generator=torch.Generator(device="cpu").manual_seed(417),dtype=torch.float32).numpy().astype("<f4",copy=False)
    evidence.update(historical_h100_job=1895902,historical_raw_sha256=prior,seed=417,shape=list(linux.shape),
        dtype="little-endian float32",npy_file_sha256=hashlib.sha256(npy).hexdigest(),size=len(npy),
        local_torch=str(torch.__version__),local_platform=platform.platform(),local_cpu=torch.backends.cpu.get_cpu_capability(),
        local_raw_sha256=hashlib.sha256(windows.tobytes()).hexdigest(),differing_cells=int((linux!=windows).sum()),
        max_abs_difference=float(np.max(np.abs(linux-windows))))
    (root/"paired_noise_provenance.json").write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(evidence))
