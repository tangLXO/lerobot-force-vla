"""Exercise the native A6 service with an existing workstation CPU, including decoding and actual inference."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import grpc
import numpy as np

from lerobot.force_control.async_plan import Attempt, Observation

from .brain_service import CLOCK, FINISH, METHOD, OPTIONS
from .school_probe import CORPUS, ROOT, recordings
from .transport import Request, query


def run(source, output):
    previous = ROOT / "outputs/b601_stage5_paired500"
    uniform = ROOT / "outputs/b601_stage6/training/extend"
    ckpt = uniform / "checkpoints/001000/pretrained_model"
    clips = recordings(CORPUS, frames=(500,))
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, [previous / "inference", source])),
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false",
    )
    with tempfile.TemporaryDirectory() as folder:
        ready = Path(folder) / "endpoint.json"
        ran = CLOCK()
        with (Path(folder) / "server.log").open("w+b") as log:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).with_name("brain_service.py")),
                    "--backend",
                    "native_a6",
                    "--device",
                    "cpu",
                    "--steps",
                    "10",
                    "--checkpoint",
                    str(ckpt),
                    "--protocol",
                    str(previous / "protocol.json"),
                    "--ready",
                    str(ready),
                    "--max-seconds",
                    "480",
                ],
                env=env,
                stdout=log,
                stderr=log,
            )
            try:
                while not ready.is_file():
                    if proc.poll() is not None:
                        log.seek(0)
                        raise RuntimeError(log.read().decode(errors="replace")[-2600:])
                    if (CLOCK() - ran) / 1e9 > 150:
                        raise TimeoutError("CPU service did not start within its startup budget")
                    time.sleep(0.2)
                spec = json.loads(ready.read_bytes())
                trusted = json.loads((ROOT / "outputs/b601_stage6/job/extend_checkpoints.json").read_bytes())
                if (
                    spec["model_sha256"]
                    != trusted["files_relative_to_checkpoint"]["pretrained_model/model.safetensors"]["sha256"]
                ):
                    raise ValueError("CPU service loaded a different uniform A6 checkpoint")
                rows = []
                auth = (("b601-auth", spec["token"]),)
                with grpc.insecure_channel(f"127.0.0.1:{spec['port']}", options=OPTIONS) as ch:
                    for seq, (entry, frame, q, images, _) in enumerate(clips):
                        uid = entry["run_uid"]
                        scope = Attempt(uid, 1, uid + "-cpu", 1, entry["object_id"])
                        obs = Observation(scope, seq, CLOCK(), q[:6])
                        res = query(
                            ch.unary_unary(METHOD),
                            auth,
                            Request(obs, q[6], images, entry["task"]),
                            200,
                            "native_a6",
                        )
                        pred = np.asarray(res.response["arm_deg"])
                        with np.load(
                            uniform / f"diagnostics/step_001000/dev_{uid}.npz", allow_pickle=False
                        ) as score:
                            (i,) = np.flatnonzero(score["frame"] == frame)
                            diff = np.abs(pred - score["pred_10"][i])
                        rows.append(
                            dict(
                                uid=uid,
                                frame=frame,
                                cold=seq == 0,
                                **res.timing,
                                n_finite_angles=int(np.isfinite(pred).sum()),
                                delta_max_deg=float(diff.max()),
                                delta_mean_deg=float(diff.mean()),
                            )
                        )
                    ch.unary_unary(FINISH)(b"", metadata=auth, timeout=5)
                if proc.wait(timeout=20):
                    raise RuntimeError("CPU service reported a failure")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=15)
    output.mkdir(parents=True, exist_ok=True)
    result = {
        "model": {k: v for k, v in spec.items() if k not in {"token", "host_key", "port"}},
        "samples": rows,
        "frozen_source": str(source.resolve()),
        "cpu_threads": 4,
    }
    (output / "workstation_a6.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path, help="Frozen training checkout's src directory")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/b601_stage7_engineering/deployment")
    print(run(**vars(p.parse_args())))
