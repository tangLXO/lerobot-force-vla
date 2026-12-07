"""Time a two-camera upload and digest reply on one live campus SSH session without allocating a GPU."""

import argparse
import hashlib
import json
import shlex
import struct
import subprocess
from dataclasses import asdict
from pathlib import Path

from lerobot.force_control.async_plan import Attempt

from .brain_service import CLOCK, encode_observation
from .school_probe import CORPUS, ROOT, percentiles, recordings

ECHO = """
import hashlib, struct, sys
src, dst = sys.stdin.buffer, sys.stdout.buffer
while True:
    header = src.read(4)
    if not header:
        break
    size, = struct.unpack('!I', header)
    if not 0 < size <= 3500000:
        raise ValueError('unexpected frame size')
    packet = src.read(size)
    if len(packet) != size:
        raise EOFError('short payload')
    dst.write(hashlib.sha256(packet).digest())
    dst.flush()
"""


def run(output, login="cluster-login", repeats=4):
    clips = recordings(CORPUS)
    rows = []
    cmd = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "-o",
        "ServerAliveInterval=5",
        "-o",
        "ServerAliveCountMax=2",
        login,
        "python3 -u -c " + shlex.quote(ECHO),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for seq in range(1 + repeats * len(clips)):
            e, frame, q, images, _ = clips[max(0, seq - 1) % len(clips)]
            attempt = Attempt(e["run_uid"], 1, "echo", 1, e["object_id"])
            payload = encode_observation(asdict(attempt), seq, CLOCK(), q, images, e["task"])
            expected = hashlib.sha256(payload).digest()
            start = CLOCK()
            proc.stdin.write(struct.pack("!I", len(payload)))
            proc.stdin.write(payload)
            proc.stdin.flush()
            actual = proc.stdout.read(32)
            end = CLOCK()
            if expected != actual:
                raise ValueError("Campus endpoint did not acknowledge the full camera payload")
            rows.append(
                {
                    "sequence": seq,
                    "run": e["run_uid"],
                    "frame": frame,
                    "payload_bytes": len(payload),
                    "cold": seq == 0,
                    "roundtrip_ms": (end - start) / 1e6,
                }
            )
        proc.stdin.close()
        if proc.wait(timeout=15):
            raise RuntimeError("Campus echo ended with a nonzero exit code")
    report = {
        "host": login,
        "transport": "SSH over campus to login, 32-byte SHA acknowledgement",
        "model": "none",
        "gpu_allocated": False,
        "warm_ms": percentiles([r["roundtrip_ms"] for r in rows[1:]]),
        "cold_ms": rows[0]["roundtrip_ms"],
        "samples": rows,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "school_transport.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report["warm_ms"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/b601_stage7_engineering/deployment")
    print(run(**vars(p.parse_args())))
