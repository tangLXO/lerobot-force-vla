"""Launch genuine V0 and V1 inference sequentially without mixing their LeRobot module versions."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

from .adapters_io import read_packet, write_packet

ROOT = Path(__file__).resolve().parents[3]
TRAINING_SOURCE = Path.home() / ".codex/worktrees/force-vla-training-sync/lerobot-force-vla/src"


class LocalNativeBackend:
    """A stateful synchronous model backend for use on the brain side of an asynchronous service."""

    def __init__(self, model, *, device="cpu", training_source=TRAINING_SOURCE, python=sys.executable):
        if model not in ("V0", "V1") or device not in ("cpu", "cuda"):
            raise ValueError("Select V0/V1 and cpu/cuda")
        source = Path(training_source) if model == "V0" else ROOT / "src"
        if not (source / "lerobot").is_dir():
            raise FileNotFoundError(source)
        paths = [str(source)]
        if device == "cuda" and (ROOT / ".cache/pi05_cuda211/torch").is_dir():
            paths.insert(0, str(ROOT / ".cache/pi05_cuda211"))
        environment = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(paths),
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        self.process = subprocess.Popen(
            [python, "-u", str(Path(__file__).with_name("adapters_worker.py")), model, device],
            cwd=ROOT,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.last_audit = None
        self._lock = threading.Lock()
        try:
            self.identity = json.loads(read_packet(self.process.stdout)["identity"].item())
        except BaseException:
            self.close()
            raise

    def forward(self, observation):
        """Run the loaded policy on new RGB, state, text and return the raw and decoded arrays."""
        source = observation.source
        with self._lock:
            write_packet(
                self.process.stdin,
                state=observation.state,
                instruction=observation.instruction,
                seq=source.sequence,
                ns=source.captured_ns,
                **observation.images,
            )
            reply = read_packet(self.process.stdout)
        if (int(reply["seq"]), int(reply["ns"])) != (source.sequence, source.captured_ns):
            raise ValueError("Model replied to a different observation")
        self.last_audit = json.loads(reply["audit"].item())
        return reply["raw"], reply["decoded"]

    def close(self):
        """Release the model and GPU before opening the next worker."""
        self.process.stdin.close()
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
