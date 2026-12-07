"""One bounded CPU forward in a hardware-free process, with no action ownership."""

import math
import multiprocessing as mp
import time
from contextlib import suppress

import numpy as np


def _worker(connection, checkpoint):
    # Spawn imports this module without importing any robot/transport backend.
    import torch

    from .causal import CausalRegressionInference

    try:
        torch.set_num_threads(1)
        student = CausalRegressionInference(checkpoint)
        connection.send(("ready", student.identity["sha256"]))
        while True:
            request = connection.recv()
            if request is None:
                return
            sequence, raw = request
            window = np.frombuffer(raw, dtype=np.float32).reshape(20, 10).copy()
            rate, elapsed_ms = student._forward(window)
            connection.send((sequence, rate, elapsed_ms))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException as exc:
        with suppress(EOFError, BrokenPipeError, OSError):
            connection.send(("error", type(exc).__name__, str(exc)))
    finally:
        connection.close()


class CausalForwardProcess:
    """Single outstanding request; a late or failed reply permanently faults the worker."""

    def __init__(self, checkpoint, sha256, *, decision_budget_ms, startup_timeout_s=30):
        """Load and verify the same checkpoint before hardware startup."""
        if not math.isfinite(decision_budget_ms) or decision_budget_ms <= 0:
            raise ValueError("Forward decision budget must be finite and positive")
        self.budget_ns = round(decision_budget_ms * 1e6)
        self.sequence = 0
        self.failed = False
        self.closed = False
        context = mp.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(
            target=_worker, args=(child, str(checkpoint)), name="force-student-forward"
        )
        try:
            self.process.start()
            child.close()
            if not self.connection.poll(startup_timeout_s):
                raise TimeoutError("Student forward process startup timed out")
            if self.connection.recv() != ("ready", sha256):
                raise RuntimeError("Student forward process checkpoint/startup mismatch")
        except BaseException:
            child.close()
            self.close()
            raise

    def predict(self, window, *, anchor_ns):
        """Accept only this request's reply within its original observation budget."""
        if self.closed or self.failed:
            raise RuntimeError("Student forward process is closed or faulted; no retry")
        deadline = anchor_ns + self.budget_ns
        try:
            if time.perf_counter_ns() >= deadline:
                raise TimeoutError("Student decision expired before inference")
            array = np.asarray(window)
            if array.shape != (20, 10) or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError("Invalid causal forward window")
            self.sequence += 1
            self.connection.send((self.sequence, array.tobytes()))
            remaining = (deadline - time.perf_counter_ns()) / 1e9
            if remaining <= 0 or not self.connection.poll(remaining):
                raise TimeoutError("Student forward process decision expired")
            result = self.connection.recv()
            if time.perf_counter_ns() >= deadline:
                raise TimeoutError("Student forward reply arrived after decision deadline")
            if (
                not isinstance(result, tuple)
                or len(result) != 3
                or result[0] != self.sequence
                or not all(type(x) in (float, int) and math.isfinite(x) for x in result[1:])
                or result[2] < 0
            ):
                raise RuntimeError("Student forward reply invalid or mismatched")
            return result[1], result[2]
        except BaseException:
            self.failed = True
            raise

    def close(self):
        """Only the hardware-free worker may be terminated; never touches the bus owner."""
        if self.closed:
            return
        self.closed = True
        self.connection.close()
        if self.process.pid is not None:
            self.process.join(timeout=0.2)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
            if self.process.is_alive():
                raise RuntimeError("Student forward process did not exit")
            self.process.close()
