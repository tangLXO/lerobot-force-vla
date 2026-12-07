"""Small offline timing check for the desktop spawn-path inference spike."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from lerobot.force_student.causal import CausalRegressionInference

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
model = CausalRegressionInference(ROOT / "outputs/student_closed_loop_20261117/paired_finetune/force.pt")
window = np.zeros((20, 10), dtype=np.float32)
window[:, -1] = 1
default = torch.get_num_threads()
result = {}
for threads in (default, 1):
    torch.set_num_threads(threads)
    for _ in range(20):
        model._forward(window)
    timings = []
    for _ in range(1000):
        start = time.perf_counter_ns()
        model._forward(window)
        timings.append((time.perf_counter_ns() - start) / 1e6)
    result[str(threads)] = {"median_ms": float(np.median(timings)), "p99_ms": float(np.quantile(timings, .99)), "max_ms": max(timings)}
(OUT / "inference_timing.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result))
