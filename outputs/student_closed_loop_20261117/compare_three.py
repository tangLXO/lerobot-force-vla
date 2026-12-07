"""Two descriptive pilot blocks, each containing all three conditions."""
import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import torch

from analyze import analyze
from check_no_force_inputs import REMOVED
from lerobot.force_student.causal import CausalRegressionInference, FEATURES

OUT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    pair = OUT / "paired_finetune"
    noforce = CausalRegressionInference(pair / "no_force.pt")
    indices = [FEATURES.index(name) for name in REMOVED]
    assert torch.count_nonzero(noforce.model.gru.weight_ih_l0[:, indices]).item() == 0
    torch.manual_seed(42)
    x = torch.randn(32, 20, 10)
    changed = x.clone()
    changed[..., indices] *= 100
    with torch.inference_mode():
        assert torch.equal(noforce.model(x), noforce.model(changed))
    order = random.Random(2026111704).sample(["teacher", "force", "no_force"], 3)
    schedule = order + order[::-1]
    pins = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [pair / "force.pt", pair / "no_force.pt", OUT / "run_stage.py"]}
    protocol = {"seed": 2026111704, "schedule": schedule, "blocks": [schedule[:3], schedule[3:]],
        "hold_s": 5, "target_N": 5, "unit": "one physical trial; samples within a trial are not independent repetitions",
        "interpretation": "Two short reversed-order blocks on one bottle/day, descriptive pilot only; no inferential or generalization claim",
        "primary_window_s_after_reset": [2, 5], "metrics": ["mean force", "mean absolute target error", "force peak", "force standard deviation"],
        "disturbance": "none; user explicitly limited this stage to no external disturbance; recovery remains pending",
        "no_force_saved_checkpoint_invariance_verified": True, "model_and_runner_sha256": pins}
    protocol_path = OUT / "comparison_protocol.json"
    if protocol_path.exists():
        raise RuntimeError("Existing comparison protocol; no automatic repeat")
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol), flush=True)
    if not args.execute:
        return
    results = []
    for number, condition in enumerate(schedule, 3):
        if (OUT / "STOP").exists() or any(hashlib.sha256(Path(p).read_bytes()).hexdigest() != h for p, h in pins.items()):
            raise RuntimeError("Stop marker or input drift")
        stage = f"{number:02}_comparison_{condition}"
        command = [sys.executable, str(OUT / "run_stage.py"), "--execute", "--stage", stage,
                   "--mode", "shadow" if condition == "teacher" else "student"]
        if condition != "teacher":
            command.extend(["--checkpoint", str(pair / (condition + ".pt"))])
        print(f"Starting {stage}", flush=True)
        subprocess.run(command, check=True, cwd=OUT.parents[1])
        metrics = analyze(OUT / stage)
        assert metrics["post_disabled"] and not metrics["student_errors"]
        assert all(f in ("user_stop", "user_stop_before_send") for f in metrics["faults"])
        results.append(metrics)
        (OUT / "comparison_results.json").write_text(json.dumps({"complete": len(results) == 6, "results": results}, indent=2), encoding="utf-8")
        print(json.dumps({"stage": stage, "hold": metrics["hold_2to5s"], "peak": metrics["whole_0to5s"]["peak_mean_N"]}), flush=True)


if __name__ == "__main__":
    main()
