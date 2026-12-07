#!/bin/bash
#SBATCH --job-name=b601-arm-hist
#SBATCH --partition=gpuB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH --output=arm-history-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
umask 077
cd "$SLURM_SUBMIT_DIR"
runs="$HOME/work/force-vla/runs"
prior="$runs/pi0-b601-tactile-20261127-7a21"
hist="$runs/pi0-b601-history-learning-20261201"
export PYTHONPATH="$hist/source/src:$runs/pi0-b601-release-sampling-20261201:$runs/pi0-b601-history-concat-20261201:$hist"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
model="$prior/runtime/bin/python"
# Compare the matched two-step models for the same two complete development recordings.
# Use equal recording weights and six-axis absolute error, and preserve the result for audit.
representation=$("$model" - <<'PY'
import json
from pathlib import Path
import numpy as np
scores = {}
for kind in ("abs", "rel"):
    root = Path("all_expert_" + kind)
    assert (root / "complete.json").exists()
    by_run = {}
    for path in sorted(root.glob("held_*.npz")):
        with np.load(path) as data:
            grid = data["frame"] % 50 == 0
            valid = data["valid"][grid]
            err = np.abs(data["pred_2"][grid] - data["target"][grid])[..., :6]
            by_run[str(data["uid"])] = float(err[valid].mean())
    assert len(by_run) == 2
    scores[kind] = {"per_run_deg": by_run, "mean_deg": float(np.mean(list(by_run.values())))}
chosen = min(scores, key=lambda k: scores[k]["mean_deg"])
Path("history_selection.json").write_text(json.dumps({"criterion": "same two-step grid, equal run, six-axis MAE",
                                                      "selected": chosen, "scores": scores}, indent=2))
print(chosen)
PY
)
repr_arg=()
if [[ "$representation" == rel ]]; then repr_arg=(--relative); fi
for loss in base shape; do
    out="all_history_$representation"
    objective=()
    if [[ "$loss" == shape ]]; then
        out="${out}_shape"
        objective=(--shape-weight 1)
    fi
    if [[ ! -f "$out/complete.json" ]]; then
        restore=()
        if [[ -f "$out/receipt.json" && -f "$out/weights.safetensors" ]]; then restore=(--restore); fi
        base_args=(--selection selection.json --output "$out" --scope expert --history-b --updates 256 --async-origins origins.json)
        "$model" -u train_b601_arm_plan.py "${base_args[@]}" "${repr_arg[@]}" "${objective[@]}" "${restore[@]}"
    fi
done
