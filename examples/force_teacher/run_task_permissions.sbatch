#!/bin/bash
#SBATCH --job-name=b601-task-heads
#SBATCH --partition=gpuB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:28:00
#SBATCH --output=task-heads-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
cd "$SLURM_SUBMIT_DIR"
runs="$HOME/work/force-vla/runs"
hist="$runs/pi0-b601-history-learning-20261201"
prior="$runs/pi0-b601-tactile-20261127-7a21"
export PYTHONPATH="$PWD:$hist/source/src:$runs/pi0-b601-release-sampling-20261201:$hist:$runs/pi0-b601-history-concat-20261201:$runs/b601-algorithm-stage3-arm"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
# Staged readout source shares the frozen package's namespace without editing it.
script=train_task_permissions.py
if [[ "${1:-}" == "--joint-check" ]]; then
    script=b601_joint_brain.py
    shift
    set -- --arm-folder "$runs/b601-algorithm-stage3-arm/all_history_rel" --intent-folder "$PWD" --output "$PWD/joint_brain.json" "$@"
else
    set -- --output "$PWD" "$@"
fi
exec "$prior/runtime/bin/python" -u -c '
import os, runpy, sys
import lerobot.policies.pi0 as pi0
pi0.__path__.append(os.getcwd())
script = sys.argv.pop(1)
runpy.run_path(script, run_name="__main__")
' "$script" "$@"
