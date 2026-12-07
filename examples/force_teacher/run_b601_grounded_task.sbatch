#!/bin/bash
#SBATCH --job-name=b601-grounded
#SBATCH --partition=gpu_v100_low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=grounded-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
cd "$SLURM_SUBMIT_DIR"
runs="$HOME/work/force-vla/runs"
hist="$runs/pi0-b601-history-learning-20261201"
prior="$runs/pi0-b601-tactile-20261127-7a21"
export PYTHONPATH="$PWD:$hist/source/src:$runs/pi0-b601-release-sampling-20261201:$hist:$runs/pi0-b601-history-concat-20261201:$runs/b601-algorithm-stage3-arm:$runs/b601-intent-heads-20261201"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
script=train_b601_grounded_task.py
if [[ "${1:-}" == "--frozen-compare" ]]; then
    script=compare_b601_grounded_task.py
    shift
elif [[ "${1:-}" == "--binding-context" ]]; then
    script=train_b601_binding_context.py
    shift
elif [[ "${1:-}" == "--verify-local-context" ]]; then
    script=verify_b601_grounded_task.py
    shift
elif [[ "${1:-}" == "--joint-shadow" ]]; then
    script=verify_b601_joint_semantic_shadow.py
    shift
fi
exec "$prior/runtime/bin/python" -u -c '
import os, runpy, sys
import lerobot.policies.pi0 as pi0
pi0.__path__ += [os.getcwd(), os.path.expanduser("~/work/force-vla/runs/b601-intent-heads-20261201")]
runpy.run_path(sys.argv.pop(1), run_name="__main__")
' "$script" --output "$PWD" "$@"
