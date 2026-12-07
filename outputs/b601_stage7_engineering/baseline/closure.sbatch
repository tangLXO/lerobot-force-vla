#!/bin/bash
#SBATCH --job-name=b601-s7-closure
#SBATCH --partition=gpuB
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.log
set -eo pipefail
source "$HOME/.seu_nvme_env"
set -u
cd "$SLURM_SUBMIT_DIR"
stage5="$HOME/work/force-vla/runs/b601-stage5-paired500-20261202"
export STAGE6_RUN="$(realpath "$HOME/work/force-vla/runs/b601-stage6-20261202")" STAGE6_MODE=extend
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
py="$HOME/work/force-vla/runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python"
nvidia-smi -L | tee device.txt
grep -qi H100 device.txt
sha256sum --check inputs.sha256
uniform_exit=0
bash inference.sbatch uniform || uniform_exit=$?
export PYTHONPATH="$STAGE6_RUN/source/src:$STAGE6_RUN/train:$PWD/frozen"
if [[ ! -f balanced/checkpoints/001000/training_state/teacher_budget.json ]]; then
    if [[ -s balanced/diagnostics/training_from_500.jsonl ]]; then
        echo "Partial optimizer trace exists. Reconcile saved training state before any further update." >&2
        exit 3
    fi
    "$py" -u train_balanced.py --config_path="$stage5/training/A6/checkpoints/000500/pretrained_model/train_config.json" \
        --resume=true --output_dir="$PWD/balanced" --steps=1000 --save_freq=0 --eval_steps=0 --env_eval_freq=0
fi
"$py" -c 'import json; from pathlib import Path; b=Path("balanced"); assert json.loads((b/"diagnostics/final.json").read_text())["matches_uniform_final_rng"]; assert json.loads((b/"checkpoints/001000/training_state/teacher_budget.json").read_text())["optimizer_updates"] == 1000'
bash inference.sbatch balanced
bash inference.sbatch parent
exit "$uniform_exit"
