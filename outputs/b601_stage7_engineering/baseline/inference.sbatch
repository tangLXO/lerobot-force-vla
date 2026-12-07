#!/bin/bash
#SBATCH --job-name=b601-s7-eval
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
export STAGE6_RUN="$(realpath "$HOME/work/force-vla/runs/b601-stage6-20261202")" STAGE6_MODE=extend
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$STAGE6_RUN/source/src:$STAGE6_RUN/train"
py="$HOME/work/force-vla/runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python"
nvidia-smi -L | grep -i H100
sha256sum --check inputs.sha256
case "${1:-both}" in
    both) arms=(uniform balanced) ;;
    uniform|balanced|parent) arms=("$1") ;;
    *) exit 2 ;;
esac
for arm in "${arms[@]}"; do
    if [[ -s "predictions_matched/$arm/receipt.json" ]]; then continue; fi
    steps=1000
    case "$arm" in
        uniform) checkpoint="$STAGE6_RUN/training/extend/checkpoints/001000" ;;
        balanced) checkpoint="$PWD/balanced/checkpoints/001000" ;;
        parent) checkpoint="$HOME/work/force-vla/runs/b601-stage5-paired500-20261202/training/A6/checkpoints/000500"; steps=500 ;;
    esac
    test -s "$checkpoint/training_state/teacher_budget.json"
    export S7_MATCHED_ARM="$arm"
    "$py" -u matched_eval.py --config_path="$checkpoint/pretrained_model/train_config.json" \
        --resume=true --output_dir="$PWD/inference_setup/$arm-$SLURM_JOB_ID" --steps="$steps" \
        --save_freq=0 --eval_steps=0 --env_eval_freq=0
done
