#!/usr/bin/env bash
# Run one native training segment on the allocated H100; both groups share the 500-update horizon.
set -euo pipefail
case "${1:-}" in A6|A7) group=$1 ;; *) exit 2 ;; esac
case "${2:-}" in smoke) initial=0; final=50 ;; trial300) initial=50; final=300 ;; finish500) initial=300; final=500 ;; *) exit 2 ;; esac
run=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$run"
export PYTHONPATH="$run/source/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PAIRED_STOP_AT=$final
py="${PAIRED_PYTHON:-$HOME/work/force-vla/runs/pi0-b601-tactile-20261127-7a21/runtime/bin/python}"
group_dir="$run/training/$group"
if [[ -f "$group_dir/paired_receipts/gate_$final.json" ]]; then
    echo "$group step $final already completed"
    exit 0
fi
if (( initial == 0 )); then
    "$py" -u -m lerobot.scripts.lerobot_train --config_path="$run/${group}_TRAIN_CONFIG.json"
else
    test -s "$group_dir/paired_receipts/gate_$initial.json"
    printf -v saved "%06d" "$initial"
    "$py" -u -m lerobot.scripts.lerobot_train --config_path="$group_dir/checkpoints/$saved/pretrained_model/train_config.json" --resume=true
fi
test -s "$group_dir/paired_receipts/gate_$final.json"

