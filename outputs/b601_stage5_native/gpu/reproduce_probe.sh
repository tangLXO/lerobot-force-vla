#!/bin/bash
# Re-run the approved no-update experiment in a fresh directory on the SEU cluster.
set -euo pipefail
experiment="$HOME/work/force-vla/runs/b601-stage5-native-20261202"
tested="$experiment/gpu-1895902"
replay=$(mktemp -d "$experiment/recheck-XXXXXXXX")
cp "$tested"/{base.sha256,inputs.sha256,run_zero_update.sbatch,stage5_zero_update.py,*_CONFIG.json} "$replay/"
mkdir "$replay/source"
tar -xzf "$experiment/base-3f1330c8.tar.gz" -C "$replay/source"
tar -xzf "$tested/source-overlay.tar.gz" -C "$replay/source"
ln -s "$experiment/data" "$replay/data"
cd "$replay"
sha256sum --check inputs.sha256
cp inputs.sha256 READY
printf 'SEU zero-update run directory %s\n' "$replay"
sbatch --partition=gpuB run_zero_update.sbatch

