#!/usr/bin/env bash
#SBATCH --job-name=fare-scale
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --array=0-3%2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=fare-scale-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export FARE_BASE="${FARE_BASE:-/storage/ice1/8/7/kwalter35/fare-repro}"
base="$FARE_BASE"
py="$base/venv/bin/python"
export HOME="$base/home" HF_HOME="$base/huggingface" TORCH_HOME="$base/torch"
export XDG_CACHE_HOME="$base/cache" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
if [[ ${1:-} == summary ]]; then
    exec "$py" fare_scale.py summary "${2:?Use bash fare_scale.sbatch summary ARRAY_JOB_ID}"
fi
names=(F G H I)
name="${names[$SLURM_ARRAY_TASK_ID]}"
out="$base/results/scale-$SLURM_ARRAY_JOB_ID/$name"
echo "Experiment $name: $out"
mkdir -p "$out/full/samples"
cp "$base/results/fare14/full/samples/cifar10.json" "$out/full/samples/"
"$py" fare_scale.py "$name" "$SLURM_ARRAY_JOB_ID"
exec "$py" fare14.py run --dataset cifar10 --device cuda --root "$base/datasets/fare14" \
    --checkpoint "$out/visual.pt" --out "$out" --attack-batch 50
