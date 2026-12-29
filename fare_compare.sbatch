#!/usr/bin/env bash
#SBATCH --job-name=fare-warmup
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --array=0-1%2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=fare-warmup-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
base="${FARE_BASE:-/storage/ice1/8/7/kwalter35/fare-repro}"
py="$base/venv/bin/python"
export HOME="$base/home" HF_HOME="$base/huggingface" TORCH_HOME="$base/torch"
export XDG_CACHE_HOME="$base/cache" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
if [[ ${1:-} == report ]]; then
    exec "$py" fare_compare.py "$@"
fi
arms=(warm cosine)
arm="${arms[$SLURM_ARRAY_TASK_ID]}"
out="$base/results/warmup-$SLURM_ARRAY_JOB_ID/$arm"
mkdir -p "$out/full/samples"
cp "$base/results/fare14/full/samples/cifar10.json" "$out/full/samples/"
"$py" fare_compare.py "$arm" "$SLURM_ARRAY_JOB_ID"
exec "$py" fare14.py run --dataset cifar10 --device cuda --root "$base/datasets/fare14" \
    --checkpoint "$out/visual.pt" --out "$out" --attack-batch 50
