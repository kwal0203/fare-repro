#!/usr/bin/env bash
#SBATCH --job-name=fare-step
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=fare-step-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
base=/storage/ice1/8/7/kwalter35/fare-repro
export HOME="$base/home" HF_HOME="$base/huggingface" TORCH_HOME="$base/torch"
export XDG_CACHE_HOME="$base/cache" OMP_NUM_THREADS=2
shard="${1:-$base/datasets/imagenet/data/train-00000-of-00294.parquet}"
exec "$base/venv/bin/python" -u fare_step.py "$shard"
