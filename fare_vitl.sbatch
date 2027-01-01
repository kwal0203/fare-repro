#!/usr/bin/env bash
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=vitl-bench
#SBATCH --output=vitl-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export FARE_BASE="${FARE_BASE:-/storage/ice1/8/7/kwalter35/fare-repro}"
base="$FARE_BASE"
export HOME="$base/home" HF_HOME="$base/huggingface" TORCH_HOME="$base/torch"
export XDG_CACHE_HOME="$base/cache" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
case "${1:-}" in
  prepare) exec "$base/venv/bin/python" fare_vitl.py prepare ;;
  bench) exec sbatch fare_vitl.sbatch run-bench ;;
  full) exec sbatch --mem=96G --time=16:00:00 --job-name=vitl-full fare_vitl.sbatch run-full ;;
  run-bench|run-full)
    : "${SLURM_JOB_ID:?Submit with bash fare_vitl.sbatch bench or full}"
    exec "$base/venv/bin/python" fare_vitl.py "${1#run-}" ;;
  *) echo "Usage: bash fare_vitl.sbatch prepare | bench | full"; exit 2 ;;
esac
