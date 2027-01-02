#!/usr/bin/env bash
#SBATCH --job-name=cl-sweep
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=cl-sweep-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export FARE_BASE="${FARE_BASE:-/storage/ice1/8/7/kwalter35/fare-repro}"
base="$FARE_BASE"
py="$base/venv/bin/python"
export HF_HOME="$base/huggingface" XDG_CACHE_HOME="$base/cache" TORCH_HOME="$base/torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
export PYTHONPATH="$base/transfer-v1/packages${PYTHONPATH:+:$PYTHONPATH}" PYTHONNOUSERSITE=1
tag=${2:-original}
case "${1:-}" in
 submit)
   "$py" fare_cl_sweep.py check "$tag"
   sbatch --array=0-2%2 fare_cl_sweep.sbatch run "$tag" ;;
 run)
   names=(N O P)
   : "${SLURM_ARRAY_TASK_ID:?Use submit}"
   exec "$py" fare_cl_sweep.py "${names[$SLURM_ARRAY_TASK_ID]}" "$tag" ;;
 report) exec "$py" fare_cl_sweep.py report "$tag" ;;
 *) echo 'bash fare_cl_sweep.sbatch submit|report [original|fare]'; exit 2 ;;
esac
