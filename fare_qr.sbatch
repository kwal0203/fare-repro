#!/usr/bin/env bash
#SBATCH --job-name=cl-qr
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=cl-qr-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export FARE_BASE="${FARE_BASE:-/storage/ice1/8/7/kwalter35/fare-repro}"
base="$FARE_BASE"
py="$base/venv/bin/python"
export HF_HOME="$base/huggingface" XDG_CACHE_HOME="$base/cache" TORCH_HOME="$base/torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
export PYTHONPATH="$base/transfer-v1/packages${PYTHONPATH:+:$PYTHONPATH}" PYTHONNOUSERSITE=1
case "${1:-}" in
 prepare|report) exec "$py" fare_qr.py "$1" ;;
 baseline|compare)
   tag=original
   indices=1,2
   if [[ "$1" == compare ]]; then
      tag=fare
      indices=0,1,2
      "$py" fare_transfer.py verify "${2:?Supply RunPod SHA256}"
   fi
   "$py" fare_qr.py check "$tag"
   sbatch --array="${indices}%2" --job-name="qr-$tag" fare_qr.sbatch run "$tag" ;;
 run)
   : "${SLURM_ARRAY_TASK_ID:?Submit via baseline or compare}"
   names=(P Q R)
   exec "$py" fare_qr.py "${names[$SLURM_ARRAY_TASK_ID]}" "$2" ;;
 *) echo 'bash fare_qr.sbatch prepare | baseline | compare SHA256 | report'; exit 2 ;;
esac
