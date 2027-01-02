#!/usr/bin/env bash
#SBATCH --job-name=continual
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=continual-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export FARE_BASE="${FARE_BASE:-/storage/ice1/8/7/kwalter35/fare-repro}"
base="$FARE_BASE"
py="$base/venv/bin/python"
export HF_HOME="$base/huggingface" XDG_CACHE_HOME="$base/cache" TORCH_HOME="$base/torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
export PYTHONPATH="$base/transfer-v1/packages${PYTHONPATH:+:$PYTHONPATH}" PYTHONNOUSERSITE=1
case "${1:-}" in
 prepare|report) exec "$py" fare_continual.py "$1" ;;
 baseline|compare)
   test -s "$base/continual-v1/split.json" || { echo 'Run prepare first'; exit 1; }
   tag=original
   if [[ "$1" == compare ]]; then
      "$py" fare_transfer.py verify "${2:?Provide the RunPod SHA256}"
      tag=fare
   fi
   job=$(sbatch --parsable --time=00:30:00 --job-name="cl-test-$tag" fare_continual.sbatch smoke "$tag")
   job=${job%%;*}
   echo "Smoke job $job. See continual-$job.log"
   sbatch --dependency="afterok:$job" --kill-on-invalid-dep=yes --job-name="cl-$tag" fare_continual.sbatch full "$tag" ;;
 smoke|full)
   : "${SLURM_JOB_ID:?Submit with sbatch}"
   exec "$py" fare_continual.py "$1" "$2" ;;
 *) echo 'bash fare_continual.sbatch prepare | baseline | compare SHA256 | report'; exit 2 ;;
esac
