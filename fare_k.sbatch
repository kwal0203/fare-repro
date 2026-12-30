#!/usr/bin/env bash
#SBATCH --job-name=fare-K
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=fare-K-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export FARE_BASE="${FARE_BASE:-/storage/ice1/8/7/kwalter35/fare-repro}"
base="$FARE_BASE"
export FARE_PYTHON="$base/venv/bin/python"
export FARE_SCRATCH="$(dirname "$base")"
export HF_HOME="$base/huggingface" TORCH_HOME="$base/torch" UV_CACHE_DIR="$base/uv-cache"
export XDG_CACHE_HOME="$base/cache" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
case "${1:-}" in
  check) exec "$FARE_PYTHON" fare_k.py check ;;
  submit)
    "$FARE_PYTHON" fare_k.py check
    job=$(sbatch --parsable fare_k.sbatch train)
    job=${job%%;*}
    echo "Training job ID: $job"
    echo "After evaluation run: bash fare_k.sbatch summary $job"
    exec bash fare_k.sbatch evaluate "$job" ;;
  train)
    : "${SLURM_JOB_ID:?Use bash fare_k.sbatch submit}"
    export HOME="$base/home"
    exec "$FARE_PYTHON" fare_k.py train "$SLURM_JOB_ID" ;;
  evaluate|summary)
    id=${2:-}
    if [[ "$1" == summary && -z "$id" ]]; then
      exec "$FARE_PYTHON" fare_k.py summary
    fi
    : "${id:?Supply training job ID}"
    [[ "$id" =~ ^[0-9]+$ ]] || exit 2
    export FARE_OUT="$base/results/K-$id"
    export FARE_CHECKPOINT="$FARE_OUT/visual.pt"
    if [[ "$1" == summary ]]; then
      exec "$FARE_PYTHON" fare_k.py summary "$id"
    fi
    dep=()
    if [[ ! -f "$FARE_CHECKPOINT" ]]; then dep=(--dependency="afterok:$id" --kill-on-invalid-dep=yes); fi
    echo "Evaluation array for K-$id"
    exec sbatch --export=ALL "${dep[@]}" --array="${3:-0-12%2}" --job-name=fare-K-eval fare14.sbatch ;;
  *) echo 'Usage: bash fare_k.sbatch check | submit | evaluate TRAIN_ID [ARRAY] | summary TRAIN_ID'; exit 2 ;;
esac
