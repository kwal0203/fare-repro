#!/usr/bin/env bash
#SBATCH --job-name=fare-L
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=fare-L-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export FARE_BASE="${FARE_BASE:-/storage/ice1/8/7/kwalter35/fare-repro}"
base="$FARE_BASE"
export FARE_PYTHON="$base/venv/bin/python"
export FARE_SCRATCH="$(dirname "$base")"
export HF_HOME="$base/huggingface" TORCH_HOME="$base/torch" UV_CACHE_DIR="$base/uv-cache"
export XDG_CACHE_HOME="$base/cache" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
case "${1:-}" in
  prepare)
    files=()
    for i in {5..24}; do
      printf -v file 'data/train-%05d-of-00294.parquet' "$i"
      files+=("$file")
    done
    uvx --from huggingface_hub hf download ILSVRC/imagenet-1k "${files[@]}" \
      --repo-type dataset --local-dir "$base/datasets/imagenet"
    exec "$FARE_PYTHON" fare_l.py check ;;
  check) exec "$FARE_PYTHON" fare_l.py check ;;
  submit)
    "$FARE_PYTHON" fare_l.py check
    job=$(sbatch --parsable fare_l.sbatch train)
    job=${job%%;*}
    echo "Training job ID: $job"
    echo "After evaluation run: bash fare_l.sbatch summary $job"
    exec bash fare_l.sbatch evaluate "$job" ;;
  train)
    : "${SLURM_JOB_ID:?Use bash fare_l.sbatch submit}"
    export HOME="$base/home"
    exec "$FARE_PYTHON" fare_l.py train "$SLURM_JOB_ID" ;;
  evaluate|summary)
    id=${2:-}
    if [[ "$1" == summary && -z "$id" ]]; then
      exec "$FARE_PYTHON" fare_l.py summary
    fi
    : "${id:?Supply training job ID}"
    [[ "$id" =~ ^[0-9]+$ ]] || exit 2
    export FARE_OUT="$base/results/L-$id"
    export FARE_CHECKPOINT="$FARE_OUT/visual.pt"
    if [[ "$1" == summary ]]; then
      exec "$FARE_PYTHON" fare_l.py summary "$id"
    fi
    dep=()
    if [[ ! -f "$FARE_CHECKPOINT" ]]; then dep=(--dependency="afterok:$id" --kill-on-invalid-dep=yes); fi
    echo "Evaluation array for L-$id"
    exec sbatch --export=ALL "${dep[@]}" --array="${3:-0-12%2}" --job-name=fare-L-eval fare14.sbatch ;;
  *) echo 'Usage: bash fare_l.sbatch prepare | check | submit | evaluate TRAIN_ID [ARRAY] | summary TRAIN_ID'; exit 2 ;;
esac
