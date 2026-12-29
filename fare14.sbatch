#!/usr/bin/env bash
#SBATCH --job-name=fare14
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --array=0-13%2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=fare14-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
scratch="${FARE_SCRATCH:-${SCRATCH:-$HOME/scratch}}"
base="$(realpath "$scratch")/fare-repro"
py="${FARE_PYTHON:-$base/venv-torch28/bin/python}"
[[ -x "$py" ]] || { echo "Set FARE_PYTHON to your PyTorch 2.8 environment's python: $py unavailable"; exit 1; }
export HOME="$base/home" HF_HOME="$base/huggingface" XDG_CACHE_HOME="$base/cache" TORCH_HOME="$base/torch"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
out="${FARE_OUT:-$base/results/fare14}"
flags=(--root "$base/datasets/fare14" --out "$out")
if [[ -n "${FARE_CHECKPOINT:-}" ]]; then flags+=(--checkpoint "$FARE_CHECKPOINT"); fi
echo "Output directory: $out"
case "${1:-run}" in
  prepare) exec "$py" fare14.py prepare "${flags[@]}" --dataset "${2:-transfer}" ;;
  summary|list) exec "$py" fare14.py "$1" "${flags[@]}" ;;
  run|smoke) ;;
  *) echo "Use prepare, list, summary, run or smoke"; exit 2 ;;
esac
: "${SLURM_ARRAY_TASK_ID:?Submit using sbatch}"
datasets=(cifar10 stl10 cifar100 cars caltech101 pets flowers dtd eurosat aircraft pcam imagenet-r imagenet-sketch imagenet)
name="${datasets[$SLURM_ARRAY_TASK_ID]}"
if [[ "${1:-run}" == smoke ]]; then flags+=(--smoke "${2:-8}"); fi
exec "$py" fare14.py run "${flags[@]}" --dataset "$name" --device cuda \
    --clean-batch "${CLEAN_BATCH:-128}" --attack-batch "${ATTACK_BATCH:-50}"
