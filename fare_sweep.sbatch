#!/usr/bin/env bash
#SBATCH --job-name=fare-sweep
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --array=0-3%2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=fare-sweep-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
base=/storage/ice1/8/7/kwalter35/fare-repro
py="$base/venv/bin/python"
pilot="$base/results/pilot-8060868"
export HOME="$base/home" HF_HOME="$base/huggingface" TORCH_HOME="$base/torch"
export XDG_CACHE_HOME="$base/cache" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
if [[ ${1:-} == summary ]]; then
    id=${2:?Use bash fare_sweep.sbatch summary ARRAY_JOB_ID}
    [[ "$id" =~ ^[0-9]+$ ]] || exit 2
    exec "$py" fare_sweep.py summary "$base" "$pilot" "$base/results/sweep-$id"
fi
names=(B C D E)
name="${names[$SLURM_ARRAY_TASK_ID]}"
root="$base/results/sweep-$SLURM_ARRAY_JOB_ID"
out="$root/$name"
echo "Experiment $name: $out"
mkdir -p "$out/full/samples"
cp "$pilot/full/samples/cifar10.json" "$out/full/samples/"
"$py" fare_sweep.py "$name" "$base" "$pilot" "$root"
"$py" fare14.py run --dataset cifar10 --device cuda --root "$base/datasets/fare14" \
    --checkpoint "$out/visual.pt" --out "$out" --attack-batch 50
