#!/usr/bin/env bash
#SBATCH --job-name=fare-pilot
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=fare-pilot-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
base=/storage/ice1/8/7/kwalter35/fare-repro
py="$base/venv/bin/python"
export HOME="$base/home" HF_HOME="$base/huggingface" TORCH_HOME="$base/torch"
export XDG_CACHE_HOME="$base/cache" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
shard="${1:-$base/datasets/imagenet/data/train-00000-of-00294.parquet}"
run="$base/results/pilot-$SLURM_JOB_ID"
orig="$base/results/fare14/full"
echo "Pilot directory: $run"
mkdir -p "$run/full/samples"
cp "$orig/samples/cifar10.json" "$run/full/samples/"
"$py" fare_train.py "$shard" "$run"
"$py" fare14.py run --dataset cifar10 --device cuda --root "$base/datasets/fare14" \
    --checkpoint "$run/visual.pt" --out "$run" --attack-batch 50
"$py" - "$orig/original/cifar10.json" "$run/full/fare4/cifar10.json" <<'PY'
import json, sys
from pathlib import Path
base, pilot = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
if base["sample_hash"] != pilot["sample_hash"]:
    raise RuntimeError("Attack samples differ from baseline")
print("CIFAR-10, original -> pilot")
for key in ("clean_pct","subset_clean_pct","robust2_pct","robust4_pct"):
    print(f"{key}: {base[key]:.3f}% -> {pilot[key]:.3f}% ({pilot[key]-base[key]:+.3f} pp)")
PY
