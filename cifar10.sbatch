#!/usr/bin/env bash
#SBATCH --job-name=clip-cifar10
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=clip-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
for file in pyproject.toml uv.lock verify_prototypes.py verify_preprocessing.py smoke_autoattack.py; do
    [[ -f "$file" ]] || { echo "Missing $file. Run from the project root."; exit 1; }
done
scratch="${FARE_SCRATCH:-${SCRATCH:-$HOME/scratch}}"
[[ -d "$scratch" && -w "$scratch" ]] || { echo "Set FARE_SCRATCH to an existing shared scratch directory."; exit 1; }
base="$(realpath "$scratch")/fare-repro"
export UV_CACHE_DIR="$base/uv-cache" UV_PYTHON_INSTALL_DIR="$base/python"
export UV_PROJECT_ENVIRONMENT="$base/venv" HF_HOME="$base/huggingface"
export TORCH_HOME="$base/torch" XDG_CACHE_HOME="$base/cache"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
mkdir -p "$base/datasets" "$base/cache/clip"
# OpenCLIP 2.19 uses ~/.cache/clip for OpenAI weights, independent of HF_HOME.
# Give this Python process a scratch HOME without changing the login shell.
mkdir -p "$base/home/.cache"
echo "Storage: $base"
py="$UV_PROJECT_ENVIRONMENT/bin/python"
if [[ ${1:-} == prepare ]]; then
    uv sync --locked --python 3.10 --extra gpu --extra eval
    if ! "$py" -c 'import torch; assert torch.version.cuda and tuple(map(int,torch.version.cuda.split("."))) >= (11,8)'; then
        uv pip install --python "$py" --no-deps --index-url https://download.pytorch.org/whl/cu118 \
            'torch==2.0.1+cu118' 'torchvision==0.15.2+cu118'
    fi
    HOME="$base/home" "$py" - "$base/datasets" <<'PY'
import sys, torch, torchvision, open_clip, autoattack, clip_benchmark
print("Torch", torch.__version__, "CUDA build", torch.version.cuda)
torchvision.datasets.CIFAR10(sys.argv[1], train=False, download=True)
open_clip.create_model("ViT-B-32", pretrained="openai", device="cpu")
print("Preparation complete")
PY
    exit 0
fi
: "${SLURM_JOB_ID:?Use sbatch cifar10.sbatch for GPU execution}"
[[ -x "$py" ]] || { echo "Run bash cifar10.sbatch prepare first"; exit 1; }
export HOME="$base/home"
out="$base/results/$SLURM_JOB_ID"
mkdir -p "$out"
echo "Results: $out"
"$py" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU visible to PyTorch")
print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)
print("CUDA check", torch.ones(1,device="cuda").sum().item())
PY
proto="$out/cifar10_prototypes.pt"
"$UV_PROJECT_ENVIRONMENT/bin/clip_benchmark" eval --model ViT-B-32 --pretrained openai \
    --dataset cifar10 --dataset_root "$base/datasets" --task zeroshot_classification \
    --batch_size 128 --num_workers 2 --no_amp --save_clf "$proto" --output "$out/cifar10.json"
args=(--device cuda --root "$base/datasets" --prototypes "$proto")
"$py" verify_prototypes.py "${args[@]}"
"$py" verify_preprocessing.py "${args[@]}" --samples 4
"$py" smoke_autoattack.py "${args[@]}" --samples 2 --output "$out/cifar10_smoke.json"
echo "Finished. Results: $out"
