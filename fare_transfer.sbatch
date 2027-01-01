#!/usr/bin/env bash
#SBATCH --job-name=transfer
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=transfer-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export FARE_BASE="${FARE_BASE:-/storage/ice1/8/7/kwalter35/fare-repro}"
base="$FARE_BASE"
root="$base/transfer-v1"
py="$base/venv/bin/python"
export HF_HOME="$base/huggingface" XDG_CACHE_HOME="$base/cache" TORCH_HOME="$base/torch"
export HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_ETAG_TIMEOUT=60
export UV_CACHE_DIR="$base/uv-cache" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
export PYTHONPATH="$root/packages${PYTHONPATH:+:$PYTHONPATH}" PYTHONNOUSERSITE=1
case "${1:-}" in
 prepare)
   mkdir -p "$root/packages"
   uv pip install --python "$py" --target "$root/packages" --no-deps \
      transformers==4.49.0 tokenizers==0.21.1 huggingface-hub==0.29.3 \
      safetensors==0.5.3 timm==1.0.15 sentencepiece==0.2.0
   "$py" -c 'import open_clip, torch, pyarrow; from transformers import LlavaForConditionalGeneration'
   exec "$py" fare_transfer.py prepare ;;
 baseline|compare)
   test -s "$root/ready.json" || { echo "Run prepare first"; exit 1; }
   tag=original
   if [[ "$1" == compare ]]; then
     "$py" fare_transfer.py verify "${2:?Supply the SHA256 from RunPod}"
     tag=fare
   fi
   smoke=$(sbatch --parsable --job-name="smoke-$tag" --time=00:30:00 fare_transfer.sbatch run smoke "$tag")
   smoke=${smoke%%;*}
   echo "Smoke job $smoke. See transfer-$smoke.log"
   sbatch --dependency="afterok:$smoke" --kill-on-invalid-dep=yes --job-name="pilot-$tag" fare_transfer.sbatch run pilot "$tag"
   sbatch --job-name="table-$tag" --time=03:00:00 fare_transfer.sbatch run table "$tag" ;;
 run)
   : "${SLURM_JOB_ID:?Submit from login node}"
   export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
   exec "$py" fare_transfer.py "$2" "$3" ;;
 report) exec "$py" fare_transfer.py report ;;
 *) echo 'bash fare_transfer.sbatch prepare | baseline | compare SHA256 | report'; exit 2 ;;
esac
