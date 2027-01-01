#!/usr/bin/env bash
# Run from the fare-repro checkout. Only "fingerprint" runs on ICE.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-help}
export BASE_DIR="${POD_DATA:-/workspace/fare-data}"
export FARE_BASE="$BASE_DIR"
export HF_HOME="$BASE_DIR/hf" UV_CACHE_DIR="$BASE_DIR/uv-cache"
export UV_PYTHON_INSTALL_DIR="$BASE_DIR/python" OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
export UV_LINK_MODE=copy
py="$BASE_DIR/venv/bin/python"
case "$mode" in
 fingerprint)
  python3 - "${2:-/storage/ice1/8/7/kwalter35/fare-repro/results/L-8094149/training.json}" <<'PY'
import hashlib, json, sys
with open(sys.argv[1]) as f: d=json.load(f)
print(hashlib.sha256(json.dumps([d[k] for k in ('seed','train_ids','holdout_ids')],separators=(',',':')).encode()).hexdigest())
PY
  exit ;;
 setup)
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  df -h /workspace
  mkdir -p "$BASE_DIR"
  if ! command -v uv >/dev/null; then python -m pip install uv; fi
  if [[ ! -x "$py" ]]; then uv venv --python 3.11 "$BASE_DIR/venv"; fi
  uv pip install --python "$py" torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python "$py" torch==2.8.0 torchvision==0.23.0 open-clip-torch==2.19.0 timm==0.6.13 numpy==1.26.4 pillow==11.3.0 pyarrow==18.1.0 huggingface-hub==0.34.4
  uv pip freeze --python "$py" > "$BASE_DIR/packages.txt"
  "$py" -c 'import torch,open_clip,pyarrow; print(torch.__version__,torch.cuda.get_device_name(0)); assert torch.version.cuda=="12.8"'
  exit ;;
 prepare|prepare-full|bench|full) ;;
 *) echo "Usage: bash runpod_vitl.sh setup | prepare | bench | fingerprint | prepare-full ICE_HASH | full"; exit 2 ;;
esac
[[ -x "$py" ]] || { echo "Run setup first"; exit 1; }
export SLURM_JOB_ID="pod-$(date -u +%Y%m%d-%H%M%S)-$$"
if [[ "$mode" == prepare* ]]; then
 "$py" - "$mode" "${2:-}" <<'PY'
import os, sys, random, json, getpass, hashlib, re
from pathlib import Path
import pyarrow.parquet as pq
from fare_j import split, BASE, check
from huggingface_hub import HfApi, hf_hub_download
import fare_vitl as v
full = sys.argv[1]=='prepare-full'
expected=sys.argv[2]
if full: check(re.fullmatch('[0-9a-f]{64}',expected),'Supply the ICE split fingerprint')
root=BASE/'imagenet'
root.mkdir(parents=True,exist_ok=True)
repo='ILSVRC/imagenet-1k'
revision=root/'revision.txt'
paths=[root/f'data/train-{i:05d}-of-00294.parquet' for i in range(25)]
needed=paths if full else paths[:1]
if not revision.exists() or any(not p.exists() for p in needed):
    token=os.getenv('HF_TOKEN') or getpass.getpass('Hugging Face read token (ImageNet access required): ')
    if not revision.exists():
        revision.write_text(HfApi().dataset_info(repo,token=token).sha)
    for p in needed:
        hf_hub_download(repo,filename=p.relative_to(root).as_posix(),repo_type='dataset',
            revision=revision.read_text().strip(),local_dir=str(root),token=token)
    del token
sizes=[pq.ParquetFile(p).metadata.num_rows for p in needed]
check(sizes[0]==4358,'Unexpected first shard size')
# Reproduce the seed-0 pilot and E ordering, then J and L using their original algorithms.
seed=0
pilot=random.Random(seed).sample(range(sizes[0]),1128)
extra=sorted(set(range(sizes[0]))-set(pilot))
random.Random(seed).shuffle(extra)
g=dict(seed=seed,train_ids=pilot[:1000]+extra,holdout_ids=pilot[1000:],updates=1330,epochs=10,batch_size=32,lr=1e-5)
if full:
    ids,hold=split(g,sizes[:5])
    pool=[(i,r) for i in range(5,25) for r in range(sizes[i])]
    ids.extend(random.Random(seed).sample(pool,85120))
    stamp=hashlib.sha256(json.dumps([seed,ids,hold],separators=(',',':')).encode()).hexdigest()
    check(stamp==expected,f'Split differs from ICE. Reconstructed {stamp}')
    ref=dict(seed=seed,train_ids=ids,holdout_ids=hold,shards=list(map(str,paths)),updates=6650,
             epochs=2,batch_size=32,lr=1e-5,revision=revision.read_text(),split_sha256=stamp)
    v.REFERENCE.parent.mkdir(parents=True,exist_ok=True)
    v.REFERENCE.write_text(json.dumps(ref))
else:
    # Store only the actual 3200 timing rows, never fabricate the other shards.
    sample=[(0,r) for r in g['train_ids'][:3200]]
    (BASE/'bench.json').write_text(json.dumps(dict(seed=seed,shard=str(paths[0]),sample=sample,revision=revision.read_text())))
    v.split=lambda: None  # prepare() only needs to cache and verify OpenAI weights here.
v.prepare()
print('Prepared',len(needed),'shards. Revision',revision.read_text())
PY
 exit
fi
mkdir -p "$BASE_DIR/results"
log="$BASE_DIR/results/$mode-$SLURM_JOB_ID.log"
echo "Log: $log"
"$py" - "$mode" <<'PY' 2>&1 | tee "$log"
import sys,os
import fare_vitl as v
from fare_j import BASE,check,read
from pathlib import Path
if sys.argv[1]=='bench':
    v.REFERENCE=BASE/'bench.json'
    ref=read(v.REFERENCE)
    sample=list(map(tuple,ref['sample']))
    paths=[Path(ref['shard'])]
    check(len(set(sample))==v.STEPS*v.BATCH and paths[0].is_file(),'Run prepare')
    v.split=lambda: (ref,paths,sample,[],sample)
    v.run(False)
else:
    check(v.REFERENCE.exists() and read(v.REFERENCE).get('split_sha256'),'Run prepare-full ICE_HASH first')
    for f in ('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        if Path(f).exists():
            limit=Path(f).read_text().strip()
            check(not limit.isdigit() or int(limit)>=80*1024**3,'Insufficient host RAM for full run')
    v.run(True)
PY
