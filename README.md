# FARE reproduction

Use Python 3.11 and uv (tested with 0.9.21). The CPU and GPU extras are
mutually exclusive and share `uv.lock`. Run commands from the project root.
Keep the selected extra on every `uv run` and `uv sync` command so uv
keeps the intended PyTorch build installed.

## Local CPU

```bash
uv sync --locked --extra cpu
uv run --locked --extra cpu python stage_01_baseline/scripts/check_environment.py cpu
```

## H100 or H200 server

On a Linux x86_64 GPU node with a compatible NVIDIA driver, run the
following from the same checkout revision. The GPU extra selects PyTorch
2.0.1 and torchvision 0.15.2 built for CUDA 11.8.

```bash
nvidia-smi
uv sync --locked --extra gpu
uv run --locked --extra gpu python stage_01_baseline/scripts/check_environment.py gpu
```

The check uses the first visible GPU and fails if CUDA is unavailable.
It exercises imports, tokenization, resize, matrix multiplication and
input gradients without downloading model weights or datasets. Repeat
on each GPU type before running benchmarks.

## Reference code

For comparison with the [reference protocol](stage_01_baseline/reference_protocol.md),
use the authors' AutoAttack and CLIP benchmark from the sibling RobustVLM
clone. Set these paths in each shell or job that needs the reference code.

```bash
export ROBUSTVLM_ROOT="$(realpath ../RobustVLM)"
git -C "$ROBUSTVLM_ROOT" rev-parse HEAD
export PYTHONPATH="$ROBUSTVLM_ROOT:$ROBUSTVLM_ROOT/CLIP_benchmark${PYTHONPATH:+:$PYTHONPATH}"
```

Expected commit is `63e0ef7ed901065763cc2834776b8e5dd2bfdd72`.
