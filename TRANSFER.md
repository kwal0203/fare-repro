# ViT-L/14 transfer pilot

## While RunPod trains

Use the existing fare-repro checkout on ICE. Keep the RunPod process running. Only commit the two scripts and this guide. Keep the weights, tokens, datasets and results outside Git.

On ICE, from the repository directory, check scratch space with `pace-quota`. Allow roughly 30 GB of extra space for the models, ImageNet validation shards and caches. Use the same HF account with ImageNet access. The preparation step downloads all 14 validation shards to select a uniform subset of 500 across 50,000 images. Network access is only needed during preparation. New dependencies are installed in the transfer-v1/packages directory on scratch. The existing venv supplies PyTorch, OpenCLIP, PyArrow and other dependencies.

```bash
git pull --ff-only
bash fare_transfer.sbatch prepare && bash fare_transfer.sbatch baseline
squeue -r -u "$USER"
```

Each submission creates three jobs. The four-image smoke test gates the 64-image LLaVA pilot. The 500-image encoder evaluation runs independently. The first four pilot images repeat the smoke test, so do not pool them. The command prints the smoke job ID. Inspect `transfer-JOBID.log` or use the following commands.

```bash
tail -n 12 transfer-*.log
bash fare_transfer.sbatch report
```

Pending entries are normal while the queue clears. Each completed job writes its own JSON. Repeating a job replaces its corresponding JSON on success. Preserve any results you need before reruns. Keep the same script version for both conditions.

## After training

On RunPod, confirm the final log includes the successful patch check and the RobustVLM output path. Confirm there is one intended checkpoint, and record its entire SHA256.

```bash
tail -n 15 /workspace/vitl-training.log
sha256sum /workspace/fare-data/results/vitl-full-*/robustvlm_visual.pt
```

In RunPod JupyterLab, navigate from /workspace to fare-data/results and enter the completed vitl-full directory. Download robustvlm_visual.pt to the laptop. Keep the volume until the transfer is verified. From the laptop, adjust the local path if needed and enter the same ICE SSH destination you normally use, including the username. Connect to the VPN as usual.

```bash
cd ~/Downloads
sha256sum robustvlm_visual.pt
read -rp "ICE SSH destination (user@host or alias): " ICE
scp robustvlm_visual.pt "$ICE:/storage/ice1/8/7/kwalter35/fare-repro/transfer-v1/robustvlm_visual.pt"
```

On ICE, in fare-repro, paste only the 64-character checksum from RunPod. The launcher verifies the copy before submission. It also checks the full encoder state dictionary at load time. Do not use the wrapped visual.pt or a ViT-B/32 checkpoint.

```bash
read -rp "RunPod SHA256: " HASH
bash fare_transfer.sbatch compare "$HASH"
```

When jobs finish, run `bash fare_transfer.sbatch report`. It prints means and paired differences and saves CSVs in /storage/ice1/8/7/kwalter35/fare-repro/transfer-v1. Keep the JSONs for per-image predictions and provenance. Stop the rented Pod when you have verified and backed up the checkpoint and no longer need its GPU.

## What is measured

- Both conditions use the same 224-pixel OpenCLIP preprocessing and ViT-L/14 architecture. The original encoder is the reference for the FARE condition. The LLaVA pilot passes 256 penultimate patch tokens of width 1,024 to the frozen projector and Vicuna. It bypasses the stock 336-pixel tower. The comparison controls for that change and does not measure stock LLaVA-1.5 performance.
- The pilot uses 64 fixed ImageNet validation photos. Each prompt asks for one of four labels, including three random distractors. Scoring takes the highest next-token logit among A/B/C/D. A single random-start, 10-step untargeted PGD attack uses cross-entropy over those four logits, radius 4/255 and step 1/255. The attack differentiates through the whole system and stops on misclassification. Report clean and surviving counts out of 64. This is a small, constrained-choice experiment, separate from COCO captioning and VQAv2. It cannot establish general multimodal robustness.
- The independent Table 14-style job uses the full 24-block encoder and unnormalised 768-dimensional projected features on all 500 images. It compares each model to the original clean embedding. A local single-start 100-step adaptive PGD implementation maximises squared Euclidean distance per image at 4/255. The clean input is also a candidate. The sample IDs and attack implementation may differ from the paper. Compare the original to 0.0 / 903.8 and FARE to 47.6 / 81.9 as references only. Investigate a large baseline mismatch before interpreting the FARE gap.
- This experiment does not train LLaVA or measure continual learning. All sampling uses seed 0 or deterministic per-image seeds. The full training run uses a reduced ImageNet subset. The pilot and distance study overlap and should not be treated as independent evidence.

[RobustVLM vision integration](https://github.com/chs20/RobustVLM/blob/63e0ef7ed901065763cc2834776b8e5dd2bfdd72/llava/model/multimodal_encoder/clip_encoder.py) · [LLaVA checkpoint](https://huggingface.co/llava-hf/llava-1.5-7b-hf) · [FARE paper](https://proceedings.mlr.press/v235/schlarmann24a.html)
