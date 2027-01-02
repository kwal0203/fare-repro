# Does a robust visual encoder help LLaVA retain robustness after sequential adaptation?

This exploratory pilot uses the existing ICE transfer environment and the same frozen LLaVA language model. Run from the repository root after the original transfer setup. Keep fare_transfer.py unchanged.

## Run on ICE

```bash
git pull --ff-only
bash fare_continual.sbatch prepare
bash fare_continual.sbatch baseline
squeue -u "$USER"
```

Preparation reads the cached validation shards offline. Each submission runs a separate short smoke test, then a full job on success. Inspect continual-JOBID.log for each job. Use the SHA256 calculated on RunPod after copying robustvlm_visual.pt into transfer-v1 on ICE.

```bash
bash fare_continual.sbatch compare YOUR_RUNPOD_SHA256
bash fare_continual.sbatch report
```

The transfer evaluation remains separate. Run bash fare_transfer.sbatch compare with the same SHA256 to complete that paired study. The continual jobs do not depend on its scores.

Results go under $FARE_BASE/continual-v1. Each encoder has three adapter checkpoints, individual predictions and mean patch representations. If interrupted, resubmit the same command after the job exits. It reuses saved checkpoints and completed evaluations. Avoid simultaneous writers for the same tag. A pending report can also mean an incomplete or failed job. Check Slurm logs.

## Design

- Custom split of ImageNet validation, excluding the 500 prior transfer IDs. This repurposes validation images for adaptation and invalidates any claim of an untouched full validation set for these adapted models. Keep these experiments separate from Table 8.
- Task A covers Beagle, Golden Retriever, Labrador Retriever and German Shepherd Dog. Task B covers fire, garbage, pickup and tow trucks. Each class has 24 training and 16 test examples. Each randomized option order occurs with all four correct answers in a round. A constant gray input must yield 25% by construction. This is a sanity check for text-only cues on these new tasks.
- Compare the original and your own FARE ViT-L/14, frozen throughout. Use the existing transfer script's 224px penultimate patch features, projector and four letter logits. Train a rank-8 additive update to the second projector linear layer with zero initial output. Carry weights from A into B. One clean supervised pass per task, four examples per update, 24 updates, AdamW at 0.0001 with no weight decay, fresh optimizer per task. No replay.
- Evaluate both tasks initially, after A and after B on fixed examples. Robust accuracy requires clean correctness and survival of a single random-start end-to-end PGD-10 attack at 4/255 with step 1/255. Smoke uses four examples per split per task and two attack steps. Smoke weights are separate.
- A forgetting equals A accuracy after A minus A accuracy after B. Positive means a drop. B gain equals B accuracy after B minus B accuracy after A. Check A improved from initial and B actually learned before interpreting retention. Each test image moves accuracy by 1.5625 percentage points.
- Linear CKA compares centered mean-pooled clean projected patch features against the initial checkpoint for the same encoder and task. It measures representation similarity, not accuracy. With one seed, one task order and 64 test examples per task, treat differences as exploratory. This is an extension, not an official FARE benchmark.
