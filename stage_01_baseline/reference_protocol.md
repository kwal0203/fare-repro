# Stage 1 · Original CLIP zero-shot evaluation

Step 1.1 is a source audit. No model or dataset evaluation has run. Use the
[paper v2](https://arxiv.org/pdf/2402.12336v2) §4.3 and Appendix B.10 for
coverage and Table 8 for the target. Use the
[RobustVLM snapshot](https://github.com/chs20/RobustVLM/tree/63e0ef7ed901065763cc2834776b8e5dd2bfdd72)
for implementation details. Paths below refer to that commit. The scripts
provide defaults but do not establish the exact Table 8 invocation.

| Published top-1 (%) | Clean | L∞ 2/255 | L∞ 4/255 |
|---|---:|---:|---:|
| ImageNet-1K validation | 62.2 | 0.0 | 0.0 |
| Mean of 13 transfer datasets | 64.1 | 0.0 | 0.0 |

Compute each dataset's top-1 accuracy independently. Average the 13
unrounded percentages with equal weights. Report ImageNet separately.
Report observed minus published in percentage points. Leave incomplete
aggregates unset and label smoke runs separately.

## Model and classification

- Use OpenCLIP `ViT-B-32`, pretrained `openai`, evaluation mode, FP32,
  AMP disabled. Freeze parameters and keep gradients available for attack
  inputs. The supplied `CLIP_benchmark/benchmark/models.txt` selects
  ViT-L/14. Override it for Table 8. No interpolation or visual checkpoint
  replacement in Stage 1.
- [OpenCLIP 2.19.0](https://pypi.org/project/open-clip-torch/2.19.0/)
  lists the expected SHA-256 for `ViT-B-32.pt` as
  `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`.
  Verify the downloaded file before evaluation.
- Format every English template with `c=classname`. Tokenize with OpenCLIP.
  L2-normalize each text embedding, average per class, then L2-normalize
  each mean. Stack in label order as columns of a 512 × C matrix.
  L2-normalize the projected image features and multiply by this matrix.
  Scale logits by 100 for the 13 datasets and by
  `model.logit_scale.exp()` for the separate ImageNet script. Positive
  scaling preserves argmax but affects cross-entropy gradients.
- For standard inputs, apply the OpenCLIP evaluation transform up to
  normalization (bicubic shorter edge 224, center crop 224, RGB, tensor).
  Attack these 224 × 224 pixels. CIFAR-10/100 and STL-10 instead use
  ToTensor at 32 × 32 and 96 × 96 respectively. Resize these tensors
  inside the forward pass with torchvision bicubic Resize(224),
  `antialias=None` under torchvision 0.15.2. Use the same path for clean.
- Constrain perturbed pixels to [0, 1] and the L∞ budget before any
  in-model resize. Normalize immediately before the encoder with RGB mean
  (0.48145466, 0.4578275, 0.40821073) and standard deviation
  (0.26862954, 0.26130258, 0.27577711).

See `CLIP_benchmark/clip_benchmark/` files `models/open_clip.py`,
`cli.py` lines 224–258 and `metrics/zeroshot_classification.py` lines
40–57 and 111–136. Compare `CLIP_eval/eval_utils.py` lines 30–61 and
`CLIP_eval/clip_robustbench.py` lines 60–69 and 209–233.

## Transfer datasets

Use the test split in `CLIP_benchmark/benchmark/datasets.txt` order.
The launchers under `CLIP_benchmark/bash/` resolve each Hugging Face
repository as `clip-benchmark/wds_` plus the ID below with the leading
`wds/` removed and remaining slashes replaced by hyphens.

| Dataset ID | English template key | Prompts per class |
|---|---|---:|
| wds/vtab/cifar10 | cifar10 | 18 |
| wds/stl10 | stl10 | 2 |
| wds/vtab/cifar100 | cifar100 | 18 |
| wds/cars | cars | 8 |
| wds/vtab/caltech101 | caltech101 | 34 |
| wds/vtab/pets | pets | 1 |
| wds/vtab/flowers | flowers | 1 |
| wds/vtab/dtd | dtd | 8 |
| wds/vtab/eurosat | eurosat | 3 |
| wds/fgvc_aircraft | fgvc_aircraft | 2 |
| wds/vtab/pcam | pcam | 2 |
| wds/imagenet-r | imagenet1k | 80 |
| wds/imagenet_sketch | imagenet1k | 80 |

The WebDataset loader reads integer `.cls` targets and nonempty lines of
`classnames.txt` in file order. Preserve that order. The outer builder
overwrites the shard repository's templates with the local
`datasets/en_zeroshot_classification_templates.json` selection. It looks
up the last ID component and falls back to `imagenet1k`. See
`CLIP_benchmark/clip_benchmark/datasets/builder.py` lines 78–90,
423–431 and 667–714.

### Sample identity

1. Pin each dataset revision before downloading. Record shard order,
   metadata hashes and split counts. The launchers point to mutable
   `main` branches, so historical revisions remain unknown.
2. Clean uses all test samples, no shuffle, launcher batch size 1,000.
   For robustness, seed Python, NumPy and Torch with 0. Use WebDataset
   `.shuffle(10000, initial=10000, rng=random.Random(0))` followed by
   `.batched(50)`, DataLoader batch_size=None, shuffle=False, four workers.
   Keep the first 1,000 emitted samples. The CLI explicitly requires
   batch size 50 because worker interleaving affects selection.
3. Preserve shard name and sample key before the reference loader's
   `.to_tuple()` drops them. Save ordered IDs with labels and revision.
   Check uniqueness, label bounds and repeatability before freezing the
   manifest. Replay it across both radii, subset clean and Stage 2.
   Changing compute batch size after selection may change attack RNG.

See `cli.py` lines 171–180 and 257–279 and
`metrics/zeroshot_classification.py` lines 137–159.

## ImageNet-1K

Use the 1,000 labels in `open_flamingo/eval/classification_utils.py`
(`IMAGENET_1K_CLASS_ID_TO_LABEL` in insertion order) and the 80
`imagenet1k` templates in `CLIP_eval/zeroshot-templates.json`. Verify
synset-to-index mapping against validation folders before scoring.

The separate `CLIP_eval/clip_robustbench.py` defaults to 5,000 images,
batch size 64 and `full_benchmark=False`. Its pinned RobustBench
[loader](https://github.com/RobustBench/robustbench/blob/e67e4225facde47be6a41ed78b576076e8b90cc5/robustbench/data.py#L146-L166)
caps evaluation at 5,000. Follow B.10 for counts.

- Clean requires a separate full validation loader for all 50,000 images.
- For robustness, use the first 1,000 entries of the pinned
  [ordered list](https://github.com/RobustBench/robustbench/blob/e67e4225facde47be6a41ed78b576076e8b90cc5/robustbench/helper_files/imagenet_test_image_ids.txt).
  This follows the unshuffled loader with n_examples=1000. The paper
  does not confirm the original IDs. The first 1,000 paths are unique.
  Their SHA-256 including LF after every line is
  `d807ff430ca59681cadafc9f1cab551a0e0e7cc28b87b43c7195abcf54f50359`.
  Also compute clean accuracy on this subset.

## Robustness protocol

Use the snapshot's bundled `autoattack/` in custom mode. Run separately
at each radius, converting pixel units to [0, 1] units exactly once.
The transfer launcher sets EPS=2 and needs a second invocation at 4.

| Order | Attack | Iterations per restart | Restarts |
|---|---|---:|---:|
| 1 | apgd-ce | 100 | 5 |
| 2 | apgd-t, targeted DLR | 100 | 1 per target, ranks 2–10 |

PCAM uses only the first row. Start with clean-correct examples and
attack only survivors. Divide final survivors by all 1,000 selected
examples. Use random starts (uniform noise normalized per image to
L∞ radius, then clipped), initial step 2ε, EOT 1 and rho 0.75.
The transfer CLI iteration argument is unused in the attack constructor.
Verify the effective defaults directly.

The wrapper uses wall-clock seeds when no attack seed is supplied.
For repeatability, explicitly set and log attack seed 0 as a reproduction
choice distinct from the sample seed. Record attack batch size too.

See `autoattack/autoattack.py` lines 12–50, 79–80 and 125–225 and
`autoattack/autopgd_base.py` lines 210–226, 296–301 and 590–693.

## Handoff to Step 1.2

The upstream `requirements.txt` pins torch 2.0.1, torchvision 0.15.2,
open-clip-torch 2.19.0, webdataset 0.2.48, NumPy 1.24.2 and Pillow 9.5.0.
The project currently requests Python 3.12 or newer. Test a separate
Python 3.11 environment for these older pins before changing the project.
Record hardware, precision and the resolved dependency lock.

Before full evaluation, compare a CIFAR-10 batch against the pinned code
for IDs, labels, prompts, prototypes, resized inputs and logits. Check
zero-radius prediction equality, finite nonzero input gradients on a
nontrivial batch, valid perturbation bounds and unchanged weights. Record
missing data explicitly. The source audit does not verify live dataset
metadata, historical sample identity or numerical parity.
