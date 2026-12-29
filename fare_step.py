"""One FARE-4 implementation check, not a full training schedule.
Reference: chs20/RobustVLM train/{adversarial_training_clip,pgd_train}.py.
"""
import argparse
import copy
import io
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image
from torchvision import transforms as T


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def load_images(path, transform, count=32):
    shard = pq.ParquetFile(path)
    batch = next(shard.iter_batches(batch_size=count, columns=["image"]))
    images = []
    for row in batch.column(0).to_pylist():
        raw = row["bytes"] if isinstance(row, dict) else row
        require(raw is not None, "Image bytes missing in Parquet row")
        with Image.open(io.BytesIO(raw)) as im:
            images.append(transform(im.convert("RGB")))
    require(len(images) == count, f"Expected {count} images")
    return torch.stack(images)


def check_step(teacher, normalize, x):
    teacher.eval().requires_grad_(False)
    student = copy.deepcopy(teacher).requires_grad_(True).train()
    # Fixed LR for one diagnostic step. Paper AdamW betas, no scheduler.
    opt = torch.optim.AdamW(student.parameters(), lr=1e-5, betas=(0.9, 0.95),
                            weight_decay=1e-4)
    require(x.min() >= 0 and x.max() <= 1, "Expected pixels in [0,1]")
    with torch.no_grad():
        target = teacher(normalize(x))
        require(target.shape == (len(x), 512), "Expected ViT-B/32 embeddings")
        print("Images", tuple(x.shape), "Embeddings", tuple(target.shape))

    def loss(pixels):
        # Sum over embedding dimensions, mean over images.
        return (student(normalize(pixels)) - target).square().sum(1).mean()

    with torch.no_grad():
        clean = loss(x).item()
        print("Initial clean loss", clean)
        torch.testing.assert_close(student(normalize(x)), target, atol=1e-5, rtol=1e-5)
    eps = 4 / 255
    delta = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1) - x
    velocity = torch.zeros_like(x)
    for i in range(10):
        delta.requires_grad_(True)
        objective = loss(x + delta)
        if i == 0:
            start = objective.item()
        grad, = torch.autograd.grad(objective, delta)
        require(torch.isfinite(grad).all() and (grad.flatten(1).norm(dim=1) > 0).all(),
                f"Invalid input gradient at PGD step {i+1}")
        with torch.no_grad():
            velocity = (0.9 * velocity + grad.sign()).sign()
            delta = (delta + velocity / 255).clamp(-eps, eps)
            delta = (x + delta).clamp(0, 1) - x

    adv = (x + delta).detach()
    bound = (adv - x).abs().max().item()
    require(bound <= eps + 1e-6 and adv.min() >= 0 and adv.max() <= 1,
            "Invalid adversarial pixels")
    opt.zero_grad(set_to_none=True)
    before = loss(adv)
    print("Random-start loss", start, "PGD-10 loss", before.item(), "max Linf", bound)
    require(before.item() > start, "Attack failed to increase mean loss")
    before.backward()
    norm = torch.nn.utils.clip_grad_norm_(student.parameters(), float("inf"),
                                          error_if_nonfinite=True)
    require(norm.item() > 0, "Zero parameter gradient")
    opt.step()
    with torch.no_grad():
        after = loss(adv)
        require(torch.isfinite(after), "Nonfinite post-update loss")
        torch.testing.assert_close(teacher(normalize(x)), target, atol=1e-5, rtol=1e-5)
        require(all(p.grad is None for p in teacher.parameters()), "Teacher has gradients")
        change = max((s - t).abs().max().item()
                     for s,t in zip(student.parameters(), teacher.parameters()))
        require(change > 0, "No student update")
        print("Parameter gradient norm", norm.item(), "max weight change", change)
        print("Same adversarial batch before/after", before.item(), after.item())
        if after >= before:
            print("REVIEW: fixed-batch loss did not decrease. Inspect step size.")
        print("PASS: input gradients, perturbation bounds, frozen teacher and student update")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    args = parser.parse_args()
    import open_clip
    torch.manual_seed(0)
    print("GPU", torch.cuda.get_device_name(0), "PyTorch", torch.__version__)
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device="cpu")
    x = load_images(args.shard, T.Compose(preprocess.transforms[:-1]))
    check_step(model.visual.float().cuda(), preprocess.transforms[-1], x.cuda())


if __name__ == "__main__":
    main()
