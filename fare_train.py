"""Single-shard FARE pilot. Keep the frozen CLIP targets unnormalised."""
import argparse
import copy
import io
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image
from torchvision import transforms as T


def read_rows(path, preprocess, n, holdout, seed):
    pf = pq.ParquetFile(path)
    ids = random.Random(seed).sample(range(pf.metadata.num_rows), n + holdout)
    selected = set(ids)
    images = {}
    i = 0
    for batch in pf.iter_batches(batch_size=64, columns=["image"]):
        for row in batch.column(0):
            if i in selected:
                data = row.as_py()
                raw = data["bytes"] if isinstance(data, dict) else data
                with Image.open(io.BytesIO(raw)) as im:
                    images[i] = preprocess(im.convert("RGB"))
            i += 1
    return ids, torch.stack([images[j] for j in ids])


def distance(pred, target):
    return (pred - target).square().sum(1).mean()


def pgd(student, normalize, x, target):
    eps = 4 / 255
    delta = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1) - x
    velocity = torch.zeros_like(x)
    for _ in range(10):
        delta.requires_grad_(True)
        loss = distance(student(normalize(x + delta)), target)
        grad, = torch.autograd.grad(loss, delta)
        if not torch.isfinite(grad).all() or not grad.any():
            raise RuntimeError("Invalid pixel gradients")
        with torch.no_grad():
            velocity = (0.9 * velocity + grad.sign()).sign()
            delta = (delta + velocity / 255).clamp(-eps, eps)
            delta = (x + delta).clamp(0, 1) - x
    adv = (x + delta).detach()
    if not (adv.min() >= 0 and adv.max() <= 1 and (adv-x).abs().max() <= eps + 1e-6):
        raise RuntimeError("Invalid PGD perturbation")
    return adv


def train(teacher, normalize, images, ids, args):
    teacher.eval().requires_grad_(False)
    student = copy.deepcopy(teacher).requires_grad_(True)
    device = next(teacher.parameters()).device
    opt = torch.optim.AdamW(student.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=1e-4)
    report = dict(shard=str(args.shard), seed=args.seed, train_ids=ids[:args.n],
                  holdout_ids=ids[args.n:], batch_size=args.batch, epochs=args.epochs,
                  lr=1e-5, pgd_steps=10, epsilon=4/255, step_size=1/255, history=[])
    args.out.mkdir(parents=True, exist_ok=True)

    def validate(epoch):
        student.eval()
        clean = attack = 0.
        # Matched random starts, fresh adversarial examples against each new model.
        torch.manual_seed(args.seed + 10000)
        for x in images[args.n:].split(args.batch):
            x = x.to(device)
            with torch.no_grad():
                target = teacher(normalize(x))
                clean += len(x)*distance(student(normalize(x)), target).item()
            adv = pgd(student, normalize, x, target)
            with torch.no_grad():
                attack += len(x)*distance(student(normalize(adv)), target).item()
        result = dict(epoch=epoch, clean_l2_squared=clean/args.holdout,
                      pgd_l2_squared=attack/args.holdout)
        print("Held out:", result, flush=True)
        return result

    report["history"].append(validate(0))
    for epoch in range(1, args.epochs+1):
        student.train()
        torch.manual_seed(args.seed + epoch)
        total = 0.
        for step, idx in enumerate(torch.randperm(args.n).split(args.batch), 1):
            x = images[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                target = teacher(normalize(x))
            adv = pgd(student, normalize, x, target)
            loss = distance(student(normalize(adv)), target)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(student.parameters(), float("inf"),
                                                  error_if_nonfinite=True)
            if norm.item() == 0:
                raise RuntimeError("Zero weight gradient")
            opt.step()
            total += len(x)*loss.item()
            print(f"Epoch {epoch} step {step} loss {loss.item():.4f}", flush=True)
        row = validate(epoch)
        row["training_loss"] = total/args.n
        report["history"].append(row)
        tmp = args.out/"visual.tmp"
        torch.save({"vision_encoder_state_dict": student.state_dict()}, tmp)
        tmp.replace(args.out/"visual.pt")
        (args.out/"training.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("Saved", args.out/"visual.pt")


def main():
    import open_clip
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shard", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--holdout", type=int, default=128)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if min(args.n, args.holdout, args.batch, args.epochs) < 1:
        p.error("Counts must be positive")
    torch.manual_seed(args.seed)
    print(torch.cuda.get_device_name(), torch.__version__)
    model, _, prep = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device="cpu")
    ids, images = read_rows(args.shard, T.Compose(prep.transforms[:-1]),
                            args.n, args.holdout, args.seed)
    print("Loaded", tuple(images.shape))
    train(model.visual.float().cuda(), prep.transforms[-1], images, ids, args)


if __name__ == "__main__":
    main()
