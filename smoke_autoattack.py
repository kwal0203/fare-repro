"""CPU sanity check for FARE CIFAR-10. Run beside verify_preprocessing.py."""
import argparse
import json
from pathlib import Path
import torch
from autoattack import AutoAttack
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor
from verify_preprocessing import CIFARClip


@torch.no_grad()
def predict(net, x):
    scores = net(x)
    if not torch.isfinite(scores).all():
        raise RuntimeError("Non-finite logits")
    return scores.argmax(1)


def evaluate(net, x, y, ids):
    steps = 100
    clean = predict(net, x)
    correct = clean.eq(y)
    n = len(ids)
    print(f"Test IDs {ids}, clean {correct.sum().item()}/{n}", flush=True)
    if not correct.any():
        raise RuntimeError("No clean-correct images to attack. Increase --samples.")
    report = dict(ids=ids, labels=y.tolist(), clean_predictions=clean.tolist(),
                  clean_accuracy_pct=100 * correct.sum().item()/n, steps=steps, seed=0)
    for radius in (2, 4):
        eps = radius / 255
        aa = AutoAttack(net, norm="Linf", eps=eps, version="standard",
                        device="cpu", seed=0, verbose=False)
        if aa.apgd.n_iter != steps or aa.apgd_targeted.n_iter != steps:
            raise RuntimeError("Unexpected AutoAttack iteration defaults")
        robust = correct.clone()
        row = {}
        # Run independently so both code paths are exercised even if CE fools all.
        for attack in ("apgd-ce", "apgd-t"):
            print(f"{radius}/255  {attack} running...", flush=True)
            aa.attacks_to_run = [attack]
            adv = aa.run_standard_evaluation(x.clone(), y.clone(), bs=n).detach()
            delta = (adv - x).abs().flatten(1).amax(1)
            if (adv.shape != x.shape or not torch.isfinite(adv).all()
                    or adv.min() < 0 or adv.max() > 1 or delta.max() > eps + 1e-6):
                raise RuntimeError(f"Invalid adversarial pixels for {attack}")
            pred = predict(net, adv)
            robust &= pred.eq(y)
            fooled = (correct & pred.ne(y)).sum().item()
            print(f"  Fooled {fooled}/{correct.sum().item()} clean-correct images", flush=True)
            row[attack] = dict(predictions=pred.tolist(), linf=delta.tolist())
        count = robust.sum().item()
        row.update(robust=robust.tolist(), robust_accuracy_pct=100 * count/n)
        report[f"{radius}/255"] = row
        print(f"Robust at {radius}/255: {count}/{n} ({100*count/n:.2f}%)", flush=True)
    return report


def main():
    import open_clip
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=int, default=2, help="First N test images, one CPU batch")
    p.add_argument("--root", default="datasets")
    p.add_argument("--prototypes", default="results/cifar10_prototypes.pt")
    p.add_argument("--output", type=Path, default=Path("results/cifar10_smoke.json"))
    args = p.parse_args()
    if not 1 <= args.samples <= 16:
        p.error("Use 1 to 16 images for this small single-batch test.")
    ds = CIFAR10(root=args.root, train=False, download=False, transform=ToTensor())
    ids = list(range(args.samples))
    images, labels = zip(*(ds[i] for i in ids))
    x, y = torch.stack(images), torch.tensor(labels)
    weights = torch.load(args.prototypes, map_location="cpu", weights_only=True).float()
    if weights.shape != (512, 10):
        raise ValueError("Expected a [512,10] prototype matrix")
    torch.testing.assert_close(weights.norm(dim=0), torch.ones(10), atol=1e-5, rtol=1e-5)
    model, _, prep = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device="cpu")
    net = CIFARClip(model.float(), weights, prep.transforms[-1]).eval()
    results = evaluate(net, x, y, ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print("Saved", args.output)


if __name__ == "__main__":
    main()
