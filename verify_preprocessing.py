"""Check FARE CIFAR-10 preprocessing on CPU or CUDA from the fare-repro project root.

Reference: chs20/RobustVLM, CLIP_benchmark/clip_benchmark/cli.py
and metrics/zeroshot_classification.py. This is a smoke test, not AutoAttack.
"""
import argparse
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import datasets, transforms as T


def select_device(parser):
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "gpu"), default="auto",
                        help="auto selects CUDA when available, otherwise CPU")
    args = parser.parse_args()
    use_cuda = args.device in ("cuda", "gpu") or (
        args.device == "auto" and torch.cuda.is_available())
    if use_cuda and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable. Check your GPU allocation and PyTorch build.")
    device = torch.device("cuda" if use_cuda else "cpu")
    print("Device:", torch.cuda.get_device_name(0) if use_cuda else "cpu", flush=True)
    return args, device


class CIFARClip(nn.Module):
    """Accept raw RGB tensors in [0,1], keeping the resize in the gradient path."""
    def __init__(self, model, prototypes, normalize):
        super().__init__()
        self.model = model.requires_grad_(False)
        self.register_buffer("prototypes", prototypes.detach())
        self.resize = T.Resize(224, interpolation=T.InterpolationMode.BICUBIC,
                               antialias=None)
        self.normalize = normalize

    def forward(self, x):
        # Constrain native pixels before calling this function. FARE does
        # not clamp the bicubic interpolation overshoot after resizing.
        features = self.model.encode_image(self.normalize(self.resize(x)))
        return (100.0 * F.normalize(features, dim=-1)) @ self.prototypes


def project(x, delta, eps):
    return (x + delta.clamp(-eps, eps)).clamp(0, 1)


def check(net, x, y):
    if x.shape[1:] != (3, 32, 32) or not (x.min() >= 0 and x.max() <= 1):
        raise ValueError("Expected native CIFAR-10 RGB pixels in [0,1].")
    with torch.no_grad():
        # Independent clean path, using OpenAI CLIP's RGB statistics.
        resized = F.interpolate(x, (224, 224), mode="bicubic",
                                align_corners=False, antialias=False)
        mean = x.new_tensor([0.48145466, 0.4578275, 0.40821073])[None, :, None, None]
        std = x.new_tensor([0.26862954, 0.26130258, 0.27577711])[None, :, None, None]
        clean_input = (resized - mean) / std
        torch.testing.assert_close(net.normalize(net.resize(x)), clean_input)
        features = net.model.encode_image(clean_input)
        clean = (100.0 * F.normalize(features, dim=-1)) @ net.prototypes
        print("PASS: resize and normalization", tuple(x.shape), "->", tuple(resized.shape))

    pixels = x.detach().requires_grad_(True)
    logits = net(pixels)
    torch.testing.assert_close(logits.detach(), clean, atol=1e-5, rtol=1e-5)
    grad, = torch.autograd.grad(F.cross_entropy(logits, y), pixels)
    norms = grad.flatten(1).norm(dim=1)
    if grad.shape != x.shape or not torch.isfinite(grad).all() or (norms == 0).any():
        raise RuntimeError(f"Invalid input gradients. Per-image L2 norms: {norms}")
    print("PASS: finite, nonzero native pixel gradients", norms.tolist())

    with torch.no_grad():
        for eps in (0.0, 2/255, 4/255):
            trial = project(x, grad.sign(), eps)
            if trial.min() < 0 or trial.max() > 1 or (trial-x).abs().max() > eps + 1e-7:
                raise RuntimeError(f"Pixel constraint failed at epsilon={eps}")
            if eps == 0:
                torch.testing.assert_close(trial, x, atol=0, rtol=0)
                zero = net(trial)
                torch.testing.assert_close(zero.argmax(1), clean.argmax(1))
                print("PASS: zero-radius predictions match clean predictions")
    print("PASS: native pixel bounds at 0, 2/255 and 4/255")
    return clean.argmax(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="datasets")
    parser.add_argument("--prototypes", default="results/cifar10_prototypes.pt")
    parser.add_argument("--samples", type=int, default=4)
    args, device = select_device(parser)
    import open_clip
    ds = datasets.CIFAR10(root=args.root, train=False, download=False)
    if not 1 <= args.samples <= len(ds):
        parser.error("Choose 1 to 10000 samples. Start with 4 on CPU.")
    weights = torch.load(args.prototypes, map_location="cpu", weights_only=True).float().to(device)
    if weights.shape != (512, 10):
        raise ValueError(f"Expected [512, 10] prototypes, got {weights.shape}")
    torch.testing.assert_close(weights.norm(dim=0), torch.ones(10, device=weights.device), atol=1e-5, rtol=1e-5)
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device=device)
    net = CIFARClip(model.float(), weights, preprocess.transforms[-1]).eval()
    differences = []
    for start in range(0, args.samples, 4):
        ids = range(start, min(start + 4, args.samples))
        images, labels = zip(*(ds[i] for i in ids))
        x = torch.stack([T.ToTensor()(im) for im in images]).to(device)
        predictions = check(net, x, torch.tensor(labels, device=device))
        # PIL resizing can differ from FARE tensor resizing. Report separately.
        with torch.no_grad():
            standard = torch.stack([preprocess(im) for im in images]).to(device)
            z = F.normalize(model.encode_image(standard), dim=-1)
            standard_preds = ((100.0 * z) @ weights).argmax(1)
        differences.extend(i for i, a, b in zip(ids, predictions, standard_preds) if a != b)
    print(f"Verification passed on the first {args.samples} CIFAR-10 test images.")
    print("Standard PIL vs FARE tensor prediction differences (test IDs):", differences)


if __name__ == "__main__":
    main()
