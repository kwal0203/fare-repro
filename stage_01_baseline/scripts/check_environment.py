"""Check the selected uv profile without downloading datasets or weights."""

import argparse
import platform
from importlib.metadata import version

import open_clip
import torch
import torchvision
import webdataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("cpu", "gpu"))
    args = parser.parse_args()
    print(f"Python {platform.python_version()} on {platform.machine()}")
    for package in ("torch", "torchvision", "open-clip-torch", "webdataset"):
        print(f"{package} {version(package)}")

    device = "cuda" if args.profile == "gpu" else "cpu"
    if device == "cuda":
        if torch.version.cuda != "11.8" or not torch.cuda.is_available():
            raise SystemExit("Expected CUDA 11.8 and a visible NVIDIA GPU.")
        props = torch.cuda.get_device_properties(0)
        print(f"{props.name}, {props.total_memory / 2**30:.1f} GiB, "
              f"compute capability {props.major}.{props.minor}")
    elif torch.version.cuda is not None:
        raise SystemExit("Expected the CPU build of PyTorch.")

    # Exercise the differentiable resize used for CIFAR evaluation.
    pixels = torch.rand(2, 3, 32, 32, device=device, requires_grad=True)
    resize = torchvision.transforms.Resize(
        224, interpolation=torchvision.transforms.InterpolationMode.BICUBIC,
        antialias=None,
    )
    resized = resize(pixels)
    features = resized.flatten(1)
    (features @ features.T).mean().backward()
    grad = pixels.grad
    if grad is None or not torch.isfinite(grad).all() or not grad.abs().any():
        raise RuntimeError("Invalid input gradients")
    tokens = open_clip.get_tokenizer("ViT-B-32")(["a photo of a cat"])
    print(f"Token shape {tuple(tokens.shape)}")
    print(f"{args.profile} forward and backward checks passed")


if __name__ == "__main__":
    main()
