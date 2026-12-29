"""CIFAR-10 reference prompts from clip-benchmark/wds_vtab-cifar10."""
import argparse
from verify_preprocessing import select_device
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10

classes = "airplane automobile bird cat deer dog frog horse ship truck".split()

templates = [
    "a photo of {a} {c}.", "a blurry photo of {a} {c}.",
    "a black and white photo of {a} {c}.", "a low contrast photo of {a} {c}.",
    "a high contrast photo of {a} {c}.", "a bad photo of {a} {c}.",
    "a good photo of {a} {c}.", "a photo of {a} small {c}.",
    "a photo of {a} big {c}.",
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="datasets")
    parser.add_argument("--prototypes", default="results/cifar10_prototypes.pt")
    args, device = select_device(parser)
    import open_clip
    if CIFAR10(args.root, train=False).classes != classes:
        raise ValueError("Unexpected CIFAR-10 label order")
    model = open_clip.create_model("ViT-B-32", pretrained="openai", device=device).float().eval()
    tokenize = open_clip.get_tokenizer("ViT-B-32")
    saved = torch.load(args.prototypes, map_location="cpu",
                       weights_only=True).float().to(device)
    columns = []
    with torch.no_grad():
        for name in classes:
            prompts = [t.format(a=a, c=name) for a in ("a", "the") for t in templates]
            z = model.encode_text(tokenize(prompts).to(device))
            columns.append(F.normalize(F.normalize(z, dim=-1).mean(0), dim=0))
    ref = torch.stack(columns, dim=1)
    torch.testing.assert_close(saved, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close((ref.T @ saved).argmax(1), torch.arange(10, device=device))
    print("PASS: CIFAR-10 prototype values and order", saved.shape)


if __name__ == "__main__":
    main()

