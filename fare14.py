"""FARE Table 8, ViT-B/32. Python 3.11. See fare14.sbatch for usage.
Manifest sources: chs20/RobustVLM CLIP_benchmark/benchmark/datasets.txt,
CLIP_eval/zeroshot-templates.json, open_flamingo/eval/classification_utils.py,
clip-benchmark/wds_* classnames and templates (revisions in manifest),
RobustBench/robustbench helper_files/imagenet_test_image_ids.txt and
https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import tarfile
import time
from itertools import islice
from pathlib import Path
from urllib.request import urlopen

import torch
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms as T

DATA = json.loads(Path(__file__).with_name("fare14_manifest.json").read_text())
REF = {
    "original": [[62.2, 0, 0], [64.1, 0, 0]],
    "fare4": [[51.1, 29.6, 14.8], [48.6, 33.7, 21.9]],
}
METRICS = ["clean_pct", "robust2_pct", "robust4_pct"]


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def download(url, dest):
    if dest.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    for i in range(4):
        try:
            print("Downloading", dest, flush=True)
            h = hashlib.sha256()
            with urlopen(url, timeout=180) as src, part.open("wb") as out:
                length = src.headers.get("Content-Length")
                while buf := src.read(2**20):
                    h.update(buf)
                    out.write(buf)
            require(not length or part.stat().st_size == int(length), "Short download")
            with part.open("rb") as f, tarfile.open(fileobj=f, mode="r:") as t:
                require(t.next() is not None, "Empty shard")
                f.seek(-1024, 2)
                require(f.read() == bytes(1024), "Missing TAR end marker")
            part.with_suffix(".sha256").write_text(h.hexdigest())
            part.replace(dest)
            return
        except Exception:
            if i == 3:
                raise
            time.sleep(3 * 2**i)


def shards(root, spec):
    return [
        root / spec["repo"] / spec["revision"] / f"{i}.tar"
        for i in range(spec["shards"])
    ]


def imagenet_files(root):
    require(
        root is not None and root.is_dir(),
        "Set IMAGENET_VAL to the ImageNet-1K validation directory with 1000 synset folders",
    )
    spec = DATA["imagenet"]
    files = []
    for i, wnid in enumerate(spec["wnids"]):
        paths = sorted((root / wnid).glob("*.JPEG"))
        require(
            len(paths) == 50,
            f"Expected 50 *.JPEG files in {root / wnid}, got {len(paths)}",
        )
        files.extend((f"{wnid}/{p.name}", i, p) for p in paths)
    require(
        set(spec["ids"]) <= {x[0] for x in files},
        "ImageNet validation filenames differ from RobustBench IDs",
    )
    return files


def prepare(a, names):
    import open_clip

    open_clip.create_model("ViT-B-32", pretrained="openai", device="cpu")
    for name in names:
        spec = DATA[name]
        if name == "imagenet":
            imagenet_files(a.imagenet)
        else:
            for i, dest in enumerate(shards(a.root, spec)):
                download(
                    f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/test/{i}.tar",
                    dest,
                )
        print("Ready:", name, flush=True)


def records(path):
    # Read adjacent WebDataset records without extracting any filenames.
    with tarfile.open(path, "r:") as tar:
        key = None
        fields = {}
        for member in tar:
            if not member.isfile():
                continue
            stem, ext = member.name.rsplit(".", 1)
            if stem != key:
                require(not fields, f"Incomplete record {path}/{key}")
                key = stem
            if ext.lower() in ("webp", "jpg", "jpeg", "png", "cls"):
                fields["label" if ext.lower() == "cls" else "image"] = tar.extractfile(
                    member
                ).read()
            if len(fields) == 2:
                yield key, int(fields["label"]), fields["image"]
                fields = {}
        require(not fields, f"Incomplete final record in {path}")


def examples(a, name, transform):
    if name == "imagenet":
        for key, y, path in imagenet_files(a.imagenet):
            with Image.open(path) as im:
                yield key, y, transform(im.convert("RGB"))
    else:
        for i, path in enumerate(shards(a.root, DATA[name])):
            require(path.is_file(), f"Missing {path}. Run prepare for {name}.")
            for key, y, raw in records(path):
                with Image.open(io.BytesIO(raw)) as im:
                    yield f"{i}/{key}", y, transform(im.convert("RGB"))


def load_clip(a):
    import open_clip

    model, _, prep = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device="cpu"
    )
    stamp = "openai"
    if a.checkpoint:
        with a.checkpoint.open("rb") as f:
            stamp = hashlib.file_digest(f, "sha256").hexdigest()
        state = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        for k in ("vision_encoder_state_dict", "state_dict", "model"):
            if k in state and isinstance(state[k], dict):
                state = state[k]
        state = {
            k.removeprefix("module.").removeprefix("model."): v
            for k, v in state.items()
        }
        if any(k.startswith("visual.") for k in state):
            state = {k[7:]: v for k, v in state.items() if k.startswith("visual.")}
        model.visual.load_state_dict(state, strict=True)
    return (
        model.float().requires_grad_(False).eval().to(a.device),
        prep,
        open_clip.get_tokenizer("ViT-B-32"),
        stamp,
    )


@torch.no_grad()
def prototypes(model, tok, spec, device):
    names, templates = spec["classes"], spec["templates"]
    cols = []
    for name in names:
        prompts = [p.format(c=name) for p in templates]
        z = model.encode_text(tok(prompts).to(device))
        cols.append(F.normalize(F.normalize(z, dim=-1).mean(0), dim=0))
    w = torch.stack(cols, dim=1)
    require(w.shape == (512, len(names)), "Unexpected text dimension")
    torch.testing.assert_close(
        w.norm(dim=0), w.new_ones(len(names)), atol=1e-5, rtol=1e-5
    )
    # Check every ordered column against a second implementation in float64.
    for start in range(0, len(names), max(1, 128 // len(templates))):
        batch = names[start : start + max(1, 128 // len(templates))]
        tokens = tok([t.format(c=n) for n in batch for t in templates]).to(device)
        z = model.encode_text(tokens).double().reshape(len(batch), len(templates), -1)
        z = (z / z.norm(dim=-1, keepdim=True)).sum(1)
        ref = (z / z.norm(dim=-1, keepdim=True)).float().T
        torch.testing.assert_close(
            w[:, start : start + len(batch)], ref, atol=1e-5, rtol=1e-5
        )
    return w


class Classifier(torch.nn.Module):
    def __init__(self, model, w, normalize, size, is_imagenet):
        super().__init__()
        self.model = model
        self.register_buffer("w", w)
        self.normalize = normalize
        self.size = size
        self.scale = model.logit_scale.exp().detach() if is_imagenet else 100.0

    def forward(self, x):
        if self.size != 224:
            x = F.interpolate(
                x, (224, 224), mode="bicubic", align_corners=False, antialias=False
            )
        z = F.normalize(self.model.encode_image(self.normalize(x)), dim=-1)
        return (z @ self.w) * self.scale


def check_pixels(x, x0, eps):
    require(
        x.shape == x0.shape
        and torch.isfinite(x).all()
        and x.min() >= 0
        and x.max() <= 1,
        "Pixel values or shape invalid",
    )
    norms = (x - x0).abs().flatten(1).amax(1)
    require(norms.max() <= eps + 1e-6, "Linf bound exceeded")
    return norms


def checks(net, x, y):
    p = x.detach().requires_grad_(True)
    logits = net(p)
    (g,) = torch.autograd.grad(F.cross_entropy(logits, y), p)
    require(
        torch.isfinite(g).all() and (g.flatten(1).norm(dim=1) > 0).all(),
        "Broken input gradient",
    )
    with torch.no_grad():
        ref = (
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC, antialias=None)(x)
            if net.size != 224
            else x
        )
        ref = (
            ref - x.new_tensor([0.48145466, 0.4578275, 0.40821073])[None, :, None, None]
        ) / x.new_tensor([0.26862954, 0.26130258, 0.27577711])[None, :, None, None]
        expected = (
            F.normalize(net.model.encode_image(ref), dim=-1) @ net.w
        ) * net.scale
        torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-5)


def attacks(net, x, y, bs, binary):
    from autoattack import AutoAttack

    result = {}
    with torch.no_grad():

        def predict(v):
            z = net(v)
            require(torch.isfinite(z).all(), "Nonfinite logits")
            return z.argmax(1)

        clean = torch.cat([predict(b) for b in x.split(bs)])
        zero = (x + torch.ones_like(x).clamp(0, 0)).clamp(0, 1)
        require(torch.equal(x, zero), "Nonzero pixel change at zero radius")
        require(
            torch.equal(clean, torch.cat([predict(b) for b in zero.split(bs)])),
            "Zero-radius mismatch",
        )
        del zero
    result["subset_predictions"] = clean.tolist()
    result["subset_clean_pct"] = 100 * clean.eq(y).sum().item() / len(y)
    if not clean.eq(y).any():
        raise RuntimeError("No clean-correct samples. Check labels and preprocessing.")
    for radius in (2, 4):
        eps = radius / 255
        methods = ["apgd-ce"] if binary else ["apgd-ce", "apgd-t"]
        # FARE uses custom AutoAttack. Targeted DLR only needs CE survivors.
        aa = AutoAttack(
            net,
            norm="Linf",
            eps=eps,
            version="custom",
            attacks_to_run=methods,
            seed=0,
            device=x.device,
            verbose=True,
        )
        aa.apgd.n_restarts = 5
        aa.apgd_targeted.n_restarts = 1
        aa.apgd_targeted.n_target_classes = 9
        require(
            aa.apgd.n_iter == aa.apgd_targeted.n_iter == 100,
            "Expected 100 APGD iterations",
        )
        adv, labels = aa.run_standard_evaluation(
            x.clone(), y.clone(), bs=bs, return_labels=True
        )
        norms = check_pixels(adv, x, eps)
        with torch.no_grad():
            pred = torch.cat([predict(b) for b in adv.split(bs)])
        robust = clean.eq(y) & labels.eq(y) & pred.eq(y)
        result[f"robust{radius}_pct"] = 100 * robust.sum().item() / len(y)
        result[f"{radius}/255"] = dict(
            methods=methods,
            robust=robust.tolist(),
            predictions=pred.tolist(),
            linf=norms.tolist(),
            recheck_disagreements=int((pred != labels).sum()),
        )
        print(radius, "/255 robust", result[f"robust{radius}_pct"], flush=True)
    return result


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def run(a, name):
    spec = DATA[name]
    smoke = a.smoke
    n = smoke or 1000
    folder = a.out / (f"smoke-{n}" if smoke else "full")
    tag = "fare4" if a.checkpoint else "original"
    dest = folder / tag
    dest.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model, prep, tok, stamp = load_clip(a)
    print(name, tag, stamp, torch.__version__, a.device, flush=True)
    weights = prototypes(model, tok, spec, a.device)
    torch.save(weights.cpu(), dest / f"{name}.pt")
    net = Classifier(
        model, weights, prep.transforms[-1], spec["size"], name == "imagenet"
    ).eval()
    transform = T.ToTensor() if spec["size"] != 224 else T.Compose(prep.transforms[:-1])
    stream = examples(a, name, transform)
    wanted = spec.get("ids", [])[:n]
    target = set(wanted)
    if smoke and wanted:
        # Fetch the requested validation images directly for a short GPU test.
        examples_by_id = {k: (k, y, p) for k, y, p in imagenet_files(a.imagenet)}

        def selected():
            for k in wanted:
                _, y, p = examples_by_id[k]
                with Image.open(p) as im:
                    yield k, y, transform(im.convert("RGB"))

        stream = selected()
    if smoke:
        stream = islice(stream, n)
    seen = set()
    hits = 0
    chosen = {}
    digest = hashlib.sha256()
    while batch := list(islice(stream, a.clean_batch)):
        ids, labels, images = zip(*batch)
        x = torch.stack(images).to(a.device)
        y = torch.tensor(labels, device=a.device)
        require(
            x.shape[1:] == (3, spec["size"], spec["size"]), f"Bad image shape {x.shape}"
        )
        require(
            min(labels) >= 0 and max(labels) < len(spec["classes"]),
            "Label outside class range",
        )
        with torch.no_grad():
            scores = net(x)
            require(torch.isfinite(scores).all(), "Invalid clean logits")
            pred = scores.argmax(1)
            hits += int(pred.eq(y).sum())
        for key, label, img, pr in zip(ids, labels, images, pred.tolist()):
            require(key not in seen, f"Duplicate ID {key}")
            seen.add(key)
            digest.update(f"{key} {label}\n".encode())
            if key in target if wanted else len(chosen) < n:
                chosen[key] = (label, img, pr)
    require(len(chosen) == n, f"Only {len(chosen)} of {n} required images")
    if not smoke and name == "imagenet":
        require(len(seen) == 50000, "Incomplete ImageNet validation")
    keys = wanted or list(chosen)
    labels, imgs, prior = zip(*(chosen[k] for k in keys))
    manifest = dict(
        dataset=name,
        ids=keys,
        labels=list(labels),
        source=fingerprint(spec),
        order=digest.hexdigest(),
        images=hashlib.sha256(
            b"".join(im.numpy().tobytes() for im in imgs)
        ).hexdigest(),
    )
    path = folder / "samples" / f"{name}.json"
    if path.exists():
        require(
            json.loads(path.read_text()) == manifest,
            "Saved subset or source changed. Use a new output directory.",
        )
    elif a.checkpoint:
        raise RuntimeError(
            "Run original CLIP first to create the shared sample manifest"
        )
    else:
        save(path, manifest)
    x = torch.stack(imgs).to(a.device)
    y = torch.tensor(labels, device=a.device)
    check_pixels(x, x, 0)
    checks(net, x[:4], y[:4])
    report = dict(
        dataset=name,
        model=tag,
        checkpoint=stamp,
        clean_n=len(seen),
        clean_pct=100 * hits / len(seen),
        sample_hash=fingerprint(manifest),
        attack_n=n,
        smoke=bool(smoke),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
        iterations=100,
        ce_restarts=5,
        targeted_restarts=0 if name == "pcam" else 1,
        seed=0,
        attack_batch=a.attack_batch,
        clean_batch=a.clean_batch,
        job=os.getenv("SLURM_JOB_ID"),
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    print("Clean accuracy (%)", report["clean_pct"], "n =", len(seen), flush=True)
    save(dest / f"{name}.clean.json", report)
    report.update(attacks(net, x, y, a.attack_batch, name == "pcam"))
    report["clean_batch_disagreements"] = sum(
        p != q for p, q in zip(prior, report["subset_predictions"])
    )
    if report["clean_batch_disagreements"]:
        print("WARNING: batch size affected clean predictions")
    if tag == "original" and any(report[k] > 0 for k in METRICS[1:]):
        print(
            "REVIEW: original CLIP has surviving examples. Inspect before interpreting."
        )
    save(dest / f"{name}.json", report)
    print("Saved", dest / f"{name}.json")


def summary(a):
    tag = "fare4" if a.checkpoint else "original"
    folder = a.out / "full" / tag
    rows = {}
    for name in DATA:
        path = folder / f"{name}.json"
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        require(
            d["dataset"] == name
            and d["model"] == tag
            and d["attack_n"] == 1000
            and not d["smoke"],
            "Invalid result",
        )
        manifest = json.loads((folder.parent / "samples" / path.name).read_text())
        require(
            fingerprint(manifest) == d["sample_hash"]
            and manifest["source"] == fingerprint(DATA[name]),
            "Mismatched dataset or IDs",
        )
        rows[name] = d
    missing = set(DATA) - rows.keys()
    require(rows, "No full results yet")
    require(
        len(
            {
                (d["checkpoint"], d["code"], d["torch"], d["attack_batch"])
                for d in rows.values()
            }
        )
        == 1,
        "Mixed runs. Use a fresh output directory.",
    )
    cols = [
        "dataset",
        "clean_n",
        "clean_pct",
        "attack_n",
        "subset_clean_pct",
        "robust2_pct",
        "robust4_pct",
        "clean_batch_disagreements",
    ]
    with (folder / "datasets.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows.values())
    groups = {}
    for i, (label, names) in enumerate(
        [("ImageNet", ["imagenet"]), ("mean13", [k for k in DATA if k != "imagenet"])]
    ):
        if not set(names) <= rows.keys():
            continue
        groups[label] = {}
        for key, ref in zip(METRICS, REF[tag][i]):
            value = sum(rows[n][key] for n in names) / len(names)
            groups[label][key] = dict(
                measured_pct=value, reference_pct=ref, delta_pp=value - ref
            )
            print(
                f"{label:10} {key:14} {value:.3f}%  reference {ref:.1f}%  delta {value - ref:+.3f} pp"
            )
    save(
        folder / "table8.json", dict(model=tag, missing=sorted(missing), groups=groups)
    )
    if missing:
        print("INCOMPLETE. Missing:", ", ".join(sorted(missing)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "run", "summary", "list"])
    p.add_argument("--dataset", choices=list(DATA) + ["all", "transfer"], default="all")
    p.add_argument("--root", type=Path, default=Path("datasets/fare14"))
    p.add_argument("--out", type=Path, default=Path("results/fare14"))
    p.add_argument("--imagenet", type=Path, default=os.getenv("IMAGENET_VAL"))
    p.add_argument(
        "--checkpoint", type=Path, help="FARE4 ViT-B/32 vision encoder weights"
    )
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.add_argument(
        "--smoke", type=int, default=0, help="Use a separate short run on N images"
    )
    p.add_argument("--clean-batch", type=int, default=128)
    p.add_argument("--attack-batch", type=int, default=50)
    a = p.parse_args()
    require(
        0 <= a.smoke < 1000 and min(a.clean_batch, a.attack_batch) > 0,
        "Invalid sample or batch size",
    )
    names = (
        list(DATA)
        if a.dataset == "all"
        else list(DATA)[:-1]
        if a.dataset == "transfer"
        else [a.dataset]
    )
    if a.command == "list":
        for i, k in enumerate(DATA):
            print(i, k)
    elif a.command == "prepare":
        prepare(a, names)
    elif a.command == "summary":
        summary(a)
    else:
        if a.device == "auto":
            a.device = "cuda" if torch.cuda.is_available() else "cpu"
        if a.device == "cuda":
            require(torch.cuda.is_available(), "CUDA unavailable")
        for name in names:
            run(a, name)


if __name__ == "__main__":
    main()
