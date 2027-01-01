"""Matched ViT-L/14 transfer pilot and a separate Table 14-style measurement."""

import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path
from statistics import mean

BASE = Path(os.environ.get("FARE_BASE", "/storage/ice1/8/7/kwalter35/fare-repro"))
ROOT = BASE / "transfer-v1"
MODEL = ROOT / "llava"
DATA = ROOT / "val500"
VISION = BASE / "cache/openclip/ViT-L-14.pt"
CKPT = ROOT / "robustvlm_visual.pt"
LLREV = "b234b804b114d9e37bb655e11cbbb5f5e971b7a9"
IMREV = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
EPS = 4 / 255


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def save(p, obj):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(obj, indent=2, allow_nan=False))
    t.replace(p)


def prepare():
    import getpass

    import open_clip
    import pyarrow.parquet as pq
    from huggingface_hub import get_token, hf_hub_download, snapshot_download

    ROOT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(exist_ok=True)
    url = open_clip.get_pretrained_url("ViT-L-14", "openai")
    if not VISION.exists():
        open_clip.download_pretrained_from_url(url, cache_dir=str(VISION.parent))
    require(digest(VISION) == url.split("/")[-2], "Wrong original ViT-L/14 checkpoint")
    if not (DATA / "manifest.json").exists():
        token = get_token() or getpass.getpass("HF read token with ImageNet access: ")
        files = []
        for i in range(14):
            print("Validation shard", i + 1, "of 14")
            files.append(
                hf_hub_download(
                    "ILSVRC/imagenet-1k",
                    repo_type="dataset",
                    revision=IMREV,
                    filename=f"data/validation-{i:05d}-of-00014.parquet",
                    token=token,
                )
            )
        sizes = [pq.ParquetFile(p).metadata.num_rows for p in files]
        require(sum(sizes) == 50000, "Unexpected validation size")
        labels = json.loads(
            Path(__file__).with_name("fare14_manifest.json").read_text()
        )["imagenet"]["classes"]
        require(len(labels) == 1000 and labels[0] == "tench", "Check label order")
        selected = random.Random(0).sample(range(50000), 500)
        wanted = {i: j for j, i in enumerate(selected)}
        rows = [None] * 500
        index = 0
        for shard, p in enumerate(files):
            offset = index
            for batch in pq.ParquetFile(p).iter_batches(
                batch_size=64, columns=["image", "label"]
            ):
                for i in range(batch.num_rows):
                    j = wanted.get(index)
                    if j is not None:
                        obj = batch.column(0)[i].as_py()
                        raw = obj["bytes"] if isinstance(obj, dict) else obj
                        y = int(batch.column(1)[i].as_py())
                        require(0 <= y < 1000, "Bad class ID")
                        fn = f"{j:03}.jpg"
                        (DATA / fn).write_bytes(raw)
                        rng = random.Random(index + 2027)
                        options = [labels[y]] + rng.sample(
                            sorted(set(labels) - {labels[y]}), 3
                        )
                        rng.shuffle(options)
                        rows[j] = dict(
                            file=fn,
                            index=index,
                            shard=shard,
                            row=index - offset,
                            label=y,
                            choices=options,
                            answer=options.index(labels[y]),
                            sha256=hashlib.sha256(raw).hexdigest(),
                        )
                    index += 1
        require(None not in rows, "Incomplete validation sample")
        save(DATA / "manifest.json", dict(revision=IMREV, seed=0, rows=rows))
    check_data()
    print("Preparing LLaVA-1.5-7B under", MODEL)
    snapshot_download(
        "llava-hf/llava-1.5-7b-hf",
        revision=LLREV,
        local_dir=MODEL,
        allow_patterns=["*.json", "*.safetensors", "tokenizer.model"],
        max_workers=3,
    )
    from transformers import AutoTokenizer

    options_ids(AutoTokenizer.from_pretrained(MODEL, local_files_only=True))
    idx = json.loads((MODEL / "model.safetensors.index.json").read_text())
    for f in set(idx["weight_map"].values()):
        require((MODEL / f).is_file(), f"Missing {f}")
    save(
        ROOT / "ready.json",
        dict(
            model=LLREV, manifest=digest(DATA / "manifest.json"), vision=digest(VISION)
        ),
    )
    print("READY. Submit with bash fare_transfer.sbatch baseline")


def check_data():
    meta = json.loads((DATA / "manifest.json").read_text())
    rows = meta["rows"]
    require(
        meta["revision"] == IMREV
        and len(rows) == 500
        and len({r["index"] for r in rows}) == 500,
        "Wrong validation split",
    )
    for r in rows:
        require(digest(DATA / r["file"]) == r["sha256"], "Image checksum mismatch")
    return rows


def options_ids(tok):
    codes = [tok.encode(x, add_special_tokens=False) for x in "ABCD"]
    require(
        all(len(x) == 1 for x in codes) and len({x[0] for x in codes}) == 4,
        f"Check option tokens {codes}",
    )
    return [x[0] for x in codes]


def protect(x, z):
    return z.maximum(x - EPS).minimum(x + EPS).clamp(0, 1).detach()


def check_pixels(x, z):
    import torch

    require(
        torch.isfinite(z).all()
        and z.min() >= 0
        and z.max() <= 1
        and (x - z).abs().max() <= EPS + 1e-6,
        "Invalid attack",
    )


def apgd(x, objective, n=100):
    """One random start, per-image APGD ascent with adaptive steps and best iterate."""
    import torch

    def evaluate(z):
        z = z.detach().requires_grad_(True)
        values = objective(z)
        (grad,) = torch.autograd.grad(values.sum(), z)
        require(
            torch.isfinite(grad).all() and torch.isfinite(values).all(),
            "Nonfinite APGD",
        )
        return values.detach(), grad.detach()

    noise = torch.empty_like(x).uniform_(-1, 1)
    z = protect(
        x, x + EPS * noise / noise.abs().amax((1, 2, 3), keepdim=True).clamp_min(1e-12)
    )
    last = z
    val, g = evaluate(z)
    require((g.flatten(1).abs().sum(1) > 0).all(), "Zero APGD initial gradient")
    best, bg, bv = z.clone(), g.clone(), val.clone()
    step = x.new_full((len(x), 1, 1, 1), 2 * EPS)
    k, minimum, dec = [max(1, int(n * f)) for f in (0.22, 0.06, 0.03)]
    count = 0
    up = torch.zeros_like(val)
    prior = bv.clone()
    reduced = torch.ones_like(val, dtype=torch.bool)
    for i in range(n):
        a = 1 if i == 0 else 0.75
        nxt = protect(x, z + step * g.sign())
        last, z = z, protect(x, z + a * (nxt - z) + (1 - a) * (z - last))
        old = val
        val, g = evaluate(z)
        up += (val > old).float()
        better = val > bv
        best[better] = z[better]
        bg[better] = g[better]
        bv[better] = val[better]
        count += 1
        if count == k:
            reduced = (up <= 0.75 * k) | ((~reduced) & (bv <= prior))
            step[reduced] *= 0.5
            z[reduced] = best[reduced]
            g[reduced] = bg[reduced]
            val[reduced] = bv[reduced]
            prior = bv.clone()
            up.zero_()
            count = 0
            k = max(k - dec, minimum)
    check_pixels(x, best)
    return best


def table(teacher, student, norm, images, rows):
    import torch

    results = []
    for pos in range(0, len(rows), 8):
        x = images[pos : pos + 8].cuda()
        with torch.no_grad():
            target = teacher(norm(x))

        def distance(z):
            return (student(norm(z)) - target).square().sum(-1)

        with torch.no_grad():
            clean = distance(x)
        if student is teacher:
            require(clean.max() < 1e-5, "Original clean mismatch")
        z = apgd(x, distance)
        with torch.no_grad():
            adv = distance(z)
        for i, (c, v) in enumerate(zip(clean.tolist(), adv.tolist())):
            results.append(
                dict(index=rows[pos + i]["index"], clean=c, adversarial=max(c, v))
            )
        print("Table14", len(results), "/", len(rows))
    return results


def truncate(vision):
    require(
        len(vision.transformer.resblocks) == 24
        and tuple(vision.positional_embedding.shape) == (257, 1024),
        "Expected 224px ViT-L/14",
    )
    vision.transformer.resblocks = vision.transformer.resblocks[:-1]
    vision.proj = None
    vision.output_tokens = True


def make_scorer(model, vision, norm, tok, choices):
    import torch

    lm = model.language_model
    emb = lm.get_input_embeddings()
    ids = options_ids(tok)
    q = (
        "Which option best describes the image? Answer with only the letter.\n"
        + "\n".join(f"{c}. {v}" for c, v in zip("ABCD", choices))
    )

    def encode(text, bos):
        tokens = tok.encode(text, add_special_tokens=False)
        if bos:
            tokens = [tok.bos_token_id] + tokens
        return emb(torch.tensor([tokens], device=emb.weight.device)).detach()

    left = encode("USER: ", True)
    right = encode("\n" + q + " ASSISTANT:", False)

    def score(z):
        _, tokens = vision(norm(z))
        require(tokens.shape[1:] == (256, 1024), "Unexpected patch features")
        projected = model.multi_modal_projector(tokens.to(emb.weight.dtype))
        inputs = torch.cat([left, projected, right], dim=1)
        return (
            lm(inputs_embeds=inputs, use_cache=False, return_dict=True)
            .logits[0, -1, ids]
            .float()
        )

    return score


def attack_choice(x, score, y, steps):
    import torch

    with torch.no_grad():
        clean = score(x)
    require(torch.isfinite(clean).all(), "Invalid clean logits")
    pred = int(clean.argmax())
    worst = pred
    maxdelta = 0.0
    if steps and pred == y:
        z = protect(x, x + torch.empty_like(x).uniform_(-EPS, EPS))
        for i in range(steps + 1):
            z.requires_grad_(True)
            logits = score(z)
            require(torch.isfinite(logits).all(), "Invalid adversarial logits")
            worst = int(logits.argmax())
            check_pixels(x, z.detach())
            maxdelta = float((z.detach() - x).abs().max())
            if worst != y:
                break
            if i == steps:
                break
            (g,) = torch.autograd.grad(-logits.log_softmax(0)[y], z)
            require(
                torch.isfinite(g).all() and g.abs().max() > 0, "Invalid pixel gradient"
            )
            z = protect(x, z.detach() + g.sign() / 255)
    return dict(
        pred=pred,
        answer=y,
        clean=int(pred == y),
        adv_pred=worst,
        robust=int(pred == y == worst),
        linf=maxdelta,
        logits=clean.tolist(),
    )


def pilot(vision, norm, images, rows, steps):
    import torch
    from transformers import AutoTokenizer, LlavaForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = (
        LlavaForConditionalGeneration.from_pretrained(
            MODEL,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .requires_grad_(False)
    )
    require(model.config.vision_feature_layer == -2, "Unexpected feature layer")
    # Only the shared projector and Vicuna language model are used.
    del model.vision_tower
    model.cuda()
    truncate(vision)
    results = []
    for i, r in enumerate(rows):
        torch.manual_seed(r["index"])
        x = images[i : i + 1].cuda()
        score = make_scorer(model, vision, norm, tok, r["choices"])
        result = attack_choice(x, score, r["answer"], steps)
        result.update(index=r["index"], choices=r["choices"])
        print(
            i + 1,
            r["choices"],
            "true",
            "ABCD"[r["answer"]],
            "pred",
            "ABCD"[result["pred"]],
            "robust",
            result["robust"],
        )
        results.append(result)
    return results


def run(task, tag):
    import open_clip
    import torch
    from PIL import Image
    from torchvision import transforms as T

    require(torch.cuda.is_available(), "Use a GPU allocation")
    torch.manual_seed(0)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    taghash = digest(VISION)
    ready = json.loads((ROOT / "ready.json").read_text())
    require(
        ready
        == dict(model=LLREV, manifest=digest(DATA / "manifest.json"), vision=taghash),
        "Prepared assets changed",
    )
    rows = check_data()[: {"smoke": 4, "pilot": 64, "table": 500}[task]]
    model, _, prep = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="openai", device="cpu", cache_dir=str(VISION.parent)
    )
    teacher = model.visual.eval().requires_grad_(False).float().cuda()
    del model
    student = teacher
    if tag == "fare":
        import copy

        taghash = digest(CKPT)
        require(
            taghash == (ROOT / "verified.sha256").read_text().strip(),
            "Checkpoint changed",
        )
        student = copy.deepcopy(teacher)
        state = torch.load(CKPT, map_location="cpu", weights_only=True)
        student.load_state_dict(state, strict=True)
        del state
    norm = prep.transforms[-1]
    crop = T.Compose(prep.transforms[:-1])
    xs = []
    for row in rows:
        with Image.open(DATA / row["file"]) as img:
            xs.append(crop(img.convert("RGB")))
    images = torch.stack(xs)
    require(tuple(images.shape) == (len(rows), 3, 224, 224), "Unexpected crop")
    print(tag, task, taghash, torch.cuda.get_device_name())
    torch.manual_seed(0)
    if task == "table":
        results = table(teacher, student, norm, images, rows)
    else:
        del teacher
        results = pilot(student, norm, images, rows, 10)
    keys = ("clean", "adversarial") if task == "table" else ("clean", "robust")
    means = {
        k: mean(r[k] for r in results) * (1 if task == "table" else 100) for k in keys
    }
    print("Mean squared distances" if task == "table" else "Accuracy (%)", means)
    output = ROOT / f"{task}-{tag}.json"
    save(
        output,
        dict(
            task=task,
            encoder=tag,
            checkpoint=taghash,
            assets=ready,
            script=digest(Path(__file__)),
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            job=os.getenv("SLURM_JOB_ID"),
            means=means,
            rows=results,
        ),
    )
    print(output)


def report():
    for task in ("smoke", "pilot", "table"):
        runs = []
        for tag in ("original", "fare"):
            path = ROOT / f"{task}-{tag}.json"
            if not path.exists():
                print(task, tag, "pending")
                continue
            d = json.loads(path.read_text())
            print(task, tag, len(d["rows"]), d["means"])
            runs.append(d)
        if len(runs) != 2:
            continue
        a, b = runs
        require(
            a["assets"] == b["assets"]
            and a["script"] == b["script"]
            and a["torch"] == b["torch"],
            "Mismatched runs",
        )
        rows = []
        for x, y in zip(a["rows"], b["rows"], strict=True):
            require(
                all(x.get(k) == y.get(k) for k in ("index", "choices", "answer")),
                "Different examples",
            )
            row = {"index": x["index"]}
            for k in a["means"]:
                row["original_" + k] = x[k]
                row["fare_" + k] = y[k]
            rows.append(row)
        print(
            "FARE minus original",
            "distance" if task == "table" else "pp",
            {k: b["means"][k] - a["means"][k] for k in a["means"]},
        )
        if task == "table":
            print(
                "FARE minus Table 14 reference",
                b["means"]["clean"] - 47.6,
                b["means"]["adversarial"] - 81.9,
            )
        with (ROOT / f"{task}-paired.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(ROOT)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=["prepare", "report", "verify", "smoke", "pilot", "table"]
    )
    p.add_argument("value", nargs="?")
    a = p.parse_args()
    if a.action == "prepare":
        prepare()
    elif a.action == "report":
        report()
    elif a.action == "verify":
        require(digest(CKPT) == a.value, "SHA256 mismatch")
        (ROOT / "verified.sha256").write_text(a.value)
        print("Checkpoint transfer verified", CKPT)
    else:
        require(a.value in ("original", "fare"), "Specify original or fare")
        run(a.action, a.value)
