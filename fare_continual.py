"""Exploratory ImageNet validation resplit. Never use these scores as ImageNet accuracy."""
import csv
import json
import random
import sys
from pathlib import Path
from statistics import mean
import fare_transfer as t
from fare_transfer import digest, require, save

ROOT = t.BASE / "continual-v1"
MAN = ROOT / "split.json"
TASKS = {"A": [162, 207, 208, 235], "B": [555, 569, 717, 864]}
STAGES = ["initial", "A", "AB"]
TAGS = ["original", "fare"]


def read(path):
    return json.loads(path.read_text())


def split(labels, excluded, names):
    rng = random.Random(20270102)
    rows = []
    for task, classes in TASKS.items():
        pools = []
        for y in classes:
            pool = [i for i, label in enumerate(labels) if label == y and i not in excluded]
            require(len(pool) >= 40, f"Insufficient images for class {y}")
            pools.append(rng.sample(pool, 40))
        # Same question for all four labels in a round. Each answer appears once.
        for k in range(40):
            order = classes.copy()
            rng.shuffle(order)
            for y, pool in zip(classes, pools):
                idx = pool[k]
                rows.append(dict(index=idx, task=task, part="train" if k < 24 else "test",
                                 label=y, choices=[names[j] for j in order],
                                 answer=order.index(y), file=f"{idx}.jpg"))
    return rows


def prepare():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    ROOT.mkdir(exist_ok=True, parents=True)
    if MAN.exists():
        checked()
        print("Existing split verified")
        return
    excluded = t.check_data()
    names = read(Path(__file__).with_name("fare14_manifest.json"))["imagenet"]["classes"]
    paths = [hf_hub_download("ILSVRC/imagenet-1k", repo_type="dataset", revision=t.IMREV,
             filename=f"data/validation-{i:05d}-of-00014.parquet", local_files_only=True)
             for i in range(14)]
    labels = []
    for p in paths:
        labels.extend(pq.read_table(p, columns=["label"]).column(0).to_pylist())
    require(len(labels) == 50000 and all(labels[r["index"]] == r["label"] for r in excluded),
            "Validation ordering changed")
    rows = split(labels, {r["index"] for r in excluded}, names)
    wanted = {r["index"]: r for r in rows}
    start = 0
    for p in paths:
        for batch in pq.ParquetFile(p).iter_batches(batch_size=64, columns=["image"]):
            for i in range(batch.num_rows):
                r = wanted.get(start+i)
                if r is not None:
                    obj = batch.column(0)[i].as_py()
                    dest = ROOT / r["file"]
                    dest.write_bytes(obj["bytes"] if isinstance(obj, dict) else obj)
                    r["sha256"] = digest(dest)
            start += batch.num_rows
    save(MAN, dict(revision=t.IMREV, rows=rows))
    checked()
    for task, ids in TASKS.items():
        print(task, [names[y] for y in ids], "96 train, 64 test")


def checked():
    data = read(MAN)
    rows = data["rows"]
    old = t.check_data()
    ids = {r["index"] for r in rows}
    hashes = {r["sha256"] for r in rows}
    require(data["revision"] == t.IMREV and len(rows) == len(ids) == len(hashes) == 320
            and ids.isdisjoint(r["index"] for r in old)
            and hashes.isdisjoint(r["sha256"] for r in old), "Split overlap or corruption")
    for r in rows:
        require(digest(ROOT / r["file"]) == r["sha256"], "Image changed")
    return rows


def adapt(model):
    import torch
    from torch import nn
    layer = model.multi_modal_projector.linear_2

    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.down = nn.Linear(layer.in_features, 8, bias=False)
            self.up = nn.Linear(8, layer.out_features, bias=False)
            nn.init.zeros_(self.up.weight)

        def forward(self, x):
            return self.up(self.down(x.float())).to(x.dtype)

    adapter = Residual().to(layer.weight.device)
    # Keep adapter separate so only its FP32 weights are optimized and saved.
    layer.register_forward_hook(lambda mod, inputs, output: output + adapter(inputs[0]))
    return adapter


def cka(x, y):
    x, y = [a.double() - a.double().mean(0) for a in (x, y)]
    a, b = x @ x.T, y @ y.T
    den = a.norm() * b.norm()
    require(den > 0, "Collapsed projected representations")
    return float((a*b).sum()/den)


def train(adapter, examples, task):
    import torch
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-4, weight_decay=0.0)
    items = list(examples)
    random.Random(100 if task == "A" else 101).shuffle(items)
    losses = []
    old = adapter.up.weight.detach().clone()
    opt.zero_grad(set_to_none=True)
    for i, (x, score, r) in enumerate(items, 1):
        loss = -score(x).log_softmax(0)[r["answer"]]
        losses.append(loss.item())
        (loss/4).backward()
        if i % 4 == 0:
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
    require(not torch.equal(old, adapter.up.weight), "No adapter update")
    print(task, len(items)//4, "updates, mean training CE", mean(losses))
    return losses


def evaluate(examples, vision, norm, model, steps):
    import torch
    features, results = [], []
    for i, (x, score, r) in enumerate(examples):
        torch.manual_seed(r["index"])
        result = t.attack_choice(x, score, r["answer"], steps)
        with torch.no_grad():
            blank = score(torch.full_like(x, 0.5))
            tokens = vision(norm(x))[1]
            z = model.multi_modal_projector(tokens.to(model.multi_modal_projector.linear_1.weight.dtype))
            features.append(z.float().mean(1).cpu())
        result.update(index=r["index"], blank=int(int(blank.argmax()) == r["answer"]))
        results.append(result)
        if (i+1)%16 == 0:
            print("Scored", i+1)
    require(sum(r["blank"] for r in results)*4 == len(results), "Blank control failed")
    return results, torch.cat(features)


def run(tag, smoke):
    import torch
    import open_clip
    from PIL import Image
    from torchvision import transforms as T
    from transformers import AutoTokenizer, LlavaForConditionalGeneration
    rows = checked()
    ready = read(t.ROOT / "ready.json")
    require(ready == dict(model=t.LLREV, vision=digest(t.VISION),
                          manifest=digest(t.DATA / "manifest.json")), "Transfer assets changed")
    out = ROOT / (("smoke-" if smoke else "") + tag)
    out.mkdir(exist_ok=True)
    sha = ready["vision"]
    if tag == "fare":
        sha = digest(t.CKPT)
        require(sha == (t.ROOT/"verified.sha256").read_text().strip(), "FARE hash mismatch")
    config = dict(script=digest(Path(__file__)), transfer=digest(Path(t.__file__)),
                  split=digest(MAN), model=t.LLREV, steps=2 if smoke else 10)
    meta = dict(config=config, tag=tag, sha=sha)
    if (out/"meta.json").exists():
        require(read(out/"meta.json") == meta, "Run changed. Use a fresh output directory.")
    save(out/"meta.json", meta)
    torch.manual_seed(0)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    print(tag, sha, torch.cuda.get_device_name(), torch.__version__)
    clip, _, prep = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="openai", device="cpu", cache_dir=str(t.VISION.parent))
    vision = clip.visual.eval().requires_grad_(False).float()
    del clip
    if tag == "fare":
        vision.load_state_dict(torch.load(t.CKPT, map_location="cpu", weights_only=True))
    t.truncate(vision)
    vision.cuda()
    norm, crop = prep.transforms[-1], T.Compose(prep.transforms[:-1])
    tok = AutoTokenizer.from_pretrained(t.MODEL, local_files_only=True)
    model = LlavaForConditionalGeneration.from_pretrained(
        t.MODEL, local_files_only=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval().requires_grad_(False)
    del model.vision_tower
    model.cuda()
    torch.manual_seed(42)
    adapter = adapt(model)
    def examples(task, part):
        subset = [r for r in rows if r["task"] == task and r["part"] == part]
        for r in (subset[:4] if smoke else subset):
            with Image.open(ROOT/r["file"]) as im:
                x = crop(im.convert("RGB")).unsqueeze(0).cuda()
            yield x, t.make_scorer(model, vision, norm, tok, r["choices"]), r
    tests = {task: list(examples(task, "test")) for task in TASKS}
    refs = {}
    for stage in STAGES:
        path = out / (stage + ".pt")
        if path.exists():
            ck = torch.load(path, map_location="cpu", weights_only=True)
            adapter.load_state_dict(ck["adapter"])
        else:
            adapter.requires_grad_(True)
            losses = [] if stage == "initial" else train(adapter, examples(stage[-1], "train"), stage[-1])
            torch.save(dict(adapter=adapter.state_dict(), losses=losses), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        adapter.requires_grad_(False)
        for task in TASKS:
            dest = out / f"{stage}-{task}.json"
            fp = dest.with_suffix(".pt")
            if dest.exists() and fp.exists():
                z = torch.load(fp, map_location="cpu", weights_only=True)
            else:
                print(stage, task)
                res, z = evaluate(tests[task], vision, norm, model, config["steps"])
                torch.save(z, fp)
                save(dest, dict(rows=res, cka=cka(refs.get(task, z), z)))
            if stage == "initial":
                refs[task] = z
    report(smoke)


def report(smoke=False):
    rows, ref = [], None
    for tag in TAGS:
        out = ROOT / (("smoke-" if smoke else "") + tag)
        if not all((out/f"{s}-{a}.json").exists() for s in STAGES for a in TASKS):
            print(tag, "pending")
            continue
        cfg = read(out/"meta.json")["config"]
        require(cfg["split"] == digest(MAN) and (ref is None or ref == cfg), "Mismatched runs")
        ref = cfg
        stats = {}
        print(tag, "stage task clean% robust% blank% CKA-vs-initial")
        for stage in STAGES:
            for task in TASKS:
                data = read(out/f"{stage}-{task}.json")
                scores = data["rows"]
                expected = [r["index"] for r in read(MAN)["rows"] if r["part"]=="test" and r["task"]==task]
                require([r["index"] for r in scores] == (expected[:4] if smoke else expected),
                        "Evaluation IDs changed")
                vals = {k:100*mean(r[k] for r in scores) for k in ("clean","robust","blank")}
                stats[stage,task] = vals
                print(stage, task, *(f"{v:.2f}" for v in vals.values()), f'{data["cka"]:.5f}')
                rows.append(dict(encoder=tag, stage=stage, task=task, **vals, cka=data["cka"]))
        for k in ("clean","robust"):
            print(k, "A forgetting (pp)", stats["A","A"][k]-stats["AB","A"][k],
                  "B gain (pp)", stats["AB","B"][k]-stats["A","B"][k])
    if rows and not smoke:
        dest = ROOT / "summary.csv"
        with dest.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(dest)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "prepare":
        prepare()
    elif action == "report":
        report()
    else:
        require(action in ("smoke","full") and sys.argv[2] in TAGS, "Unknown run")
        run(sys.argv[2], action=="smoke")
