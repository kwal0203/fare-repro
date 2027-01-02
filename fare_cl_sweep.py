"""Matched projector sweep. Original continual-v1 results are read-only."""
import csv
import math
import random
import sys
from pathlib import Path
from statistics import mean

import torch
import fare_continual as c
import fare_transfer as t
from fare_transfer import require, digest, save
from fare_continual import read, TASKS, STAGES

SETTINGS = {"base": (1e-4, 1), "N": (1e-4, 10), "O": (1e-3, 1), "P": (1e-3, 10)}


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def paths(tag):
    return c.ROOT / tag, c.ROOT / "sweep-v1" / tag


def provenance(tag):
    base, _ = paths(tag)
    meta = read(base/"meta.json")
    expected = dict(script=digest(Path(c.__file__)), transfer=digest(Path(t.__file__)),
                    split=digest(c.MAN), model=t.LLREV, steps=10)
    require(meta["config"] == expected and meta["tag"] == tag, "Baseline protocol changed")
    files = [base/f"{s}.pt" for s in STAGES]
    files += [base/f"{s}-{a}.{ext}" for s in STAGES for a in TASKS for ext in ("pt","json")]
    return dict(baseline=meta, files={p.name:digest(p) for p in files}, sweep=digest(Path(__file__)))


def train(adapter, examples, task, lr, epochs):
    items = list(examples)
    require(len(items) == 96, "Wrong train size")
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.0)
    old = adapter.up.weight.detach().clone()
    losses = []
    for epoch in range(epochs):
        order = items.copy()
        random.Random((100 if task == "A" else 101) + epoch*2).shuffle(order)
        opt.zero_grad(set_to_none=True)
        for i, (x, score, r) in enumerate(order, 1):
            loss = -score(x).log_softmax(0)[r["answer"]]
            require(torch.isfinite(loss), "Nonfinite CE")
            losses.append(loss.item())
            (loss/4).backward()
            if i % 4 == 0:
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
        print(task, "epoch", epoch+1, "mean online CE", mean(losses[-96:]))
    require(not torch.equal(old, adapter.up.weight), "No adapter update")
    return losses


def run(tag, name):
    import open_clip
    from PIL import Image
    from torchvision import transforms as T
    from transformers import AutoTokenizer, LlavaForConditionalGeneration
    base, root = paths(tag)
    lr, epochs = SETTINGS[name]
    rows = c.checked()
    prov = provenance(tag)
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(provenance=prov, lr=lr, epochs=epochs)
    if (out/"config.json").exists():
        require(read(out/"config.json") == cfg, "Existing run mismatch")
    save(out/"config.json", cfg)
    ready = read(t.ROOT/"ready.json")
    require(ready == dict(model=t.LLREV, vision=digest(t.VISION),
                          manifest=digest(t.DATA/"manifest.json")), "Transfer assets changed")
    sha = digest(t.CKPT) if tag == "fare" else ready["vision"]
    require(sha == prov["baseline"]["sha"], "Wrong encoder")
    print(name, tag, lr, epochs, sha, torch.cuda.get_device_name(), torch.__version__)
    torch.manual_seed(0)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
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
    adapter = c.adapt(model)
    def examples(task, part):
        subset = [r for r in rows if r["task"] == task and r["part"] == part]
        for r in (subset):
            with Image.open(c.ROOT/r["file"]) as im:
                x = crop(im.convert("RGB")).unsqueeze(0).cuda()
            yield x, t.make_scorer(model, vision, norm, tok, r["choices"]), r
    tests = {task: list(examples(task, "test")) for task in TASKS}
    weight_norm = float(model.multi_modal_projector.linear_2.weight.float().norm())
    require(weight_norm > 0, "Zero projector")
    adapter.load_state_dict(load(base/"initial.pt")["adapter"])
    # Check baseline identity before reusing the initial predictions.
    for task in TASKS:
        x, score, row = tests[task][0]
        ref = read(base/f"initial-{task}.json")["rows"][0]
        with torch.no_grad():
            logits = score(x)
        require(row["index"] == ref["index"] and torch.isfinite(logits).all(), "Bad initial probe")
        print(task, "initial probe max logit difference", float((logits.cpu()-torch.tensor(ref["logits"])).abs().max()))
    for stage in ("A", "AB"):
        path = out/f"{stage}.pt"
        if path.exists():
            adapter.load_state_dict(load(path)["adapter"])
        else:
            adapter.requires_grad_(True)
            task = stage[-1]
            losses = train(adapter, examples(task, "train"), task, lr, epochs)
            torch.save(dict(adapter=adapter.state_dict(), losses=losses), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        adapter.requires_grad_(False)
        for task in TASKS:
            dest = out/f"{stage}-{task}.json"
            if dest.exists() and dest.with_suffix(".pt").exists():
                continue
            print(stage, task)
            res, z = c.evaluate(tests[task], vision, norm, model, 10)
            torch.save(z, dest.with_suffix(".pt"))
            save(dest, dict(rows=res, cka=c.cka(load(base/f"initial-{task}.pt"), z)))
    save(out/"done.json", dict(weight_norm=weight_norm, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__)))
    print("Completed", tag, name)


def delta_norm(state):
    up, down = state["up.weight"].double(), state["down.weight"].double()
    return math.sqrt(float(((up.T @ up) * (down @ down.T)).sum()))


def measure(folder, stage, task, ids, ref):
    path = folder/f"{stage}-{task}.json"
    data = read(path)["rows"]
    require([r["index"] for r in data] == ids and len(ids)==64, "Mismatched test IDs")
    require(all(r["robust"] <= r["clean"] and r["linf"] <= 4/255+1e-6 for r in data),
            "Invalid attack result")
    z = load(path.with_suffix(".pt"))
    logits = torch.tensor([r["logits"] for r in data], dtype=torch.float64)
    ce = torch.nn.functional.cross_entropy(logits, torch.tensor([r["answer"] for r in data]))
    return dict(clean=100*mean(r["clean"] for r in data), robust=100*mean(r["robust"] for r in data),
                ce=float(ce), cka=c.cka(ref,z), feature_change_pct=100*float((z-ref).norm()/ref.norm()))


def report(tag):
    base, root = paths(tag)
    prov = provenance(tag)
    rows = read(c.MAN)["rows"]
    ids = {a:[r["index"] for r in rows if r["task"]==a and r["part"]=="test"] for a in TASKS}
    refs = {a:load(base/f"initial-{a}.pt") for a in TASKS}
    folders = {"base":base}
    norm = None
    for name in ("N","O","P"):
        folder = root/name
        if not (folder/"done.json").exists():
            print(name, "incomplete")
            continue
        lr, epochs = SETTINGS[name]
        require(read(folder/"config.json")==dict(provenance=prov,lr=lr,epochs=epochs), "Run mismatch")
        w = read(folder/"done.json")["weight_norm"]
        require(norm is None or math.isclose(norm,w,rel_tol=1e-5), "Projector mismatch")
        norm = w
        folders[name] = folder
    print(tag, "all accuracy changes in percentage points")
    summary, details = [], []
    for name, folder in folders.items():
        stats = {}
        lr, epochs = SETTINGS[name]
        print(name, "stage task clean% robust% test-CE CKA-initial feature-change% adapter/W2%")
        for stage in STAGES:
            src = base if stage=="initial" else folder
            ck = load(src/f"{stage}.pt")
            dn = delta_norm(ck["adapter"])
            ratio = 100*dn/norm if norm else None
            losses = ck["losses"]
            for task in TASKS:
                v = measure(src,stage,task,ids[task],refs[task])
                stats[stage,task] = v
                print(stage, task, f"{v['clean']:.2f} {v['robust']:.2f} {v['ce']:.5f} "
                      f"{v['cka']:.10f} {v['feature_change_pct']:.6f}",
                      f"{ratio:.6f}" if ratio is not None else "pending")
                details.append(dict(run=name,lr=lr,epochs=epochs,stage=stage,task=task,**v,
                                    adapter_norm=dn,adapter_over_W2_pct=ratio,
                                    online_ce_first=mean(losses[:96]) if losses else None,
                                    online_ce_last=mean(losses[-96:]) if losses else None))
        rec = dict(run=name)
        for metric in ("clean","robust"):
            a = stats["A","A"][metric]
            vals = dict(A_gain=a-stats["initial","A"][metric],
                        A_forgetting=a-stats["AB","A"][metric],
                        B_gain=stats["AB","B"][metric]-stats["A","B"][metric])
            rec.update({metric+"_"+k:v for k,v in vals.items()})
        summary.append(rec)
    root.mkdir(exist_ok=True,parents=True)
    for filename, records in [("details.csv",details),("summary.csv",summary)]:
        with (root/filename).open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(*summary[0])
    for rec in summary:
        print(*rec.values())
    print(root)


if __name__ == "__main__":
    action, tag = sys.argv[1:3]
    require(tag in c.TAGS, "Specify original or fare")
    if action == "report":
        report(tag)
    elif action == "check":
        provenance(tag)
        print("Baseline verified",tag)
    elif action in ("N","O","P"):
        run(tag,action)
    else:
        raise SystemExit("Unknown action")
