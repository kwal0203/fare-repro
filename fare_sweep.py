"""FARE pilot comparisons B-E, matched to the saved split from A."""
import argparse
import copy
import csv
import io
import json
import math
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.nn.functional import cosine_similarity
from torchvision import transforms as T
from fare_train import distance, pgd

PLANS = {"A":(2,1e-5), "B":(5,1e-5), "C":(10,1e-5), "D":(2,1e-6), "E":(2,1e-5)}
NAMES = "airplane automobile bird cat deer dog frog horse ship truck".split()

def load(path):
    return json.loads(path.read_text())

def data(pilot, name, transform):
    shard = Path(pilot["shard"])
    pf = pq.ParquetFile(shard)
    total = pf.metadata.num_rows
    train = list(pilot["train_ids"])
    hold = pilot["holdout_ids"]
    used = set(train + hold)
    if len(train)!=1000 or len(hold)!=128 or len(used)!=1128 or min(used)<0 or max(used)>=total:
        raise ValueError("Expected the original 1,000 / 128 pilot split")
    if name == "E":
        extra = sorted(set(range(total)) - used)
        random.Random(pilot["seed"]).shuffle(extra)
        train.extend(extra)
    ids = train + hold
    positions = {j:i for i,j in enumerate(ids)}
    images = torch.empty(len(ids),3,224,224)
    i = filled = 0
    for batch in pf.iter_batches(batch_size=64, columns=["image"]):
        for row in batch.column(0):
            if i in positions:
                item = row.as_py()
                raw = item["bytes"] if isinstance(item, dict) else item
                with Image.open(io.BytesIO(raw)) as im:
                    images[positions[i]] = transform(im.convert("RGB"))
                filled += 1
            i += 1
    if filled != len(ids):
        raise RuntimeError("Missing ImageNet rows")
    return train, images

def run(name, pilot, out, teacher, norm, train, images):
    epochs, lr = PLANS[name]
    seed, bs = pilot["seed"], pilot["batch_size"]
    teacher.eval().requires_grad_(False)
    student = copy.deepcopy(teacher).requires_grad_(True)
    device = next(student.parameters()).device
    opt = torch.optim.AdamW(student.parameters(), lr=lr, betas=(.9,.95), weight_decay=1e-4)
    n = len(train)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(pilot, experiment=name, epochs=epochs, lr=lr, train_ids=train, history=[],
                  updates=epochs*math.ceil(n/bs))
    print(name, "images", n, "epochs", epochs, "lr", lr, "updates", report["updates"])
    for epoch in range(epochs+1):
        row = {"epoch":epoch}
        if epoch:
            student.train()
            torch.manual_seed(seed+epoch)
            total = 0.
            for step, idx in enumerate(torch.randperm(n).split(bs),1):
                x = images[idx].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    target = teacher(norm(x))
                adv = pgd(student,norm,x,target)
                loss = distance(student(norm(adv)),target)
                loss.backward()
                g = torch.nn.utils.clip_grad_norm_(student.parameters(),float("inf"),error_if_nonfinite=True)
                if g.item()==0:
                    raise RuntimeError("Zero gradient")
                opt.step()
                total += len(idx)*loss.item()
                if step%16==0:
                    print("epoch",epoch,"step",step,"loss",loss.item())
            row["training_loss"] = total/n
        student.eval()
        torch.manual_seed(seed+10000)
        refs, clean, attacked = [], [], []
        for x in images[n:].split(bs):
            x = x.to(device)
            with torch.no_grad():
                target = teacher(norm(x))
                refs.append(target)
                clean.append(student(norm(x)))
            adv = pgd(student,norm,x,target)
            with torch.no_grad():
                attacked.append(student(norm(adv)))
        r,c,z = map(torch.cat,(refs,clean,attacked))
        row.update(clean_l2_squared=distance(c,r).item(), pgd_l2_squared=distance(z,r).item(),
                   clean_cosine=cosine_similarity(c,r).mean().item(),
                   variance_ratio=(c.var(0).sum()/r.var(0).sum()).item())
        report["history"].append(row)
        print("Held out",row,flush=True)
        (out/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    tmp = out/"visual.tmp"
    torch.save({"vision_encoder_state_dict":student.state_dict()},tmp)
    tmp.replace(out/"visual.pt")

def summary(base, pilot, root):
    ref = load(base/"results/fare14/full/original/cifar10.json")
    rows=[]
    pa=load(pilot/"training.json")
    for name in ["CLIP",*PLANS]:
        folder = pilot if name=="A" else root/name
        if name=="CLIP":
            d=ref
            h=pa["history"][0]
            t=dict(train_ids=[],epochs=0,lr=0)
        else:
            path=folder/"full/fare4/cifar10.json"
            if not path.exists():
                print("Missing:",name)
                continue
            d=load(path)
            t=load(folder/"training.json")
            h=t["history"][-1]
            if t["holdout_ids"]!=pa["holdout_ids"] or set(t["train_ids"]) & set(pa["holdout_ids"]):
                raise RuntimeError("Invalid split for "+name)
        if d["sample_hash"]!=ref["sample_hash"]:
            raise RuntimeError("Mismatched CIFAR-10 sample IDs for "+name)
        counts=Counter(d["subset_predictions"])
        label,num=counts.most_common(1)[0]
        row=dict(run=name,n=len(t["train_ids"]),epochs=t["epochs"],lr=t["lr"],
                 clean=d["clean_pct"],robust2=d["robust2_pct"],robust4=d["robust4_pct"],
                 holdout_pgd=round(h["pgd_l2_squared"],3),
                 cosine=round(h.get("clean_cosine",1),4) if name!="A" else "",
                 var_ratio=round(h.get("variance_ratio",1),4) if name!="A" else "",
                 top_class=NAMES[label],top_pct=round(100*num/len(d["subset_predictions"]),2))
        row.update({k:counts[i] for i,k in enumerate(NAMES)})
        rows.append(row)
        print(f"{name:5} clean {row['clean']:6.2f}% | 2/255 {row['robust2']:5.2f}% | 4/255 {row['robust4']:5.2f}% | PGD loss {row['holdout_pgd']:7.3f} | top {NAMES[label]} {row['top_pct']}%")
    root.mkdir(parents=True,exist_ok=True)
    with (root/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(root/"summary.csv")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["B","C","D","E","summary"])
    p.add_argument("base",type=Path)
    p.add_argument("pilot",type=Path)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    if a.mode=="summary":
        summary(a.base,a.pilot,a.root)
    else:
        import open_clip
        pilot=load(a.pilot/"training.json")
        torch.manual_seed(pilot["seed"])
        model,_,prep=open_clip.create_model_and_transforms("ViT-B-32",pretrained="openai",device="cpu")
        train,images=data(pilot,a.mode,T.Compose(prep.transforms[:-1]))
        run(a.mode,pilot,a.root/a.mode,model.visual.float().cuda(),prep.transforms[-1],train,images)
