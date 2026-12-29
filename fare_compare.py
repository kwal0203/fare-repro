"""Compare saved CIFAR-10 results and train two schedule variants of C."""
import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

BASE = Path(os.getenv("FARE_BASE", "/storage/ice1/8/7/kwalter35/fare-repro"))
RESULTS = BASE/"results"
PILOT = RESULTS/"pilot-8060868"
SWEEP = RESULTS/"sweep-8061053"
CLASSES = "airplane automobile bird cat deer dog frog horse ship truck".split()


def read(p):
    return json.loads(p.read_text())


def schedule(arm, steps):
    # Scale 1,400/20,000 to 22/320. Reach peak on update 22.
    warm = max(1, round(steps*0.07))
    rates = []
    for i in range(1,steps+1):
        if i <= warm:
            scale = i/warm
        elif arm == "warm":
            scale = 1.
        elif arm == "cosine":
            scale = (1+math.cos(math.pi*(i-warm)/(steps-warm+1)))/2
        else:
            raise ValueError(arm)
        rates.append(1e-5*scale)
    return rates


def per_class(name, d, labels):
    pred = d["subset_predictions"]
    n = len(labels)
    if len(pred)!=n or set(pred)-set(range(10)):
        raise ValueError("Invalid clean predictions")
    rows = []
    for k,cls in enumerate(CLASSES):
        ids = [i for i,y in enumerate(labels) if y==k]
        if not ids:
            raise ValueError("Missing class "+cls)
        clean = sum(pred[i]==k for i in ids)
        rows.append(dict(run=name, label=cls, n=len(ids), predicted=pred.count(k),
                         clean=clean, clean_pct=100*clean/len(ids)))
    top = Counter(pred).most_common(1)[0][0]
    print(f"\n{name}: clean {d['clean_pct']:.2f}% (full), {d['subset_clean_pct']:.1f}% (subset); "
          f"most predicted {CLASSES[top]} {100*pred.count(top)/n:.1f}%")
    for radius in (2,4):
        r = d[f"{radius}/255"]
        mask = r["robust"]
        if len(mask)!=n or any(ok and (p!=y or q!=y) for ok,p,q,y in zip(mask,pred,r["predictions"],labels)):
            raise ValueError("Inconsistent survivor labels")
        total = sum(mask)
        if not math.isclose(total*100/n,d[f"robust{radius}_pct"],abs_tol=1e-6):
            raise ValueError("Inconsistent aggregate")
        for k,row in enumerate(rows):
            nr = sum(ok for y,ok in zip(labels,mask) if y==k)
            row[f"robust{radius}"] = nr
            row[f"robust{radius}_pct"] = 100*nr/row["n"]
            row[f"survival{radius}_given_clean_pct"] = 100*nr/row["clean"] if row["clean"] else ""
        counts = [row[f"robust{radius}"] for row in rows]
        rest = 100*(total-counts[top])/(n-rows[top]["n"])
        print(f"  {radius}/255: {total}/{n} robust; {counts[top]}/{total} in {CLASSES[top]} class; "
              f"excluding true {CLASSES[top]}: {rest:.2f}%" if total else f"  {radius}/255: no survivors")
        if total:
            print("    "+", ".join(f"{CLASSES[i]} {v}/{rows[i]['n']}" for i,v in enumerate(counts) if v))
        if r.get("recheck_disagreements",0):
            print("  Warning: attack recheck disagreements:",r["recheck_disagreements"])
    return rows


def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Saved",path)


def report(job):
    ref = RESULTS/"fare14/full"
    manifest = read(ref/"samples/cifar10.json")
    digest = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    labels = manifest["labels"]
    if len(labels)!=1000 or len(set(manifest["ids"]))!=1000:
        raise ValueError("Expected 1000 distinct test images")
    locations = {"CLIP":ref/"original/cifar10.json","A":PILOT}
    locations.update({k:SWEEP/k for k in "BCDE"})
    out=SWEEP
    if job:
        out=RESULTS/f"warmup-{job}"
        locations.update({k:out/k for k in ("warm","cosine")})
    print("Always-predict-class accuracy on this subset (%):")
    print(" ".join(f"{c}={labels.count(k)/10:.1f}" for k,c in enumerate(CLASSES)))
    ref_train=read(SWEEP/"C/training.json")
    detail,history=[],[]
    for name,path in locations.items():
        d=read(path if name=="CLIP" else path/"full/fare4/cifar10.json")
        if d["sample_hash"]!=digest:
            raise ValueError(f"{name}: sample mismatch")
        detail.extend(per_class(name,d,labels))
        if name in ("C","warm","cosine"):
            t=read(path/"training.json")
            for key in ("train_ids","holdout_ids","batch_size","seed","epochs","shard"):
                if t[key]!=ref_train[key]:
                    raise ValueError(f"{name}: mismatch in {key}")
            for h in t["history"]:
                history.append(dict(run=name,**{k:h[k] for k in ("epoch","clean_cosine","variance_ratio","clean_l2_squared","pgd_l2_squared")}))
    write(out/"per_class.csv",detail)
    write(out/"heldout.csv",history)
    for row in history:
        if row["epoch"] in (1,10):
            print("{run} epoch {epoch}: variance ratio {variance_ratio:.4f}, cosine {clean_cosine:.4f}, PGD loss {pgd_l2_squared:.3f}".format(**row))


def run(name, pilot, out, teacher, norm, train, images):
    epochs, lr = 10, 1e-5
    seed, bs = pilot["seed"], pilot["batch_size"]
    teacher.eval().requires_grad_(False)
    student = copy.deepcopy(teacher).requires_grad_(True)
    device = next(student.parameters()).device
    opt = torch.optim.AdamW(student.parameters(), lr=lr, betas=(.9,.95), weight_decay=1e-4)
    n = len(train)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(pilot, experiment=name, epochs=epochs, lr=lr, train_ids=train, history=[],
                  updates=epochs*math.ceil(n/bs))
    report["learning_rates"] = schedule(name, report["updates"])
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
                update = (epoch-1)*math.ceil(n/bs)+step
                opt.param_groups[0]["lr"] = report["learning_rates"][update-1]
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


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["report","warm","cosine"])
    p.add_argument("job",type=int,nargs="?")
    args=p.parse_args()
    if args.mode=="report":
        report(args.job)
    else:
        if not args.job:
            p.error("Supply the array job ID")
        import copy
        import torch
        import open_clip
        from torch.nn.functional import cosine_similarity
        from torchvision import transforms as T
        from fare_sweep import data
        from fare_train import distance, pgd
        pilot=read(PILOT/"training.json")
        ref=read(SWEEP/"C/training.json")
        for key in ("train_ids","holdout_ids","batch_size","seed","shard"):
            if pilot[key]!=ref[key]:
                raise ValueError(f"A/C mismatch: {key}")
        torch.manual_seed(pilot["seed"])
        model,_,prep=open_clip.create_model_and_transforms("ViT-B-32",pretrained="openai",device="cpu")
        ids,images=data(pilot,"C",T.Compose(prep.transforms[:-1]))
        run(args.mode,pilot,RESULTS/f"warmup-{args.job}"/args.mode,model.visual.float().cuda(),prep.transforms[-1],ids,images)
