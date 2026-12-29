"""F-I use the same trainer as B-E. No changes to the previous experiments."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from fare_compare import RESULTS, PILOT, SWEEP, CLASSES, read, per_class

# epochs, learning rate, previous experiment supplying the data split
RUNS = {"F": (5, 1e-5, "E"), "G": (10, 1e-5, "E"),
        "H": (10, 3e-6, "E"), "I": (40, 1e-5, "C")}


def check_split(info, reference):
    for k in ("seed", "train_ids", "holdout_ids", "batch_size", "shard"):
        if info[k] != reference[k]:
            raise ValueError(f"Pilot metadata mismatch in {k}")
    if set(info["train_ids"]) & set(info["holdout_ids"]):
        raise ValueError("Holdout overlap")


def train(name, folder):
    import torch
    import open_clip
    from torchvision import transforms as T
    import fare_sweep as sweep

    epochs, lr, split = RUNS[name]
    pilot = read(PILOT/"training.json")
    reference = read(SWEEP/split/"training.json")
    torch.manual_seed(pilot["seed"])
    model, _, prep = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device="cpu")
    ids, images = sweep.data(pilot, split, T.Compose(prep.transforms[:-1]))
    check_split(dict(pilot, train_ids=ids), reference)
    if len(ids) != (1000 if split=="C" else 4230) or pilot["batch_size"] != 32:
        raise ValueError("Unexpected training size or batch size")
    print(torch.cuda.get_device_name(), torch.__version__)
    # Add the plan only for this Python process. Reuse the original training loop.
    sweep.PLANS[name] = (epochs, lr)
    sweep.run(name, pilot, folder, model.visual.float().cuda(),
              prep.transforms[-1], ids, images)


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary(root):
    ref = RESULTS/"fare14/full"
    manifest = read(ref/"samples/cifar10.json")
    labels = manifest["labels"]
    if len(labels)!=1000 or len(set(manifest["ids"]))!=1000:
        raise ValueError("Expected 1000 CIFAR-10 examples")
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    rows, detail, history = [], [], []
    locations = {"CLIP":ref/"original/cifar10.json", "C":SWEEP/"C", "E":SWEEP/"E"}
    locations.update({name:root/name for name in RUNS})
    missing = []
    for name, folder in locations.items():
        path = folder if name=="CLIP" else folder/"full/fare4/cifar10.json"
        if not path.is_file():
            missing.append(name)
            continue
        d = read(path)
        if d["sample_hash"]!=digest or d["clean_n"]!=10000:
            raise ValueError(f"{name}: unmatched CIFAR-10 data")
        if d["clean_batch_disagreements"]:
            print("WARNING: clean predictions differ with batch size",name)
        counts = Counter(d["subset_predictions"])
        top, count = counts.most_common(1)[0]
        detail.extend(per_class(name, d, labels))
        row = dict(run=name, clean_pct=d["clean_pct"], subset_clean_pct=d["subset_clean_pct"],
                   robust2_pct=d["robust2_pct"], robust4_pct=d["robust4_pct"],
                   top_class=CLASSES[top], top_pct=count/10)
        for r in (2,4):
            mask = d[f"{r}/255"]["robust"]
            # Same exclusion in every run so that the denominator is fixed.
            other = [ok for ok,y in zip(mask,labels) if y!=5]
            row[f"non_dog{r}_pct"] = 100*sum(other)/len(other)
        row.update(n=0,epochs=0,updates=0,lr=0,cosine=1,variance=1,heldout_pgd="")
        if name!="CLIP":
            t = read(folder/"training.json")
            if name in RUNS:
                epochs,lr,split = RUNS[name]
                check_split(t, read(SWEEP/split/"training.json"))
                if (t["epochs"],t["lr"],t["history"][-1]["epoch"])!=(epochs,lr,epochs):
                    raise ValueError(f"{name}: wrong plan or incomplete training")
            h=t["history"][-1]
            row.update(n=len(t["train_ids"]),epochs=t["epochs"],updates=t["updates"],lr=t["lr"],
                       cosine=h["clean_cosine"],variance=h["variance_ratio"],heldout_pgd=h["pgd_l2_squared"])
            for h in t["history"]:
                history.append(dict(run=name,epoch=h["epoch"],updates=h["epoch"]*t["updates"]//t["epochs"],
                                    clean_l2=h["clean_l2_squared"],pgd_l2=h["pgd_l2_squared"],
                                    cosine=h["clean_cosine"],variance=h["variance_ratio"]))
        rows.append(row)
    if missing:
        raise SystemExit("Missing completed evaluations: "+", ".join(missing))
    write(root/"summary.csv", rows)
    write(root/"per_class.csv", detail)
    write(root/"heldout.csv", history)
    print("\nRun   clean    2/255    4/255    non-dog 2/255   non-dog 4/255   variance ratio")
    for r in rows:
        print("{run:5} {clean_pct:6.2f}%  {robust2_pct:6.2f}%  {robust4_pct:6.2f}%  "
              "{non_dog2_pct:12.2f}%   {non_dog4_pct:12.2f}%   {variance:10.4f}".format(**r))
    print("Results:",root)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action", choices=[*RUNS,"summary"])
    p.add_argument("array_id",type=int)
    args=p.parse_args()
    root=RESULTS/f"scale-{args.array_id}"
    if args.action=="summary":
        summary(root)
    else:
        train(args.action,root/args.action)
