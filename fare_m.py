"""Experiment M repeats L from OpenAI weights for ten epochs."""

import argparse
import csv
import json
import hashlib
import shutil
from collections import Counter
from pathlib import Path
from statistics import mean
import pyarrow.parquet as pq
from fare_j import BASE, SETS, KEYS, read, check, digest, decode

ROOT = BASE / "results"
J = ROOT / "J-8078530"
K = ROOT / "K-8083124"
L = ROOT / "L-8094149"
EPOCHS = 10
UPDATES = 33250


def plan():
    ref = read(L / "training.json")
    check(
        (
            ref["experiment"],
            ref["epochs"],
            ref["updates"],
            ref["batch_size"],
            ref["lr"],
            ref["pgd_steps"],
            ref["epsilon"],
            ref["step_size"],
        )
        == ("L", 2, 6650, 32, 1e-5, 10, 4 / 255, 1 / 255),
        "Unexpected L configuration",
    )
    paths = list(map(Path, ref["shards"]))
    check(len(set(paths)) == len(paths) == 25, "Expected 25 shards")
    sizes = []
    for path in paths:
        check(path.is_file(), f"Missing {path}. Run bash fare_l.sbatch prepare")
        file = pq.ParquetFile(path)
        check("image" in file.schema_arrow.names, f"Missing images in {path}")
        sizes.append(file.metadata.num_rows)
    ids, hold = [[tuple(x) for x in ref[key]] for key in ("train_ids", "holdout_ids")]
    check(
        len(ids) == 106400
        and len(hold) == 128
        and all(0 <= i < 25 and 0 <= r < sizes[i] for i, r in ids + hold),
        "Unexpected L split",
    )
    check(
        len(set(ids + hold)) == 106528 and len(set(i for i, _ in ids)) == 25,
        "Overlapping or incomplete split",
    )
    check(len(SETS) == 13, "Expected 13 transfer datasets")
    for name in SETS:
        sample = read(L / "full/samples" / f"{name}.json")
        stamp = hashlib.sha256(json.dumps(sample, sort_keys=True).encode()).hexdigest()
        check(len(set(sample["ids"])) == 1000, "Invalid evaluation sample count")
        for folder in (J, K, L):
            result = read(folder / "full/fare4" / f"{name}.json")
            check(result["sample_hash"] == stamp, f"Sample mismatch for {name}")
    print("M: 106,400 training rows, 128 held out, 25 shards, 10 epochs, 33250 updates")
    return ref, paths, ids, hold


def train(out):
    import open_clip
    import torch
    import fare_sweep
    from torchvision import transforms as T

    ref, paths, ids, hold = plan()
    check(not (out / "visual.pt").exists(), "Existing M checkpoint")
    folder = out / "full/samples"
    folder.mkdir(parents=True, exist_ok=True)
    for name in SETS:
        shutil.copyfile(L / "full/samples" / f"{name}.json", folder / f"{name}.json")
    torch.manual_seed(ref["seed"])
    model, _, prep = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device="cpu"
    )
    images = decode(paths, ids + hold, T.Compose(prep.transforms[:-1]))
    config = {
        key: ref[key]
        for key in (
            "seed",
            "batch_size",
            "shards",
            "holdout_ids",
            "pgd_steps",
            "epsilon",
            "step_size",
        )
    }
    config.update(
        reference=L.name,
        shards=list(map(str, paths)),
        torch_version=str(torch.__version__),
    )
    fare_sweep.PLANS["M"] = (EPOCHS, ref["lr"])
    fare_sweep.run(
        "M", config, out, model.visual.float().cuda(), prep.transforms[-1], ids, images
    )
    check(
        read(out / "training.json")["updates"] == UPDATES, "Unexpected M update count"
    )


def summary(out):
    check(
        (out / "visual.pt").is_file(),
        f"No checkpoint in {out}. Use the M training ID, or omit the ID.",
    )
    folders = {"J": J, "K": K, "L": L, "M": out}
    missing = [
        name for name in SETS if not (out / "full/fare4" / f"{name}.json").is_file()
    ]
    check(not missing, "Missing M results: " + ", ".join(missing))
    print("Comparing J, K and L with", out)
    ref, m = [read(p / "training.json") for p in (L, out)]
    for key in (
        "seed",
        "batch_size",
        "lr",
        "holdout_ids",
        "pgd_steps",
        "epsilon",
        "step_size",
        "train_ids",
        "shards",
    ):
        check(ref[key] == m[key], f"L/M differ in {key}")
    check(
        m["updates"] == UPDATES and m["epochs"] == 10 and len(m["history"]) == 11,
        "Incomplete M training",
    )
    for tag, entry in [
        ("L epoch 2", ref["history"][2]),
        ("M epoch 2", m["history"][2]),
        ("M epoch 10", m["history"][10]),
    ]:
        print(
            f"{tag}: variance ratio {entry['variance_ratio']:.4f}, cosine {entry['clean_cosine']:.4f}, PGD loss {entry['pgd_l2_squared']:.3f}"
        )
    hashes = {t: digest(p / "visual.pt") for t, p in folders.items()}
    rows = []
    print("Most frequent prediction on the clean subset (%)")
    print("Dataset              J      K      L      M")
    for name in SETS:
        row = {"dataset": name}
        data = {t: read(p / "full/fare4" / f"{name}.json") for t, p in folders.items()}
        for tag, d in data.items():
            check(
                d["checkpoint"] == hashes[tag]
                and d["dataset"] == name
                and d["model"] == "fare4"
                and d["attack_n"] == 1000
                and not d["smoke"]
                and d["iterations"] == 100,
                f"Wrong evaluation: {tag} {name}",
            )
            for field in (
                "code",
                "torch",
                "sample_hash",
                "clean_n",
                "attack_batch",
                "clean_batch",
                "seed",
                "ce_restarts",
                "targeted_restarts",
            ):
                check(d[field] == data["J"][field], f"{tag} {name}: mismatched {field}")
            counts = Counter(d["subset_predictions"])
            check(sum(counts.values()) == 1000, "Missing predictions")
            top, n = counts.most_common(1)[0]
            row[tag + "_top_id"] = top
            row[tag + "_top_pct"] = n / 10
            row[tag + "_classes_predicted"] = len(counts)
            if d["clean_batch_disagreements"] or any(
                d[r]["recheck_disagreements"] for r in ("2/255", "4/255")
            ):
                print("Review prediction disagreements:", name, tag)
        print(
            f"{name:16}"
            + "".join(f"{row[t + '_top_pct']:7.1f}" for t in folders)
            + ("  M predicts only one class" if row["M_classes_predicted"] == 1 else "")
        )
        for key in KEYS + ["subset_clean_pct"]:
            for t, d in data.items():
                row[t + "_" + key] = d[key]
            for t in ("J", "K", "L"):
                row[f"M_minus_{t}_{key}_pp"] = data["M"][key] - data[t][key]
        rows.append(row)
    path = out / "J_vs_K_vs_L_vs_M.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for title, group in [
        ("Unweighted mean over 13 transfer datasets", rows),
        ("Diagnostic mean excluding PCAM", [r for r in rows if r["dataset"] != "pcam"]),
    ]:
        print(title)
        for key, refval in zip(KEYS, [48.6, 33.7, 21.9]):
            jv, kv, lv, mv = [mean(r[t + "_" + key] for r in group) for t in folders]
            extra = f" | M-paper {mv - refval:+.3f} pp" if len(group) == 13 else ""
            print(
                f"{key}: J {jv:.3f}% | K {kv:.3f}% | L {lv:.3f}% | M {mv:.3f}% | L-K {lv - kv:+.3f} pp | M-L {mv - lv:+.3f} pp | M-K {mv - kv:+.3f} pp{extra}"
            )
            print(
                f"  Effect of 8 extra epochs: small {kv - jv:+.3f} pp, large {mv - lv:+.3f} pp, difference {(mv - lv) - (kv - jv):+.3f} pp"
            )
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "train", "summary"))
    parser.add_argument("job", type=int, nargs="?")
    args = parser.parse_args()
    if args.action == "check":
        plan()
    elif args.job:
        (train if args.action == "train" else summary)(ROOT / f"M-{args.job}")
    elif args.action == "summary":
        runs = [p for p in ROOT.glob("M-*") if p.is_dir() and p.name[2:].isdigit()]
        if len(runs) != 1:
            parser.error(
                "Supply the M training ID. Found: " + ", ".join(p.name for p in runs)
            )
        summary(runs[0])
    else:
        parser.error("Missing training ID")
