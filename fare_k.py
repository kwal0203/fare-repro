"""K repeats J from OpenAI weights for ten epochs on the same five shards."""

import argparse
import csv
import json
import hashlib
import shutil
from collections import Counter
from pathlib import Path
from statistics import mean
import pyarrow.parquet as pq
from fare_j import BASE, G, SETS, KEYS, read, check, digest, decode

ROOT = BASE / "results"
J = ROOT / "J-8078530"
EPOCHS = 10
UPDATES = 6650


def plan():
    j = read(J / "training.json")
    check(
        (j["experiment"], j["epochs"], j["updates"], j["batch_size"], j["lr"])
        == ("J", 2, 1330, 32, 1e-5),
        "Unexpected J configuration",
    )
    paths = list(map(Path, j["shards"]))
    ids, hold = [[tuple(row) for row in j[key]] for key in ("train_ids", "holdout_ids")]
    check(
        len(paths) == len(set(paths)) == 5
        and len(ids) == 21280
        and len(hold) == 128
        and len(set(ids + hold)) == 21408,
        "Unexpected or overlapping J split",
    )
    sizes = [pq.ParquetFile(p).metadata.num_rows for p in paths]
    check(
        all(0 <= k < 5 and 0 <= i < sizes[k] for k, i in ids + hold),
        "Invalid shard or row",
    )
    check(len(SETS) == 13, "Expected 13 transfer datasets")
    for name in SETS:
        sample = read(J / "full/samples" / f"{name}.json")
        result = read(J / "full/fare4" / f"{name}.json")
        stamp = hashlib.sha256(json.dumps(sample, sort_keys=True).encode()).hexdigest()
        check(
            len(set(sample["ids"])) == 1000 and stamp == result["sample_hash"],
            f"Invalid J sample manifest for {name}",
        )
        check(
            (G / "full/fare4" / f"{name}.json").is_file(),
            f"Missing G results for {name}",
        )
    print(
        "K uses J's 21,280 training rows, 128 held-out rows and 13 evaluation subsets."
    )
    print("10 epochs, 6650 updates, batch 32, learning rate 1e-5")
    return j, paths, ids, hold


def train(out):
    import open_clip
    import torch
    import fare_sweep
    from torchvision import transforms as T

    j, paths, ids, hold = plan()
    check(not (out / "visual.pt").exists(), "Existing K checkpoint")
    folder = out / "full/samples"
    folder.mkdir(parents=True, exist_ok=True)
    for name in SETS:
        shutil.copyfile(J / "full/samples" / f"{name}.json", folder / f"{name}.json")
    torch.manual_seed(j["seed"])
    model, _, prep = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device="cpu"
    )
    images = decode(paths, ids + hold, T.Compose(prep.transforms[:-1]))
    config = {
        key: j[key]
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
    config.update(reference=J.name, torch_version=str(torch.__version__))
    fare_sweep.PLANS["K"] = (EPOCHS, j["lr"])
    fare_sweep.run(
        "K", config, out, model.visual.float().cuda(), prep.transforms[-1], ids, images
    )
    check(
        read(out / "training.json")["updates"] == UPDATES, "Unexpected K update count"
    )


def summary(out):
    check(
        (out / "visual.pt").is_file(),
        f"No checkpoint in {out}. Use the K training ID, or omit the ID.",
    )
    folders = {"G": G, "J": J, "K": out}
    missing = [
        name for name in SETS if not (out / "full/fare4" / f"{name}.json").is_file()
    ]
    check(not missing, "Missing K results: " + ", ".join(missing))
    print("Comparing G and J with", out)
    j, k = [read(p / "training.json") for p in (J, out)]
    for key in (
        "seed",
        "batch_size",
        "lr",
        "shards",
        "train_ids",
        "holdout_ids",
        "pgd_steps",
        "epsilon",
        "step_size",
    ):
        check(j[key] == k[key], f"Different J/K training field: {key}")
    check(k["updates"] == UPDATES and len(k["history"]) == 11, "Incomplete K training")
    for tag, entry in [
        ("J epoch 2", j["history"][2]),
        ("K epoch 2", k["history"][2]),
        ("K epoch 10", k["history"][10]),
    ]:
        print(
            f"{tag}: variance ratio {entry['variance_ratio']:.4f}, cosine {entry['clean_cosine']:.4f}, PGD loss {entry['pgd_l2_squared']:.3f}"
        )
    hashes = {t: digest(p / "visual.pt") for t, p in folders.items()}
    rows = []
    print("Most frequent prediction on the clean subset (%)")
    print("Dataset              G      J      K")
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
            + ("  K predicts only one class" if row["K_classes_predicted"] == 1 else "")
        )
        for key in KEYS + ["subset_clean_pct"]:
            for t, d in data.items():
                row[t + "_" + key] = d[key]
            for t in ("G", "J"):
                row[f"K_minus_{t}_{key}_pp"] = data["K"][key] - data[t][key]
        rows.append(row)
    path = out / "G_vs_J_vs_K.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Unweighted mean over 13 transfer datasets")
    for key, ref in zip(KEYS, [48.6, 33.7, 21.9]):
        g, jv, kv = [mean(r[t + "_" + key] for r in rows) for t in folders]
        print(
            f"{key}: G {g:.3f}% | J {jv:.3f}% | K {kv:.3f}% | K-J {kv - jv:+.3f} pp | K-G {kv - g:+.3f} pp | K-paper {kv - ref:+.3f} pp"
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
        (train if args.action == "train" else summary)(ROOT / f"K-{args.job}")
    elif args.action == "summary":
        runs = [p for p in ROOT.glob("K-*") if p.is_dir() and p.name[2:].isdigit()]
        if len(runs) != 1:
            parser.error(
                "Supply the K training ID. Found: " + ", ".join(p.name for p in runs)
            )
        summary(runs[0])
    else:
        parser.error("Missing training ID")
