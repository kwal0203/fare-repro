"""Experiment J. Reuse G's trainer and held-out rows. See fare_j.sbatch."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys

import pyarrow.parquet as pq

BASE = Path(os.environ.get("FARE_BASE", "/storage/ice1/8/7/kwalter35/fare-repro"))
G = BASE / "results/scale-8075438/G"
SETS = list(json.loads(Path(__file__).with_name("fare14_manifest.json").read_text()))
SETS.remove("imagenet")
KEYS = ["clean_pct", "robust2_pct", "robust4_pct"]


def read(path):
    return json.loads(path.read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def split(g, sizes):
    hold = g["holdout_ids"]
    orig = g["train_ids"]
    check(
        len(orig) == 4230
        and len(hold) == 128
        and len(set(orig + hold)) == sizes[0] == 4358
        and set(orig + hold) == set(range(sizes[0])),
        "Incompatible G split",
    )
    check(
        (g["updates"], g["epochs"], g["batch_size"], g["lr"]) == (1330, 10, 32, 1e-5),
        "Unexpected G settings",
    )
    # Two full passes, matching G exactly on number of AdamW updates.
    n = g["updates"] * g["batch_size"] // 2
    extra = [(k, i) for k, s in enumerate(sizes) if k for i in range(s)]
    check(len(extra) >= n - len(orig), "Too few rows in shards 1-4")
    ids = [(0, i) for i in orig] + random.Random(g["seed"]).sample(extra, n - len(orig))
    check(
        len(set(ids)) == n and not set(ids).intersection((0, i) for i in hold),
        "Split overlap",
    )
    return ids, [(0, i) for i in hold]


def plan():
    g = read(G / "training.json")
    first = Path(g["shard"])
    paths = [first] + [
        first.with_name(f"train-{i:05d}-of-00294.parquet") for i in range(1, 5)
    ]
    sizes = []
    for p in paths:
        pf = pq.ParquetFile(p)
        check("image" in pf.schema_arrow.names, f"No image column in {p}")
        sizes.append(pf.metadata.num_rows)
    ids, hold = split(g, sizes)
    check(len(SETS) == 13, "Expected 13 transfer datasets")
    for name in SETS:
        path = G / "full/samples" / f"{name}.json"
        check(
            path.exists() and len(read(path)["ids"]) == 1000,
            f"Invalid G sample list: {path}",
        )
        check(
            (G / "full/fare4" / f"{name}.json").is_file(), f"Missing G results: {name}"
        )
    print(
        "Shard sizes:",
        sizes,
        "Training rows per shard:",
        dict(Counter(i for i, _ in ids)),
    )
    print(
        "J:",
        len(ids),
        "training images,",
        len(hold),
        "held out, 2 epochs, 1330 updates",
    )
    return g, paths, ids, hold


def decode(paths, keys, transform):
    import io
    import torch
    from PIL import Image

    positions = {key: j for j, key in enumerate(keys)}
    images = torch.empty(len(keys), 3, 224, 224, dtype=torch.float32)
    filled = 0
    for k, path in enumerate(paths):
        i = 0
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=32, columns=["image"]
        ):
            for cell in batch.column(0):
                pos = positions.get((k, i))
                i += 1
                if pos is None:
                    continue
                item = cell.as_py()
                raw = item["bytes"] if isinstance(item, dict) else item
                with Image.open(io.BytesIO(raw)) as im:
                    images[pos] = transform(im.convert("RGB"))
                filled += 1
        print("Decoded", filled, "images")
    check(filled == len(keys), "Incomplete training data")
    return images


def train(out):
    import open_clip
    import torch
    import fare_sweep
    from torchvision import transforms as T

    g, paths, ids, hold = plan()
    check(not (out / "visual.pt").exists(), "Training output already exists")
    folder = out / "full/samples"
    folder.mkdir(parents=True, exist_ok=True)
    for name in SETS:
        shutil.copyfile(G / "full/samples" / f"{name}.json", folder / f"{name}.json")
    torch.manual_seed(g["seed"])
    model, _, prep = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device="cpu"
    )
    images = decode(paths, ids + hold, T.Compose(prep.transforms[:-1]))
    config = dict(
        seed=g["seed"],
        batch_size=32,
        shards=list(map(str, paths)),
        holdout_ids=hold,
        pgd_steps=10,
        epsilon=4 / 255,
        step_size=1 / 255,
        reference="scale-8075438/G",
        torch_version=str(torch.__version__),
    )
    fare_sweep.PLANS["J"] = (2, 1e-5)
    fare_sweep.run(
        "J", config, out, model.visual.float().cuda(), prep.transforms[-1], ids, images
    )
    info = read(out / "training.json")
    check(info["updates"] == 1330, "Unexpected number of updates")
    print(
        "Epoch 0 holdout PGD loss G / J:",
        g["history"][0]["pgd_l2_squared"],
        info["history"][0]["pgd_l2_squared"],
    )


def summary(out):
    jhash = digest(out / "visual.pt")
    rows = []
    missing = []
    for name in SETS:
        path = out / "full/fare4" / f"{name}.json"
        if not path.exists():
            missing.append(name)
            continue
        g = read(G / "full/fare4" / path.name)
        j = read(path)
        check(
            j["checkpoint"] == jhash and j["dataset"] == name and j["model"] == "fare4",
            f"Wrong checkpoint or dataset: {name}",
        )
        for key in [
            "code",
            "torch",
            "sample_hash",
            "clean_n",
            "attack_n",
            "iterations",
            "attack_batch",
            "clean_batch",
        ]:
            check(j[key] == g[key], f"{name}: G and J differ in {key}")
        check(j["attack_n"] == 1000 and not j["smoke"], "Incomplete evaluation")
        row = {"dataset": name}
        for key in KEYS:
            row["G_" + key] = g[key]
            row["J_" + key] = j[key]
            row["delta_" + key + "_pp"] = j[key] - g[key]
        for tag, d in [("G", g), ("J", j)]:
            top, n = Counter(d["subset_predictions"]).most_common(1)[0]
            row[tag + "_most_predicted_id"] = top
            row[tag + "_most_predicted_pct"] = 100 * n / d["attack_n"]
            if d["clean_batch_disagreements"] or any(
                d[r]["recheck_disagreements"] for r in ("2/255", "4/255")
            ):
                print("Review prediction disagreements:", name, tag)
        rows.append(row)
    if missing:
        sys.exit("Missing evaluations: " + ", ".join(missing))
    with (out / "G_vs_J.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Unweighted mean over 13 transfer datasets")
    for key, ref in zip(KEYS, [48.6, 33.7, 21.9]):
        g, j = [sum(r[t + "_" + key] for r in rows) / len(rows) for t in ("G", "J")]
        print(
            f"{key}: G {g:.3f}% | J {j:.3f}% | J-G {j - g:+.3f} pp | J-paper {j - ref:+.3f} pp"
        )
    print("Per-dataset comparison:", out / "G_vs_J.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["check", "train", "summary"])
    p.add_argument("run_id", type=int, nargs="?")
    args = p.parse_args()
    if args.action == "check":
        plan()
    elif not args.run_id:
        p.error("Supply training job ID")
    else:
        out = BASE / "results" / f"J-{args.run_id}"
        (train if args.action == "train" else summary)(out)
