"""Measure the L recipe on OpenAI ViT-L/14. No language model required."""

import copy
import json
import os
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from fare_j import BASE, check, decode, digest, read

NAME = "ViT-L-14"
CACHE = BASE / "cache" / "openclip"
REFERENCE = BASE / "results/L-8094149/training.json"
STEPS, WARM, BATCH = 100, 10, 32


def split():
    ref = read(REFERENCE)
    ids, hold = [[tuple(x) for x in ref[k]] for k in ("train_ids", "holdout_ids")]
    paths = list(map(Path, ref["shards"]))
    check(
        len(paths) == 25
        and len(ids) == 106400
        and len(hold) == 128
        and len(set(ids + hold)) == 106528,
        "Unexpected L split",
    )
    check(
        (ref["batch_size"], ref["lr"], ref["epochs"], ref["updates"])
        == (32, 1e-5, 2, 6650),
        "Unexpected L settings",
    )
    # Only decompress shard zero for timing. L's holdout is excluded.
    sample = [x for x in ids if x[0] == 0][: STEPS * BATCH]
    check(
        len(sample) == STEPS * BATCH and paths[0].is_file(), "Missing benchmark images"
    )
    return ref, paths, ids, hold, sample


def prepare():
    import open_clip

    split()
    CACHE.mkdir(parents=True, exist_ok=True)
    url = open_clip.get_pretrained_url(NAME, "openai")
    path = Path(open_clip.download_pretrained_from_url(url, cache_dir=str(CACHE)))
    check(digest(path) == url.split("/")[-2], "OpenAI checkpoint checksum mismatch")
    print("Verified", path)


def check_tower(vision, x):
    """On a disposable encoder compare block 23 to the RobustVLM token path."""
    import torch

    vision.eval()
    blocks = vision.transformer.resblocks
    check(
        len(blocks) == 24 and vision.positional_embedding.shape == (257, 1024),
        "Expected 224px ViT-L/14",
    )
    captured = []
    handle = blocks[-2].register_forward_hook(
        lambda _, inputs, y: captured.append(y.detach().clone())
    )
    try:
        with torch.no_grad():
            embedding = vision(x)
    finally:
        handle.remove()
    check(embedding.shape == (len(x), 768), "Incorrect projected embedding")
    # OpenCLIP 2.19 uses sequence-first blocks. Also accept batch-first.
    tokens = captured[0]
    if tokens.shape[0] == 257:
        tokens = tokens.transpose(0, 1)
    vision.transformer.resblocks = blocks[:-1]
    vision.proj = None
    vision.output_tokens = True
    with torch.no_grad():
        pooled, patches = vision(x)
        selected = torch.cat((pooled[:, None, :], patches), dim=1)[:, 1:]
        check(
            selected.shape == (len(x), 256, 1024)
            and torch.isfinite(selected).all().item(),
            "Invalid patch tokens",
        )
        torch.testing.assert_close(selected, tokens[:, 1:], atol=1e-5, rtol=1e-5)
    print("PASS: penultimate patch features", tuple(selected.shape))
    return list(selected.shape)


def benchmark(teacher, norm, images, device, lr):
    import torch

    from fare_train import distance, pgd

    student = copy.deepcopy(teacher).requires_grad_(True).train()
    opt = torch.optim.AdamW(
        student.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=1e-4
    )
    probe = student.conv1.weight.detach().clone()
    cuda = device.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    sync()
    start = perf_counter()
    losses = []
    for i in range(STEPS):
        if i == WARM:
            sync()
            timed = perf_counter()
        x = images[i * BATCH : (i + 1) * BATCH].to(device)
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            target = teacher(norm(x))
        adv = pgd(student, norm, x, target)
        loss = distance(student(norm(adv)), target)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(
            student.parameters(), float("inf"), error_if_nonfinite=True
        )
        check(gn.item() > 0, "Zero gradient")
        opt.step()
        losses.append(loss.item())
        if (i + 1) % 10 == 0:
            print("Update", i + 1, "loss", losses[-1])
    sync()
    end = perf_counter()
    seconds = (end - timed) / (STEPS - WARM)
    result = {
        "updates": STEPS,
        "excluded_first": WARM,
        "batch_size": BATCH,
        "losses": losses,
        "seconds_per_update": seconds,
        "images_per_second": BATCH / seconds,
        "loop_seconds": end - start,
        "projected_loop_hours": seconds * 6650 / 3600,
    }
    if cuda:
        result.update(
            peak_allocated_GiB=torch.cuda.max_memory_allocated(device) / 2**30,
            peak_reserved_GiB=torch.cuda.max_memory_reserved(device) / 2**30,
        )
    check(not torch.equal(probe, student.conv1.weight), "Student did not update")
    check(
        torch.equal(probe, teacher.conv1.weight)
        and not any(p.requires_grad for p in teacher.parameters()),
        "Teacher changed",
    )
    del opt
    result["patch_shape"] = check_tower(student, norm(x[:2]))
    return result


def run(full):
    import open_clip
    import torch
    from torchvision import transforms as T

    ref, paths, ids, hold, sample = split()
    check(torch.cuda.is_available(), "Submit via Slurm on ICE")
    check((CACHE / "ViT-L-14.pt").is_file(), "Run bash fare_vitl.sbatch prepare first")
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / "results" / (("vitl-full-" if full else "vitl-bench-") + job)
    out.mkdir(parents=True, exist_ok=False)
    print(
        "Output", out, "GPU", torch.cuda.get_device_name(0), "torch", torch.__version__
    )
    torch.manual_seed(ref["seed"])
    model, _, prep = open_clip.create_model_and_transforms(
        NAME, pretrained="openai", device="cpu", cache_dir=str(CACHE)
    )
    teacher = model.visual.float().eval().requires_grad_(False).cuda()
    del model
    norm = prep.transforms[-1]
    transform = T.Compose(prep.transforms[:-1])
    meta = {
        "backbone": NAME,
        "pretrained": "openai",
        "reference": str(REFERENCE),
        "precision": "fp32",
        "seed": ref["seed"],
        "torch_version": str(torch.__version__),
        "open_clip_version": version("open-clip-torch"),
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": BATCH,
        "pgd_steps": 10,
        "epsilon": 4 / 255,
        "step_size": 1 / 255,
    }
    if full:
        import fare_sweep

        images = decode(paths, ids + hold, transform)
        meta.update(shards=list(map(str, paths)), holdout_ids=hold)
        fare_sweep.PLANS["ViTL"] = (2, 1e-5)
        fare_sweep.run("ViTL", meta, out, teacher, norm, ids, images)
        # The RobustVLM loader expects the bare, full 24-block state dictionary.
        state = torch.load(out / "visual.pt", map_location="cpu", weights_only=True)[
            "vision_encoder_state_dict"
        ]
        teacher.load_state_dict(state, strict=True)
        torch.save(state, out / "robustvlm_visual.pt")
        check_tower(teacher, norm(images[-2:].cuda()))
        print("For RobustVLM:", out / "robustvlm_visual.pt")
        return
    images = decode(paths[:1], sample, transform)
    torch.manual_seed(ref["seed"] + 1)
    result = benchmark(teacher, norm, images, torch.device("cuda"), 1e-5)
    print(json.dumps({k: v for k, v in result.items() if k != "losses"}, indent=2))
    result.update(meta, lr=1e-5, train_ids=sample)
    (out / "benchmark.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("Projection excludes full data loading, held-out checks and saving.")


if __name__ == "__main__":
    import sys

    action = sys.argv[1]
    if action == "prepare":
        prepare()
    elif action in ("bench", "full"):
        run(action == "full")
    else:
        raise SystemExit("Expected prepare, bench or full")
