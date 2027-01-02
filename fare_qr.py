"""Matched P/Q/R pilots, kept apart from continual-v1 baseline outputs."""
import csv
import random
import sys
from pathlib import Path
import torch
import fare_continual as c
import fare_transfer as t
import fare_cl_sweep as sweep
from fare_continual import read, STAGES, TASKS
from fare_transfer import digest, save, require

ROOT = c.ROOT/"interference-v1"
MAN = ROOT/"tasks.json"
BREEDS = [210, 211, 212, 213]


def build(old, labels, names, excluded):
    a = [r for r in old if r["task"]=="A"]
    rng = random.Random(20270102)
    pools = [rng.sample([i for i,y in enumerate(labels) if y==breed and i not in excluded],40)
             for breed in BREEDS]
    q = a.copy()
    for k in range(40):
        order = BREEDS.copy()
        rng.shuffle(order)
        for y,pool in zip(BREEDS,pools):
            i = pool[k]
            q.append(dict(index=i,task="B",part="train" if k<24 else "test",label=y,
                          choices=[names[v] for v in order],answer=order.index(y),file=f"q-{i}.jpg"))
    r = []
    for task, offset in [("A",0),("B",1)]:
        codes = {y:"ABCD"[(j+offset)%4] for j,y in enumerate(TASKS["A"])}
        question = (f"Use codebook {task} to classify this dog. Answer with only the assigned letter.\n"
                    + "\n".join(f"{names[y]} = {code}" for y,code in codes.items()))
        for row in a:
            r.append(dict(row,task=task,question=question,answer="ABCD".index(codes[row["label"]])))
            del r[-1]["choices"]
    return {"P":old,"Q":q,"R":r}


def validate(tasks):
    for key,rows in tasks.items():
        require(len(rows)==320, "Wrong size")
        for part,n in [("train",96),("test",64)]:
            for task in TASKS:
                sub = [r for r in rows if r["part"]==part and r["task"]==task]
                require(len({r["index"] for r in sub})==n and
                        all(sum(r["answer"]==i for r in sub)==n//4 for i in range(4)), "Unbalanced")
        for field in ("index","sha256"):
            require(len({r[field] for r in rows})==(160 if key=="R" else 320), "Unexpected duplicates")
            tr,te = [{r[field] for r in rows if r["part"]==part} for part in ("train","test")]
            require(tr.isdisjoint(te),"Train/test overlap")
    require(tasks["P"][:160]==tasks["Q"][:160], "Task A changed")
    for a,b in zip(tasks["R"][:160],tasks["R"][160:]):
        require(a["index"]==b["index"] and a["part"]==b["part"] and a["question"]!=b["question"]
                and b["answer"]==(a["answer"]+1)%4, "Codebook mismatch")


def image_path(row):
    return (ROOT if row["file"].startswith("q-") else c.ROOT)/row["file"]


def prepare():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    ROOT.mkdir(parents=True,exist_ok=True)
    if MAN.exists():
        checked()
        print("Existing split verified")
        return
    old = c.checked()
    excluded = t.check_data()+old
    names = read(Path(__file__).with_name("fare14_manifest.json"))["imagenet"]["classes"]
    paths = [hf_hub_download("ILSVRC/imagenet-1k", repo_type="dataset", revision=t.IMREV,
             filename=f"data/validation-{i:05d}-of-00014.parquet",local_files_only=True)
             for i in range(14)]
    labels = []
    for p in paths:
        labels.extend(pq.read_table(p,columns=["label"]).column(0).to_pylist())
    require(len(labels)==50000 and all(labels[r["index"]]==r["label"] for r in excluded),"Wrong ordering")
    tasks = build(old, labels, names, {r["index"] for r in excluded})
    wanted = {r["index"]:r for r in tasks["Q"] if r["task"]=="B"}
    start = 0
    for p in paths:
        for batch in pq.ParquetFile(p).iter_batches(batch_size=64,columns=["image"]):
            for i in range(batch.num_rows):
                r = wanted.get(start+i)
                if r is not None:
                    obj = batch.column(0)[i].as_py()
                    dest = image_path(r)
                    dest.write_bytes(obj["bytes"] if isinstance(obj,dict) else obj)
                    r["sha256"] = digest(dest)
            start += batch.num_rows
    require({r["sha256"] for r in wanted.values()}.isdisjoint(r["sha256"] for r in excluded),"Duplicate image")
    validate(tasks)
    save(MAN,dict(tasks=tasks,split=digest(c.MAN),script=digest(Path(__file__))))
    print("Q breeds", [names[y] for y in BREEDS])
    print(tasks["R"][0]["question"],tasks["R"][-1]["question"],sep="\n")


def checked():
    data = read(MAN)
    require(data["script"]==digest(Path(__file__)) and data["split"]==digest(c.MAN),"Preparation changed")
    validate(data["tasks"])
    for r in data["tasks"]["Q"]+data["tasks"]["P"][160:]:
        require(digest(image_path(r))==r["sha256"],"Changed image")
    return data["tasks"]


def config(tag,name):
    files = [Path(m.__file__) for m in (t,c,sweep)]
    base = c.ROOT/"original"
    expected = dict(script=digest(files[1]), transfer=digest(files[0]),
                    split=digest(c.MAN),model=t.LLREV,steps=10)
    require(read(base/"meta.json")["config"]==expected,"Baseline changed")
    sha = read(t.ROOT/"ready.json")["vision"] if tag=="original" else (t.ROOT/"verified.sha256").read_text().strip()
    return dict(tag=tag,name=name,sha=sha,manifest=digest(MAN),scripts=[digest(f) for f in files],
                init=digest(base/"initial.pt"),lr=1e-3,epochs=10,steps=10)


def scorer(model,vision,norm,tok,row):
    if "question" not in row:
        return t.make_scorer(model,vision,norm,tok,row["choices"])
    lm = model.language_model
    emb = lm.get_input_embeddings()
    ids = t.options_ids(tok)
    q = row["question"]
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


def run(tag,name):
    import open_clip
    from PIL import Image
    from torchvision import transforms as T
    from transformers import AutoTokenizer, LlavaForConditionalGeneration
    rows = checked()[name]
    cfg = config(tag,name)
    out = ROOT/tag/name
    out.mkdir(parents=True,exist_ok=True)
    if (out/"config.json").exists():
        require(read(out/"config.json")==cfg,"Changed run")
    save(out/"config.json",cfg)
    if (out/"done.json").exists():
        print("Already complete",out)
        return
    ready = read(t.ROOT/"ready.json")
    require(ready == dict(model=t.LLREV, vision=digest(t.VISION),
                          manifest=digest(t.DATA/"manifest.json")), "Transfer assets changed")
    sha = digest(t.CKPT) if tag == "fare" else ready["vision"]
    require(sha == cfg["sha"], "Wrong encoder")
    print(name, tag, sha, torch.cuda.get_device_name(), torch.__version__)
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
            with Image.open(image_path(r)) as im:
                x = crop(im.convert("RGB")).unsqueeze(0).cuda()
            yield x, scorer(model,vision,norm,tok,r), r
    tests = {task: list(examples(task, "test")) for task in TASKS}
    weight_norm = float(model.multi_modal_projector.linear_2.weight.float().norm())
    adapter.load_state_dict(sweep.load(c.ROOT/"original"/"initial.pt")["adapter"])
    for stage in STAGES:
        path = out/f"{stage}.pt"
        if path.exists():
            adapter.load_state_dict(sweep.load(path)["adapter"])
        else:
            adapter.requires_grad_(True)
            losses = []
            if stage!="initial":
                task = stage[-1]
                losses = sweep.train(adapter,examples(task,"train"),task,cfg["lr"],cfg["epochs"])
            torch.save(dict(adapter=adapter.state_dict(),losses=losses),path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        adapter.requires_grad_(False)
        for task in TASKS:
            dest = out/f"{stage}-{task}.json"
            fp = dest.with_suffix(".pt")
            if dest.exists() and fp.exists():
                continue
            print(stage,task)
            results,z = c.evaluate(tests[task],vision,norm,model,cfg["steps"])
            torch.save(z,fp)
            save(dest,dict(rows=results,cka=c.cka(sweep.load(out/f"initial-{task}.pt"),z)))
    save(out/"done.json",dict(weight_norm=weight_norm,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__)))
    print("Completed",out)


def summarize(folder,initial,rows):
    stats, details, scores = {}, [], {}
    for task in TASKS:
        expected = [r for r in rows if r["task"]==task and r["part"]=="test"]
        ref = sweep.load(initial/f"initial-{task}.pt")
        for stage in STAGES:
            src = initial if stage=="initial" else folder
            raw = read(src/f"{stage}-{task}.json")["rows"]
            require([r["answer"] for r in raw]==[r["answer"] for r in expected],"Wrong answers")
            scores[stage,task] = raw
            v = sweep.measure(src,stage,task,[r["index"] for r in expected],ref)
            stats[stage,task] = v
            details.append(dict(stage=stage,task=task,**v))
    summary = {}
    for metric in ("clean","robust"):
        a = stats["A","A"][metric]
        summary[metric+"_A_gain"] = a-stats["initial","A"][metric]
        summary[metric+"_A_forgetting"] = a-stats["AB","A"][metric]
        summary[metric+"_B_gain"] = stats["AB","B"][metric]-stats["A","B"][metric]
        pairs = list(zip(scores["A","A"],scores["AB","A"]))
        summary[metric+"_A_lost_n"] = sum(x[metric]>y[metric] for x,y in pairs)
        summary[metric+"_A_gained_n"] = sum(x[metric]<y[metric] for x,y in pairs)
    return summary, details


def report():
    tasks = checked()
    summary, details = [], []
    for tag in c.TAGS:
        for name in "PQR":
            out = ROOT/tag/name
            initial = out
            if name=="P" and tag=="original":
                initial,old = sweep.paths(tag)
                out = old/"P"
                if (out/"done.json").exists():
                    require(read(out/"config.json")==dict(provenance=sweep.provenance(tag),
                            lr=1e-3,epochs=10),"Unmatched P")
            if not (out/"done.json").exists():
                print(tag,name,"incomplete")
                continue
            if initial==out:
                require(read(out/"config.json")==config(tag,name),"Config mismatch")
            rec, values = summarize(out,initial,tasks[name])
            summary.append(dict(encoder=tag,run=name,**rec))
            print(tag,name,"stage task clean% robust% CE CKA")
            for v in values:
                details.append(dict(encoder=tag,run=name,**v))
                print(v["stage"],v["task"],*(f"{v[k]:.5f}" for k in ("clean","robust","ce","cka")))
    if summary:
        print("Changes in pp, paired counts for Task A")
        print(*summary[0])
        for rec in summary:
            print(*rec.values())
        for fn,records in [("summary.csv",summary),("details.csv",details)]:
            with (ROOT/fn).open("w",newline="") as f:
                w = csv.DictWriter(f,fieldnames=list(records[0]))
                w.writeheader()
                w.writerows(records)
        print(ROOT)


if __name__=="__main__":
    action = sys.argv[1]
    if action=="prepare":
        prepare()
    elif action=="report":
        report()
    else:
        tag = sys.argv[2]
        require(tag in c.TAGS,"Unknown encoder")
        if action=="check":
            checked()
            config(tag,"Q")
        else:
            require(action in ["P","Q","R"],"Unknown task")
            run(tag,action)
