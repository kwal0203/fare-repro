import torch
import torch.nn.functional as F
import open_clip
from urllib.request import urlopen

base = (
    "https://huggingface.co/datasets/"
    "clip-benchmark/wds_vtab-cifar10/resolve/main/"
)

def read_lines(filename):
    with urlopen(base + filename) as response:
        return response.read().decode().splitlines()

classes = read_lines("classnames.txt")
templates = read_lines("zeroshot_classification_templates.txt")

model = open_clip.create_model("ViT-B-32", pretrained="openai")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")

saved = torch.load(
    "results/cifar10_prototypes.pt",
    map_location="cpu",
    weights_only=True,
)

prototypes = []

with torch.no_grad():
    for classname in classes:
        prompts = [t.format(c=classname) for t in templates]
        embeddings = model.encode_text(tokenizer(prompts))

        embeddings = F.normalize(embeddings, dim=-1)
        prototype = embeddings.mean(dim=0)
        prototype = F.normalize(prototype, dim=0)

        prototypes.append(prototype)

reference = torch.stack(prototypes, dim=1)

print("Classes:", classes)
print("Templates:", len(templates))
print("Shape:", saved.shape)
print("Norms:", saved.norm(dim=0))
print("Matching classes:", (reference.T @ saved).argmax(dim=1))
print("Max difference:", (reference - saved).abs().max().item())

torch.testing.assert_close(saved, reference, atol=1e-5, rtol=1e-5)
print("Verification passed")