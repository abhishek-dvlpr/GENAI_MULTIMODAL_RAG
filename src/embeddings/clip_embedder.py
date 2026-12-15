import sys

import numpy as np
import torch
import yaml
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def load_clip_config(path="config/settings.yaml"):
    # Read the clip: block from config
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["clip"]


def _features(out) -> torch.Tensor:
    # Newer transformers versions return an output object instead of a tensor
    if isinstance(out, torch.Tensor):
        return out
    for name in ("image_embeds", "text_embeds", "pooler_output"):
        if getattr(out, name, None) is not None:
            return getattr(out, name)
    raise TypeError(f"Unexpected CLIP output: {type(out)}")


class ClipEmbedder:
    # One model, two encoders: images and short texts land in the same 512-dim space
    def __init__(self, model_name=None, batch_size=None, cfg_path="config/settings.yaml"):
        cfg = load_clip_config(cfg_path)
        self.model_name = model_name or cfg["model_name"]
        self.batch_size = batch_size or cfg.get("batch_size", 16)
        self.model = CLIPModel.from_pretrained(self.model_name).eval()    # downloads once (~600 MB)
        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        self.dim = self.model.config.projection_dim                      # 512 for ViT-B/32

    @staticmethod
    def _normalise(t: torch.Tensor) -> np.ndarray:
        # Length 1, so inner product = cosine (same as the bge index)
        t = t / t.norm(dim=-1, keepdim=True)
        return t.cpu().numpy().astype("float32")

    def embed_images(self, images) -> np.ndarray:
        # images: file paths or PIL images -> (n, 512) float32
        vecs = []
        for i in range(0, len(images), self.batch_size):
            batch = [Image.open(x) if isinstance(x, str) else x for x in images[i:i + self.batch_size]]
            batch = [im.convert("RGB") for im in batch]                  # PNGs can be RGBA or greyscale
            inputs = self.processor(images=batch, return_tensors="pt")
            with torch.no_grad():                                        # inference only, no gradients
                vecs.append(self._normalise(_features(self.model.get_image_features(**inputs))))
        return np.vstack(vecs) if vecs else np.zeros((0, self.dim), dtype="float32")

    def embed_text(self, texts) -> np.ndarray:
        # Short texts only: CLIP's text encoder stops at 77 tokens
        if isinstance(texts, str):
            texts = [texts]
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77)
        with torch.no_grad():
            return self._normalise(_features(self.model.get_text_features(**inputs)))


if __name__ == "__main__":
    # Run from src/:  python -m embeddings.clip_embedder data/images/loan_approval_flowchart.png
    path = sys.argv[1] if len(sys.argv) > 1 else "data/images/loan_approval_flowchart.png"
    clip = ClipEmbedder()
    img = clip.embed_images([path])
    labels = ["a flowchart diagram", "a bar chart", "a filled application form", "a photo of a dog"]
    txt = clip.embed_text(labels)
    print(f"dim={clip.dim}  image norm={np.linalg.norm(img[0]):.3f}")
    for label, score in sorted(zip(labels, (txt @ img[0]).tolist()), key=lambda x: -x[1]):
        print(f"  {score:.3f}  {label}")