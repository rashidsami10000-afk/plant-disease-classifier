"""Load a saved checkpoint and classify a single leaf image."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from .model import build_model


def load_model(artifacts_dir: str | Path, device="cpu"):
    artifacts_dir = Path(artifacts_dir)
    with open(artifacts_dir / "model_meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    model = build_model(meta["num_classes"], arch=meta["arch"], pretrained=False)
    state = torch.load(artifacts_dir / "plant_model.pt", map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, meta


def build_transform(meta: dict):
    size = meta["image_size"]
    return transforms.Compose(
        [
            transforms.Resize(int(size * 1.15)),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(tuple(meta["mean"]), tuple(meta["std"])),
        ]
    )


@torch.no_grad()
def predict_image(model, image, meta: dict, device="cpu"):
    """Return (class_name, confidence, probability vector)."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    image = image.convert("RGB")

    tensor = build_transform(meta)(image).unsqueeze(0).to(device)
    probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    idx = int(probs.argmax())
    return meta["classes"][idx], float(probs[idx]), probs
