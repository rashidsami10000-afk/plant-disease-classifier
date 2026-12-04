"""Prediction, test-time augmentation and error analysis helpers."""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def predict(model, loader, device="cpu"):
    model.eval()
    preds, probs = [], []
    for images, _ in loader:
        logits = model(images.to(device))
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds), np.concatenate(probs)


@torch.no_grad()
def predict_tta(model, loader, device="cpu"):
    """Average softmax over the image and its horizontal mirror."""
    model.eval()
    probs = []
    for images, _ in loader:
        images = images.to(device)
        p = torch.softmax(model(images), 1)
        p = p + torch.softmax(model(torch.flip(images, dims=[3])), 1)
        probs.append((p / 2).cpu().numpy())
    probs = np.concatenate(probs)
    return probs.argmax(1), probs


def per_class_frame(report: dict, class_names: list[str]):
    """Turn sklearn's classification_report dict into a tidy frame."""
    import pandas as pd

    rows = []
    for name in class_names:
        entry = report.get(name)
        if entry:
            rows.append(
                {
                    "class": name,
                    "precision": round(entry["precision"], 4),
                    "recall": round(entry["recall"], 4),
                    "f1": round(entry["f1-score"], 4),
                    "support": int(entry["support"]),
                }
            )
    return pd.DataFrame(rows).sort_values("f1")


def top_confusions(cm, class_names, limit: int = 10):
    pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), class_names[i], class_names[j]))
    pairs.sort(reverse=True)
    return pairs[:limit]
