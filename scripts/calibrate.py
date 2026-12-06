"""Fit a softmax temperature on the validation split.

Temperature scaling rescales the classifier's logits before softmax, which makes
the confidence gate in the expert engine better behaved. The fit is a single
scalar, so it cannot change the predicted class - only how confident the model is.

Writes ``artifacts/calibration.json`` with the fitted temperature and the
validation metrics before and after scaling.

Example:
    python scripts/calibrate.py --limit 2000
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from plant_disease.config import ARTIFACTS_DIR, DATA_DIR, IMAGE_DIR, SEED
from plant_disease.data import (
    PlantDataset,
    attach_splits,
    build_index,
    build_transforms,
    drop_cross_split_leaks,
)
from plant_disease.inference import load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-csv", default=str(DATA_DIR / "split.csv"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0, help="cap validation images (0 = all)")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def collect_logits(limit: int, batch_size: int, seed: int):
    frame = build_index(IMAGE_DIR)
    frame = attach_splits(frame, DATA_DIR / "split.csv", seed=seed)
    frame = drop_cross_split_leaks(frame)
    frame = frame[frame.split == "val"].reset_index(drop=True)
    if limit:
        frame = frame.sample(min(limit, len(frame)), random_state=seed).reset_index(drop=True)

    model, meta = load_model(ARTIFACTS_DIR)
    _, eval_tf = build_transforms(meta["image_size"])
    loader = DataLoader(
        PlantDataset(frame, eval_tf), batch_size=batch_size, shuffle=False, num_workers=0
    )

    logits, labels = [], []
    with torch.no_grad():
        for images, targets in loader:
            logits.append(model(images))
            labels.append(targets)
    return torch.cat(logits).double(), torch.cat(labels), meta, len(frame)


def ece(probs: torch.Tensor, labels: torch.Tensor, bins: int = 15) -> float:
    confidence, prediction = probs.max(dim=1)
    correct = prediction.eq(labels).double()
    total = 0.0
    edges = torch.linspace(0, 1, bins + 1)
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            total += mask.double().mean() * (
                correct[mask].mean() - confidence[mask].mean()
            ).abs()
    return float(total)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Minimise NLL over a single temperature with LBFGS."""
    log_temperature = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=100,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 10.0)
        loss = F.cross_entropy(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.exp().clamp(0.05, 10.0).item())


def metrics(logits: torch.Tensor, labels: torch.Tensor, temperature: float) -> dict:
    scaled = logits / temperature
    probs = scaled.softmax(dim=1)
    loss = F.cross_entropy(scaled, labels).item()
    accuracy = probs.argmax(dim=1).eq(labels).double().mean().item()
    return {
        "nll": round(loss, 4),
        "accuracy": round(accuracy, 4),
        "ece": round(ece(probs, labels), 4),
    }


def main() -> None:
    args = parse_args()
    logits, labels, meta, n = collect_logits(args.limit, args.batch_size, args.seed)
    print(f"validation images: {n:,}")

    temperature = fit_temperature(logits, labels)
    before = metrics(logits, labels, 1.0)
    after = metrics(logits, labels, temperature)

    record = {
        "temperature": round(temperature, 4),
        "fitted_on": "validation split (published train portion, cross-split leaks removed)",
        "samples": n,
        "before": before,
        "after": after,
        "arch": meta.get("arch"),
        "image_size": meta.get("image_size"),
    }
    out = ARTIFACTS_DIR / "calibration.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    print(f"temperature: {temperature:.4f}")
    print(f"NLL  {before['nll']:.4f} -> {after['nll']:.4f}")
    print(f"ECE  {before['ece']:.4f} -> {after['ece']:.4f}")
    print(f"acc  {before['accuracy']:.4f} -> {after['accuracy']:.4f}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
