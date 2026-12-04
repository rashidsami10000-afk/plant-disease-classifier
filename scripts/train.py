"""Train the plant disease classifier from the command line.

Two stages:
    1. frozen backbone, train the classifier head
    2. unfreeze the last block and fine-tune at a lower learning rate

Example:
    python scripts/train.py --stage1-epochs 5 --stage2-epochs 3
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from plant_disease.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    IMAGE_DIR,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SEED,
)
from plant_disease.data import (
    attach_splits,
    build_index,
    class_weights,
    count_leaf_leakage,
    make_loaders,
)
from plant_disease.model import (
    build_model,
    freeze_backbone,
    total_parameter_count,
    trainable_parameter_count,
    unfreeze_last_block,
)
from plant_disease.train import fit


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="mobilenet_v3_small")
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stage1-epochs", type=int, default=5)
    parser.add_argument("--stage2-epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    df = build_index(IMAGE_DIR)
    df = attach_splits(df, DATA_DIR / "split.csv", seed=args.seed)
    classes = sorted(df["class_name"].unique())
    print(f"images: {len(df):,}  classes: {len(classes)}  leaf leakage: {count_leaf_leakage(df)}")

    train_loader, val_loader, _ = make_loaders(
        df, image_size=args.image_size, batch_size=args.batch_size, seed=args.seed
    )
    weights = class_weights(df[df.split == "train"], len(classes))

    model = build_model(len(classes), arch=args.arch).to(device)
    ckpt = ARTIFACTS_DIR / "best_checkpoint.pt"

    freeze_backbone(model, arch=args.arch)
    print(f"\nstage 1: {trainable_parameter_count(model):,} trainable parameters")
    stage1 = fit(model, train_loader, val_loader, epochs=args.stage1_epochs, lr=1.2e-3,
                 patience=args.stage1_epochs, class_weights=weights, device=device,
                 checkpoint_path=ckpt)

    unfreeze_last_block(model, arch=args.arch, n_blocks=2)
    print(f"\nstage 2: {trainable_parameter_count(model):,} trainable parameters")
    result = fit(model, train_loader, val_loader, epochs=args.stage2_epochs, lr=2e-5,
                 patience=args.patience, class_weights=weights, label_smoothing=0.05,
                 freeze_bn=True,
                 init_best=stage1["best_val"], device=device, checkpoint_path=ckpt)

    meta = {
        "arch": args.arch,
        "image_size": args.image_size,
        "num_classes": len(classes),
        "classes": classes,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "val_accuracy": float(result["best_val"]),
        "best_epoch": int(result["best_epoch"]),
        "params": int(total_parameter_count(model)),
        "seed": args.seed,
    }

    torch.save(model.state_dict(), ARTIFACTS_DIR / "plant_model.pt")
    with open(ARTIFACTS_DIR / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nbest val accuracy: {result['best_val']:.4f}")
    print(f"saved to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
