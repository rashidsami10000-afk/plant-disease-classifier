"""Dataset indexing, splitting, transforms and integrity checks.

PlantVillage filenames look like:

    <uuid>___RS_LB 4640.JPG

The part after ``___`` is the original leaf identifier. It is used to make sure one
physical leaf never shows up in two different splits.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .config import IMAGE_EXTENSIONS, IMAGENET_MEAN, IMAGENET_STD

_AUG_SUFFIX = re.compile(r"[\s_-]*(rotated|flip|flipped|enhanced|noise|aug)\d*$", re.I)


def discover_classes(image_dir: str | Path) -> list[str]:
    image_dir = Path(image_dir)
    return sorted(p.name for p in image_dir.iterdir() if p.is_dir())


def leaf_id_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    if "___" in stem:
        stem = stem.split("___")[-1]
    return _AUG_SUFFIX.sub("", stem).strip()


def build_index(image_dir: str | Path) -> pd.DataFrame:
    """Walk the class folders and return one row per image."""
    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"image directory not found: {image_dir}")

    rows = []
    for label, class_name in enumerate(discover_classes(image_dir)):
        for path in (image_dir / class_name).iterdir():
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append(
                    {
                        "path": str(path),
                        "label": label,
                        "class_name": class_name,
                        "leaf_id": leaf_id_from_filename(path.name),
                    }
                )

    if not rows:
        raise RuntimeError(f"no images found under {image_dir}")
    return pd.DataFrame(rows)


def stratified_split(
    df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42
) -> pd.DataFrame:
    """Per-class split so every class appears in all three partitions."""
    rng = np.random.default_rng(seed)
    train_parts, val_parts, test_parts = [], [], []

    for _, group in df.groupby("label"):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)
        n_test = max(1, int(round(n * test_frac)))
        n_val = max(1, int(round(n * val_frac)))

        test_parts.append(idx[:n_test])
        val_parts.append(idx[n_test : n_test + n_val])
        train_parts.append(idx[n_test + n_val :])

    out = df.copy()
    out["split"] = "train"
    out.loc[np.concatenate(val_parts), "split"] = "val"
    out.loc[np.concatenate(test_parts), "split"] = "test"
    return out


def attach_splits(
    df: pd.DataFrame,
    split_csv: str | Path,
    val_frac: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Apply the dataset's published train/test split and carve out a validation set.

    The PlantVillage release ships ``splits/color_train.txt`` and ``color_test.txt``.
    Using those keeps the test score comparable with published numbers; the validation
    set is taken from the published training portion only, so the test split is never
    touched before evaluation.
    """
    published = pd.read_csv(split_csv)
    published["key"] = published["class_name"] + "/" + published["filename"]
    mapping = dict(zip(published["key"], published["split"]))

    keys = df["class_name"] + "/" + df["path"].map(lambda p: Path(p).name)
    assigned = keys.map(mapping)
    if assigned.isna().any():
        missing = int(assigned.isna().sum())
        raise ValueError(f"{missing} images are missing from {split_csv}")

    out = df.assign(split=assigned.to_numpy().astype(str))

    rng = np.random.default_rng(seed)
    for _, group in out[out["split"] == "train"].groupby("label"):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_frac)))
        out.loc[idx[:n_val], "split"] = "val"

    return out


def count_leaf_leakage(df: pd.DataFrame) -> int:
    """Number of leaves that appear in more than one split."""
    per_leaf = df.groupby(["class_name", "leaf_id"])["split"].nunique()
    return int((per_leaf > 1).sum())


def drop_cross_split_leaks(df: pd.DataFrame) -> pd.DataFrame:
    """Drop validation/test rows whose leaf id also occurs in the training split.

    The published PlantVillage split contains a handful of byte-identical duplicate
    images on both sides of the train/test boundary. Keeping one copy per leaf in
    training and removing the rest makes the reported score honest.
    """
    train_leaves = set(
        zip(df.loc[df["split"] == "train", "class_name"], df.loc[df["split"] == "train", "leaf_id"])
    )
    keep = [
        split == "train" or (cls, leaf) not in train_leaves
        for split, cls, leaf in zip(df["split"], df["class_name"], df["leaf_id"])
    ]
    return df[keep].reset_index(drop=True)


def audit_files(df: pd.DataFrame, max_files: int | None = None) -> dict:
    """Hash file contents to find duplicates and cross-split copies."""
    frame = df if max_files is None else df.sample(min(max_files, len(df)), random_state=42)
    hashes = [hashlib.md5(Path(p).read_bytes()).hexdigest() for p in frame["path"]]
    frame = frame.assign(md5=hashes)

    dup_within = int(len(frame) - frame["md5"].nunique())
    dup_groups = int(frame["md5"].value_counts().gt(1).sum())
    cross_split = (
        frame.groupby("md5")["split"].nunique().gt(1).sum() if "split" in frame else 0
    )
    return {
        "files_hashed": int(len(frame)),
        "duplicate_files": dup_within,
        "duplicate_groups": dup_groups,
        "md5_in_multiple_splits": int(cross_split),
    }


def class_counts(df: pd.DataFrame) -> pd.DataFrame:
    table = (
        df.groupby(["label", "class_name"])
        .agg(total=("path", "size"))
        .reset_index()
        .sort_values("label")
    )
    return table


def class_weights(df: pd.DataFrame, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights from the training split only."""
    counts = df.groupby("label").size().reindex(range(num_classes), fill_value=0).to_numpy()
    counts = np.maximum(counts, 1)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def build_transforms(image_size: int = 160):
    from torchvision import transforms

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.15)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


class PlantDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform=None):
        self.paths = frame["path"].tolist()
        self.labels = frame["label"].tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        image = Image.open(self.paths[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])


def make_loaders(
    df: pd.DataFrame,
    image_size: int = 160,
    batch_size: int = 64,
    num_workers: int = 0,
    seed: int = 42,
):
    train_tf, eval_tf = build_transforms(image_size)
    generator = torch.Generator().manual_seed(seed)

    train_ds = PlantDataset(df[df.split == "train"], train_tf)
    val_ds = PlantDataset(df[df.split == "val"], eval_tf)
    test_ds = PlantDataset(df[df.split == "test"], eval_tf)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=generator,
        num_workers=num_workers,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
