from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from plant_disease.data import (
    attach_splits,
    audit_files,
    build_index,
    build_transforms,
    count_leaf_leakage,
    leaf_id_from_filename,
    stratified_split,
)


def test_leaf_id_parsing():
    assert leaf_id_from_filename("abc___RS_LB 4640.JPG") == "RS_LB 4640"
    assert leaf_id_from_filename("RS_Rust 1563.JPG") == "RS_Rust 1563"
    assert leaf_id_from_filename("abc___leaf 1_rotated.JPG") == "leaf 1"


def test_build_index(fake_dataset):
    df = build_index(fake_dataset)
    assert len(df) == 30
    assert set(df["class_name"]) == {"Apple___healthy", "Apple___scab", "Tomato___healthy"}
    assert df["label"].nunique() == 3
    assert df["leaf_id"].nunique() == 15


def test_split_covers_every_row(fake_dataset):
    df = build_index(fake_dataset)
    split = stratified_split(df, val_frac=0.2, test_frac=0.2, seed=42)

    assert set(split["split"]) == {"train", "val", "test"}
    assert len(split) == len(df)
    assert split["split"].value_counts().sum() == len(df)

    # every class appears in all three splits
    for _, group in split.groupby("label"):
        assert set(group["split"]) == {"train", "val", "test"}


def test_leaf_leakage_is_detected(fake_dataset):
    df = build_index(fake_dataset)
    split = stratified_split(df, val_frac=0.2, test_frac=0.2, seed=42)
    # the fixture deliberately shares leaf ids, so leakage must be reported
    assert count_leaf_leakage(split) > 0


def test_audit_files_on_tiny_set(fake_dataset):
    df = build_index(fake_dataset).head(6)
    report = audit_files(df)
    assert report["files_hashed"] == 6
    assert report["duplicate_files"] == 0


def test_transforms_shape():
    train_tf, eval_tf = build_transforms(64)
    from PIL import Image

    img = Image.new("RGB", (80, 80))
    assert train_tf(img).shape == (3, 64, 64)
    assert eval_tf(img).shape == (3, 64, 64)


def test_attach_splits_keeps_published_test_rows(fake_dataset, tmp_path):
    df = build_index(fake_dataset)

    rows, expected_test = [], set()
    for i, (_, row) in enumerate(df.iterrows()):
        name = Path(row["path"]).name
        split = "test" if i % 5 == 0 else "train"
        if split == "test":
            expected_test.add(name)
        rows.append({"class_name": row["class_name"], "filename": name, "split": split})

    split_csv = tmp_path / "split.csv"
    pd.DataFrame(rows).to_csv(split_csv, index=False)

    out = attach_splits(df, split_csv, val_frac=0.2, seed=42)

    assert set(out["split"]) == {"train", "val", "test"}
    assert set(out.loc[out["split"] == "test", "path"].map(lambda p: Path(p).name)) == expected_test
    # validation comes out of the published training portion only
    assert len(out[out.split == "val"]) > 0


def test_attach_splits_rejects_unknown_images(fake_dataset, tmp_path):
    df = build_index(fake_dataset)
    split_csv = tmp_path / "split.csv"
    pd.DataFrame(
        [{"class_name": "Apple___healthy", "filename": "nope.JPG", "split": "train"}]
    ).to_csv(split_csv, index=False)

    with pytest.raises(ValueError):
        attach_splits(df, split_csv)
