"""Plant disease classification pipeline."""

from .config import DATA_DIR, IMAGE_DIR, IMAGE_SIZE, SEED
from .data import (
    PlantDataset,
    attach_splits,
    audit_files,
    build_index,
    build_transforms,
    class_counts,
    class_weights,
    count_leaf_leakage,
    discover_classes,
    drop_cross_split_leaks,
    leaf_id_from_filename,
    make_loaders,
    stratified_split,
)
from .evaluate import per_class_frame, predict, predict_tta, top_confusions
from .inference import load_model, predict_image
from .model import (
    build_model,
    freeze_backbone,
    total_parameter_count,
    trainable_parameter_count,
    unfreeze_last_block,
)
from .train import evaluate, fit, train_one_epoch

__all__ = [
    "DATA_DIR",
    "IMAGE_DIR",
    "IMAGE_SIZE",
    "SEED",
    "PlantDataset",
    "attach_splits",
    "audit_files",
    "build_index",
    "build_transforms",
    "class_counts",
    "class_weights",
    "count_leaf_leakage",
    "discover_classes",
    "drop_cross_split_leaks",
    "leaf_id_from_filename",
    "make_loaders",
    "stratified_split",
    "per_class_frame",
    "predict",
    "predict_tta",
    "top_confusions",
    "load_model",
    "predict_image",
    "build_model",
    "freeze_backbone",
    "total_parameter_count",
    "trainable_parameter_count",
    "unfreeze_last_block",
    "evaluate",
    "fit",
    "train_one_epoch",
]
