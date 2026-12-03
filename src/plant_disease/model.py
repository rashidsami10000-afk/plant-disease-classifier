"""Model construction and layer-freezing helpers."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

SUPPORTED = {"mobilenet_v3_large", "mobilenet_v3_small", "resnet18"}

_WEIGHTS_ENUM = {
    "mobilenet_v3_large": "MobileNet_V3_Large_Weights",
    "mobilenet_v3_small": "MobileNet_V3_Small_Weights",
    "resnet18": "ResNet18_Weights",
}


def _pretrained_weights(arch: str):
    enum = getattr(models, _WEIGHTS_ENUM[arch])
    # newer weights are not published for every architecture
    return enum.IMAGENET1K_V2 if hasattr(enum, "IMAGENET1K_V2") else enum.IMAGENET1K_V1


def build_model(num_classes: int, arch: str = "mobilenet_v3_large", pretrained: bool = True):
    if arch not in SUPPORTED:
        raise ValueError(f"unsupported architecture: {arch}")

    weights = _pretrained_weights(arch) if pretrained else None

    if arch == "resnet18":
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    model = getattr(models, arch)(weights=weights)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def freeze_backbone(model, arch: str = "mobilenet_v3_large") -> None:
    """Train only the classifier head."""
    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_last_block(model, arch: str = "mobilenet_v3_large", n_blocks: int = 1) -> None:
    """Unfreeze the last ``n_blocks`` feature blocks plus the classifier.

    One block is enough for a mild adaptation; two or three give the model enough
    capacity to actually change its features on a new domain.
    """
    if arch == "resnet18":
        blocks = [model.layer4]
    else:
        blocks = list(model.features.children())[-n_blocks:]
    for block in blocks:
        for param in block.parameters():
            param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True


def trainable_parameter_count(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def total_parameter_count(model) -> int:
    return sum(p.numel() for p in model.parameters())
