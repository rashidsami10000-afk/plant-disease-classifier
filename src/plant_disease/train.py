"""Training loop with optional class weighting, early stopping and checkpointing."""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn


def train_one_epoch(model, loader, criterion, optimizer, device="cpu", freeze_bn: bool = False):
    model.train()
    # Frozen layers must also have frozen BatchNorm statistics. Left in train mode they
    # keep updating their running mean/variance on the new dataset, which silently
    # corrupts the pretrained features. ``freeze_bn`` extends that to every BN layer,
    # which is the safer default when fine-tuning a small batch on a new domain.
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if freeze_bn or not module.weight.requires_grad:
                module.eval()

    total_loss, correct, seen = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(images)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += len(images)

    return total_loss / seen, correct / seen


@torch.no_grad()
def evaluate(model, loader, criterion, device="cpu"):
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * len(images)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += len(images)

    return total_loss / seen, correct / seen


def fit(
    model,
    train_loader,
    val_loader,
    epochs: int = 10,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 4,
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    init_best: float = 0.0,
    device="cpu",
    checkpoint_path: str | Path | None = None,
    verbose: bool = True,
    freeze_bn: bool = False,
):
    """Train and keep the best validation checkpoint.

    Only parameters with ``requires_grad=True`` are optimised, which makes the
    frozen-backbone stage and the fine-tuning stage use the same function.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    if class_weights is not None:
        class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

    history = {
        "epoch": [], "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [], "lr": [],
    }
    best_val, best_epoch, bad_epochs = init_best, 0, 0
    started = time.time()

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, freeze_bn=freeze_bn
        )
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        lr_now = scheduler.get_last_lr()[0]
        scheduler.step()

        for key, value in (
            ("epoch", epoch), ("train_loss", tr_loss), ("train_acc", tr_acc),
            ("val_loss", va_loss), ("val_acc", va_acc), ("lr", lr_now),
        ):
            history[key].append(value)

        marker = ""
        if va_acc > best_val:
            best_val, best_epoch, bad_epochs = va_acc, epoch, 0
            if checkpoint_path is not None:
                torch.save(model.state_dict(), checkpoint_path)
            marker = "  <- best"
        else:
            bad_epochs += 1

        if verbose:
            print(
                f"epoch {epoch:02d}/{epochs}  train_loss={tr_loss:.4f} train_acc={tr_acc:.4f}  "
                f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}  lr={lr_now:.2e}{marker}"
            )

        if bad_epochs >= patience:
            if verbose:
                print(f"early stopping at epoch {epoch}")
            break

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    return {
        "history": history,
        "best_val": best_val,
        "best_epoch": best_epoch,
        "epochs_run": len(history["epoch"]),
        "train_time_s": time.time() - started,
    }
