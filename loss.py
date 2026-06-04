"""
loss.py
-------
Custom loss functions for semantic segmentation.
"""

import torch
import torch.nn.functional as F


def dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
    smooth: float = 1.0,
) -> torch.Tensor:
    """
    Soft multi-class Dice loss.

    logits  : (B, C, H, W)  raw logits (any spatial size)
    targets : (B, H, W)     integer class labels
    Returns scalar mean Dice loss averaged over present classes.
    """
    # Upsample logits to match target resolution
    if logits.shape[-2:] != targets.shape[-2:]:
        logits = F.interpolate(
            logits, size=targets.shape[-2:], mode="bilinear", align_corners=False
        )

    probs = F.softmax(logits, dim=1)  # (B, C, H, W)

    # Build valid pixel mask (exclude ignore_index)
    valid = targets != ignore_index  # (B, H, W)

    # One-hot encode targets; invalid pixels map to class 0 (value will be masked)
    safe_targets = targets.clone()
    safe_targets[~valid] = 0
    one_hot = F.one_hot(safe_targets, num_classes).permute(0, 3, 1, 2).float()  # (B,C,H,W)

    # Zero out invalid pixels in both tensors
    valid_f = valid.unsqueeze(1).float()  # (B,1,H,W)
    probs = probs * valid_f
    one_hot = one_hot * valid_f

    # Dice per class: 2*|P∩G| / (|P|+|G|)
    dims = (0, 2, 3)  # reduce over batch and spatial dims
    intersection = (probs * one_hot).sum(dim=dims)               # (C,)
    cardinality   = probs.sum(dim=dims) + one_hot.sum(dim=dims)  # (C,)

    # Only average over classes that are present in this batch
    present = one_hot.sum(dim=dims) > 0  # (C,)
    dice_per_class = 1.0 - (2.0 * intersection + smooth) / (cardinality + smooth)
    loss = dice_per_class[present].mean() if present.any() else dice_per_class.mean()
    return loss
