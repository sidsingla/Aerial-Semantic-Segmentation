"""
utils.py
--------
Metrics and visualization helpers for semantic segmentation.
"""

import os
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless backend – no display required
import matplotlib.pyplot as plt
import torch


# ─────────────────────────────── Metrics ──────────────────────────────────────

def compute_metrics(
    preds: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> tuple[float, float, list[float]]:
    """
    Compute pixel accuracy and mean IoU.

    Parameters
    ----------
    preds       : (B, H, W) – predicted class indices
    labels      : (B, H, W) – ground-truth class indices
    num_classes : total number of classes
    ignore_index: class index to exclude from all calculations

    Returns
    -------
    pixel_acc, mean_iou, iou_per_class
    """
    valid = labels != ignore_index

    # Pixel accuracy (only over valid pixels)
    correct = ((preds == labels) & valid).sum().item()
    total = valid.sum().item()
    pixel_acc = correct / (total + 1e-10)

    # Per-class IoU – always returns a list of length num_classes.
    # Classes absent from both pred and GT get NaN (excluded from mean).
    iou_per_class: list[float] = []
    for cls in range(num_classes):
        pred_cls = (preds == cls) & valid
        label_cls = (labels == cls) & valid
        intersection = (pred_cls & label_cls).sum().item()
        union = (pred_cls | label_cls).sum().item()
        iou_per_class.append(intersection / union if union > 0 else float("nan"))

    valid_ious = [v for v in iou_per_class if not np.isnan(v)]
    mean_iou = float(np.mean(valid_ious)) if valid_ious else 0.0
    return pixel_acc, mean_iou, iou_per_class


# ─────────────────────────────── Colour map ───────────────────────────────────

def decode_segmap(
    mask: np.ndarray,
    class_colors: list[tuple[int, int, int]],
) -> np.ndarray:
    """Convert a (H, W) class-index mask to an (H, W, 3) uint8 RGB image."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_idx, color in enumerate(class_colors):
        rgb[mask == cls_idx] = color
    return rgb


# ─────────────────────────────── Visualisation ────────────────────────────────

_MEAN = np.array([0.485, 0.456, 0.406])
_STD = np.array([0.229, 0.224, 0.225])


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """(C, H, W) normalised tensor → (H, W, 3) float32 [0, 1]."""
    img = tensor.permute(1, 2, 0).cpu().numpy()
    return (img * _STD + _MEAN).clip(0.0, 1.0)


def visualize_predictions(
    images: torch.Tensor,
    pred_masks: torch.Tensor,
    gt_masks: torch.Tensor,
    class_colors: list[tuple[int, int, int]],
    class_names: list[str],
    n: int = 4,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Side-by-side grid: original image | ground-truth mask | predicted mask.

    Parameters
    ----------
    images      : (B, C, H, W) normalised tensors
    pred_masks  : (B, H, W) long tensors
    gt_masks    : (B, H, W) long tensors
    n           : number of samples from the batch to show
    save_path   : if given, save the figure to disk
    """
    n = min(n, images.shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i in range(n):
        img = denormalize(images[i])
        pred_rgb = decode_segmap(pred_masks[i].cpu().numpy(), class_colors)
        gt_rgb = decode_segmap(gt_masks[i].cpu().numpy(), class_colors)

        axes[i, 0].imshow(img)
        axes[i, 0].set_title("Image", fontsize=9)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(gt_rgb)
        axes[i, 1].set_title("Ground Truth", fontsize=9)
        axes[i, 1].axis("off")

        axes[i, 2].imshow(pred_rgb)
        axes[i, 2].set_title("Prediction", fontsize=9)
        axes[i, 2].axis("off")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=100)
    plt.close(fig)
    return fig


def fig_to_tensor(save_path: str) -> Optional[torch.Tensor]:
    """Load a saved figure PNG as a (3, H, W) float tensor for TensorBoard."""
    try:
        from PIL import Image
        import torchvision.transforms.functional as TF
        img = Image.open(save_path).convert("RGB")
        return TF.to_tensor(img)
    except Exception:
        return None


# ─────────────────────────────── Bar chart ────────────────────────────────────

def save_iou_bar_chart(
    per_class_iou: dict[str, float],
    mean_iou: float,
    save_path: str,
    title: str = "Per-Class IoU",
) -> None:
    """
    Save a colour-coded bar chart of per-class IoU values.

    Bars at or above `mean_iou` are blue; below are red.
    A dashed horizontal line marks the mean.
    """
    names = list(per_class_iou.keys())
    values = list(per_class_iou.values())
    colors = ["steelblue" if v >= mean_iou else "salmon" for v in values]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(names, values, color=colors, edgecolor="black", linewidth=0.4)
    ax.axhline(mean_iou, color="red", linestyle="--", linewidth=1.5,
               label=f"Mean IoU = {mean_iou:.4f}")
    ax.set_xlabel("Class")
    ax.set_ylabel("IoU")
    ax.set_title(title)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.legend()
    ax.set_ylim(0, 1)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
