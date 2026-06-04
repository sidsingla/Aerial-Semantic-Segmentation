"""
explore_data.py
---------------
Verify the dataset and visualise samples before training.

Outputs
-------
  • Console – dataset statistics, class distribution
  • explore_outputs/sample_grid.png   – 8 random image/mask pairs
  • explore_outputs/class_dist.png    – class pixel frequency bar chart

Usage
-----
    python explore_data.py
    python explore_data.py --config config.yaml --n_samples 8
"""

import argparse
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

from dataset import load_class_info


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_mask(path: str) -> np.ndarray:
    img = Image.open(path)
    mask = np.array(img, dtype=np.int64)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore Semantic Drone Dataset")
    parser.add_argument("--config",    default="config.yaml")
    parser.add_argument("--n_samples", type=int, default=8,
                        help="Number of samples to visualise")
    parser.add_argument("--out_dir",   default="explore_outputs")
    args = parser.parse_args()

    config = load_config(args.config)
    class_names, class_colors, _, _ = load_class_info(config)

    data_cfg = config["data"]
    root = data_cfg["root_dir"]
    images_dir = os.path.join(root, data_cfg["images_dir"])
    masks_dir  = os.path.join(root, data_cfg["masks_dir"])

    # ── Collect paired files ─────────────────────────────────────────────────
    pairs: list[tuple[str, str]] = []
    for fname in sorted(os.listdir(images_dir)):
        stem = os.path.splitext(fname)[0]
        mask_path = os.path.join(masks_dir, stem + ".png")
        if os.path.exists(mask_path):
            pairs.append((os.path.join(images_dir, fname), mask_path))

    print(f"Total paired samples : {len(pairs)}")
    print(f"Classes              : {len(class_names)}")
    print(f"Class list           : {class_names}\n")

    # ── Mask statistics on a subset ──────────────────────────────────────────
    n_stat = min(50, len(pairs))
    pixel_counts = np.zeros(len(class_names), dtype=np.int64)
    print(f"Computing class distribution over {n_stat} random masks …")
    sample_pairs = random.sample(pairs, n_stat)
    for _, mask_path in tqdm(sample_pairs, leave=False):
        mask = load_mask(mask_path)
        for cls_idx in range(len(class_names)):
            pixel_counts[cls_idx] += int((mask == cls_idx).sum())

    total_pixels = pixel_counts.sum()
    print("\nClass pixel distribution:")
    for i, name in enumerate(class_names):
        pct = 100.0 * pixel_counts[i] / (total_pixels + 1)
        bar = "█" * int(pct / 2)
        print(f"  {i:>2}  {name:<20}  {pct:5.2f}%  {bar}")

    # ── Sample grid visualisation ────────────────────────────────────────────
    os.makedirs(args.out_dir, exist_ok=True)
    n_vis = min(args.n_samples, len(pairs))
    vis_pairs = random.sample(pairs, n_vis)

    cols = 2
    fig, axes = plt.subplots(n_vis, cols, figsize=(10, 4 * n_vis))
    if n_vis == 1:
        axes = axes[np.newaxis, :]

    for row, (img_path, mask_path) in enumerate(vis_pairs):
        img = np.array(Image.open(img_path).convert("RGB"))
        mask = load_mask(mask_path)

        # Build RGB coloured mask
        rgb_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
        for cls_idx, color in enumerate(class_colors):
            rgb_mask[mask == cls_idx] = color

        axes[row, 0].imshow(img)
        axes[row, 0].set_title(os.path.basename(img_path), fontsize=7)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(rgb_mask)
        axes[row, 1].set_title("Semantic mask", fontsize=7)
        axes[row, 1].axis("off")

    plt.suptitle("Sample image / mask pairs", fontsize=10, y=1.002)
    plt.tight_layout()
    grid_path = os.path.join(args.out_dir, "sample_grid.png")
    fig.savefig(grid_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSample grid saved → {grid_path}")

    # ── Class distribution bar chart ─────────────────────────────────────────
    percentages = 100.0 * pixel_counts / (total_pixels + 1)
    bar_colors = [
        "#{:02x}{:02x}{:02x}".format(*class_colors[i]) for i in range(len(class_names))
    ]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(class_names, percentages, color=bar_colors, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Class")
    ax.set_ylabel("Pixel frequency (%)")
    ax.set_title(f"Class distribution (sampled from {n_stat} masks)")
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    plt.tight_layout()

    dist_path = os.path.join(args.out_dir, "class_dist.png")
    fig.savefig(dist_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Class distribution chart saved → {dist_path}")

    # ── Image size check ─────────────────────────────────────────────────────
    sizes: set[tuple[int, int]] = set()
    for img_path, _ in pairs[:20]:
        img = Image.open(img_path)
        sizes.add(img.size)  # (W, H)
    print(f"\nDistinct image sizes (first 20 checked): {sizes}")


if __name__ == "__main__":
    main()
