"""
evaluate.py
-----------
Load a trained checkpoint and evaluate it on the validation split.

Outputs
-------
  • Console table   – pixel accuracy and mean IoU (overall + per class)
  • eval_outputs/per_class_iou.png   – bar chart
  • eval_outputs/batch_NNN.png       – sample prediction grids

Usage
-----
    python evaluate.py
    python evaluate.py --config config.yaml --checkpoint checkpoints/best_model.pth
    python evaluate.py --device cpu
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from tqdm import tqdm

from dataset import build_dataloaders, load_class_info
from model import build_model, upsample_logits
from utils import compute_metrics, save_iou_bar_chart, visualize_predictions


# ─────────────────────────────── helpers ──────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_device(override: str | None = None) -> torch.device:
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ─────────────────────────────── evaluation loop ──────────────────────────────

@torch.no_grad()
def evaluate(
    model,
    loader,
    device: torch.device,
    config: dict,
    class_names: list[str],
    class_colors: list[tuple[int, int, int]],
    save_dir: str,
) -> tuple[float, float, dict[str, float]]:
    model.eval()
    image_size = config["model"]["image_size"]
    num_classes = config["model"]["num_classes"]
    ignore_index = config["model"].get("ignore_index", 255)

    all_pixel_acc: list[float] = []
    all_mean_iou: list[float] = []
    per_class_iou: list[list[float]] = [[] for _ in range(num_classes)]

    os.makedirs(save_dir, exist_ok=True)

    pbar = tqdm(loader, desc="Evaluating")
    for step, (images, masks) in enumerate(pbar):
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(pixel_values=images)
        up_logits = upsample_logits(outputs.logits, (image_size, image_size))
        preds = up_logits.argmax(dim=1)

        pixel_acc, mean_iou, iou_list = compute_metrics(
            preds, masks, num_classes, ignore_index
        )
        all_pixel_acc.append(pixel_acc)
        all_mean_iou.append(mean_iou)

        for cls_idx, iou_val in enumerate(iou_list):
            per_class_iou[cls_idx].append(iou_val)

        # Save prediction grids for first 8 batches
        if step < 8:
            visualize_predictions(
                images.cpu(),
                preds.cpu(),
                masks.cpu(),
                class_colors,
                class_names,
                n=min(2, images.shape[0]),
                save_path=os.path.join(save_dir, f"batch_{step:03d}.png"),
            )

        pbar.set_postfix(pixel_acc=f"{pixel_acc:.4f}", mIoU=f"{mean_iou:.4f}")

    # ── Aggregate ────────────────────────────────────────────────────────────
    mean_pixel_acc = float(np.mean(all_pixel_acc))
    mean_iou = float(np.mean(all_mean_iou))
    per_class_mean: dict[str, float] = {}
    for i, v in enumerate(per_class_iou):
        valid_vals = [x for x in v if not np.isnan(x)]
        per_class_mean[class_names[i]] = float(np.mean(valid_vals)) if valid_vals else 0.0

    # ── Console report ───────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("  EVALUATION RESULTS")
    print("=" * 64)
    print(f"  Pixel Accuracy : {mean_pixel_acc:.4f}  ({mean_pixel_acc * 100:.2f}%)")
    print(f"  Mean IoU       : {mean_iou:.4f}  ({mean_iou * 100:.2f}%)")
    print("\n  Per-Class IoU:")
    for cls_name, iou_val in per_class_mean.items():
        bar = "█" * int(iou_val * 20)
        print(f"    {cls_name:<20} {iou_val:.4f}  {bar}")
    print("=" * 64)

    # ── Bar chart ────────────────────────────────────────────────────────────
    chart_path = os.path.join(save_dir, "per_class_iou.png")
    save_iou_bar_chart(
        per_class_mean, mean_iou, chart_path,
        title="Per-Class IoU on Validation Set",
    )

    print(f"\n  Saved outputs to: {save_dir}/")
    return mean_pixel_acc, mean_iou, per_class_mean


# ─────────────────────────────── Main ─────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SegFormer-B0 checkpoint")
    parser.add_argument("--config",     default="config.yaml",
                        help="Path to config YAML")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pth",
                        help="Path to .pth checkpoint")
    parser.add_argument("--save_dir",   default=None,
                        help="Override eval output dir (default: from config)")
    parser.add_argument("--device",     default=None,
                        help="Force device: cpu | cuda | mps")
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device(args.device)
    save_dir = args.save_dir or config["paths"]["eval_dir"]
    print(f"Device     : {device}")
    print(f"Checkpoint : {args.checkpoint}")

    class_names, class_colors, id2label, label2id = load_class_info(config)

    # Use only the val loader
    _, val_loader, _, n_val = build_dataloaders(config)
    print(f"Val samples: {n_val}")

    # Build model and load weights
    model = build_model(config, id2label, label2id)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)

    saved_epoch = ckpt.get("epoch", "?")
    saved_miou = ckpt.get("val_mean_iou", float("nan"))
    print(f"Checkpoint epoch: {saved_epoch}  (saved val mIoU={saved_miou:.4f})\n")

    evaluate(model, val_loader, device, config, class_names, class_colors, save_dir)


if __name__ == "__main__":
    main()
