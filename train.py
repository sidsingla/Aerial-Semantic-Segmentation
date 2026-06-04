"""
train.py
--------
Fine-tune SegFormer-B0 on the Semantic Drone Dataset.

Usage
-----
    python train.py                          # uses config.yaml
    python train.py --config config.yaml
    python train.py --config config.yaml --device cpu

TensorBoard
-----------
    tensorboard --logdir runs

Checkpoints
-----------
    checkpoints/best_model.pth   – highest val mIoU seen so far
    checkpoints/latest_model.pth – end of every epoch
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import get_scheduler

from dataset import build_dataloaders, load_class_info
from model import build_model, count_parameters, upsample_logits
from utils import compute_metrics, fig_to_tensor, save_iou_bar_chart, visualize_predictions
from loss import dice_loss


# ─────────────────────────────── Setup ────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(override: str | None = None) -> torch.device:
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ─────────────────────────────── Train one epoch ──────────────────────────────

def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    device: torch.device,
    config: dict,
    writer: SummaryWriter,
    epoch: int,
    global_step: int,
) -> tuple[float, int]:
    model.train()
    log_interval = config["logging"]["log_interval"]
    grad_clip = config["training"]["gradient_clip"]

    num_classes  = config["model"]["num_classes"]
    ignore_index = config["model"].get("ignore_index", 255)
    dice_w = float(config["training"].get("dice_loss_weight", 0.0))
    ce_w   = 1.0 - dice_w

    total_loss = 0.0
    pbar = tqdm(loader, desc=f"Epoch {epoch + 1:>2} [train]", leave=False)

    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        # SegFormerForSemanticSegmentation computes CE loss internally when
        # `labels` is passed; logits shape: (B, C, H/4, W/4).
        outputs = model(pixel_values=images, labels=masks)

        if dice_w > 0.0:
            d_loss = dice_loss(outputs.logits, masks, num_classes, ignore_index)
            loss = ce_w * outputs.loss + dice_w * d_loss
        else:
            loss = outputs.loss

        optimizer.zero_grad()
        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        global_step += 1

        if global_step % log_interval == 0:
            lr = optimizer.param_groups[0]["lr"]
            writer.add_scalar("train/loss_step", loss.item(), global_step)
            writer.add_scalar("train/lr", lr, global_step)
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

    avg_loss = total_loss / len(loader)
    return avg_loss, global_step


# ─────────────────────────────── Validate ─────────────────────────────────────

@torch.no_grad()
def validate(
    model,
    loader,
    device: torch.device,
    config: dict,
    class_colors: list,
    class_names: list,
    writer: SummaryWriter,
    epoch: int,
) -> tuple[float, float, float, dict[str, float]]:
    model.eval()
    image_size = config["model"]["image_size"]
    num_classes = config["model"]["num_classes"]
    ignore_index = config["model"].get("ignore_index", 255)
    eval_dir = config["paths"]["eval_dir"]

    total_loss = 0.0
    all_pixel_acc: list[float] = []
    all_mean_iou: list[float] = []
    all_per_class_iou: list[list[float]] = []   # [n_batches, num_classes]

    vis_batch: dict = {}

    pbar = tqdm(loader, desc=f"Epoch {epoch + 1:>2} [val]  ", leave=False)
    for step, (images, masks) in enumerate(pbar):
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(pixel_values=images, labels=masks)
        total_loss += outputs.loss.item()

        up_logits = upsample_logits(outputs.logits, (image_size, image_size))
        preds = up_logits.argmax(dim=1)

        pixel_acc, mean_iou, iou_list = compute_metrics(preds, masks, num_classes, ignore_index)
        all_pixel_acc.append(pixel_acc)
        all_mean_iou.append(mean_iou)
        all_per_class_iou.append(iou_list)
        pbar.set_postfix(loss=f"{outputs.loss.item():.4f}", mIoU=f"{mean_iou:.4f}")

        if step == 0:
            vis_batch = dict(images=images.cpu(), preds=preds.cpu(), gts=masks.cpu())

    avg_loss = total_loss / len(loader)
    avg_pixel_acc = float(np.mean(all_pixel_acc))
    avg_mean_iou = float(np.mean(all_mean_iou))

    # ── Per-class IoU (NaN-safe mean across batches) ────────────────────────────
    per_class_arr = np.nanmean(all_per_class_iou, axis=0)   # (num_classes,)
    per_class_iou: dict[str, float] = {
        class_names[i]: float(per_class_arr[i]) if not np.isnan(per_class_arr[i]) else 0.0
        for i in range(num_classes)
    }

    # ── TensorBoard scalar logs ────────────────────────────────────────────
    writer.add_scalar("val/loss", avg_loss, epoch)
    writer.add_scalar("val/pixel_accuracy", avg_pixel_acc, epoch)
    writer.add_scalar("val/mean_iou", avg_mean_iou, epoch)
    for cls_name, iou_val in per_class_iou.items():
        writer.add_scalar(f"val/per_class_iou/{cls_name}", iou_val, epoch)

    # ── Prediction grid image ────────────────────────────────────────────────
    if vis_batch:
        os.makedirs(eval_dir, exist_ok=True)
        save_path = os.path.join(eval_dir, f"epoch_{epoch + 1:03d}.png")
        visualize_predictions(
            vis_batch["images"],
            vis_batch["preds"],
            vis_batch["gts"],
            class_colors,
            class_names,
            n=4,
            save_path=save_path,
        )
        img_tensor = fig_to_tensor(save_path)
        if img_tensor is not None:
            writer.add_image("val/predictions", img_tensor, epoch)

    return avg_loss, avg_pixel_acc, avg_mean_iou, per_class_iou


# ─────────────────────────────── Main ─────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train SegFormer-B0 on Semantic Drone Dataset")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    parser.add_argument("--device", default=None, help="Force device: cpu | cuda | mps")
    parser.add_argument("--resume", default=None,
                        help="Resume from a specific checkpoint .pth file")
    parser.add_argument("--no-resume", action="store_true",
                        help="Start training from scratch, ignoring existing checkpoints")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["training"]["seed"])
    device = get_device(args.device)
    print(f"Device : {device}")

    # Class metadata
    class_names, class_colors, id2label, label2id = load_class_info(config)
    print(f"Classes: {len(class_names)}")

    # Data
    train_loader, val_loader, n_train, n_val = build_dataloaders(config)
    print(f"Train  : {n_train} samples  |  Val: {n_val} samples")

    # Model
    model = build_model(config, id2label, label2id).to(device)
    params = count_parameters(model)
    print(f"Params : {params['total']:,} total  |  {params['trainable']:,} trainable")

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    # LR scheduler with linear warmup
    epochs = config["training"]["epochs"]
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * config["training"]["warmup_ratio"])
    scheduler = get_scheduler(
        name=config["training"]["lr_scheduler"],
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(f"LR scheduler : {config['training']['lr_scheduler']}  "
          f"(warmup {warmup_steps} / {total_steps} steps)")

    # TensorBoard
    tb_dir = config["paths"]["tensorboard_dir"]
    os.makedirs(tb_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_dir)

    # Checkpoints dir
    ckpt_dir = config["paths"]["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)

    best_miou = 0.0
    global_step = 0
    start_epoch = 0

    # ── Resume from checkpoint (auto-detects latest_model.pth if not overridden) ──────────
    if not args.no_resume:
        resume_path = args.resume or os.path.join(ckpt_dir, "latest_model.pth")
        if os.path.exists(resume_path):
            print(f"\nResuming from: {resume_path}")
            ckpt_r = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt_r["model_state_dict"])
            optimizer.load_state_dict(ckpt_r["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt_r:
                scheduler.load_state_dict(ckpt_r["scheduler_state_dict"])
            start_epoch = ckpt_r["epoch"] + 1
            best_miou = ckpt_r.get("val_mean_iou", 0.0)
            global_step = start_epoch * len(train_loader)
            print(f"  Resuming epoch {start_epoch}/{epochs}  |  best mIoU so far: {best_miou:.4f}")

    print("\n" + "=" * 64)
    print("  Training")
    print("=" * 64)

    last_per_class_iou: dict[str, float] = {}
    for epoch in range(start_epoch, epochs):
        # ── Train ────────────────────────────────────────────────────────────
        train_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, scheduler,
            device, config, writer, epoch, global_step,
        )
        writer.add_scalar("train/loss_epoch", train_loss, epoch)

        # ── Validate ─────────────────────────────────────────────────────────
        val_loss, val_pixel_acc, val_mean_iou, last_per_class_iou = validate(
            model, val_loader, device, config,
            class_colors, class_names, writer, epoch,
        )

        print(
            f"Epoch {epoch + 1:>2}/{epochs}"
            f"  train_loss={train_loss:.4f}"
            f"  val_loss={val_loss:.4f}"
            f"  pixel_acc={val_pixel_acc:.4f}"
            f"  mIoU={val_mean_iou:.4f}"
        )

        # ── Checkpoints ──────────────────────────────────────────────────────
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_mean_iou": val_mean_iou,
            "val_pixel_acc": val_pixel_acc,
            "config": config,
        }

        torch.save(state, os.path.join(ckpt_dir, "latest_model.pth"))

        if val_mean_iou > best_miou:
            best_miou = val_mean_iou
            torch.save(state, os.path.join(ckpt_dir, "best_model.pth"))
            print(f"  ↳ New best mIoU={best_miou:.4f}  (checkpoint saved)")

    writer.close()

    # ── Final per-class IoU bar chart ────────────────────────────────────────────
    if last_per_class_iou:
        os.makedirs(config["paths"]["eval_dir"], exist_ok=True)
        bar_path = os.path.join(config["paths"]["eval_dir"], "final_iou_chart.png")
        save_iou_bar_chart(
            last_per_class_iou,
            best_miou,
            bar_path,
            title=f"Per-Class IoU – Epoch {epochs} (best mIoU = {best_miou:.4f})",
        )
        print(f"  Final IoU chart : {bar_path}")

    print("\n" + "=" * 64)
    print(f"  Training complete.  Best val mIoU: {best_miou:.4f}")
    print(f"  Checkpoints : {ckpt_dir}/")
    print(f"  TensorBoard : tensorboard --logdir {tb_dir}")
    print("=" * 64)


if __name__ == "__main__":
    main()
