"""
dataset.py
----------
PyTorch Dataset and DataLoader builder for the Semantic Drone Dataset.

Label convention
  aerial_drone_dataset/RGB_color_image_masks/RGB_color_image_masks/
  ↳ RGB PNG files where each pixel color maps to a class defined in
    class_dict_seg.csv.  The (R,G,B) tuple is looked up in a color→class
    index table built from the CSV.  Any pixel whose color is not in the
    table is mapped to ignore_index (255).
"""

import os
import random

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2


# ─────────────────────────────── helpers ──────────────────────────────────────

def _build_color_lut(class_colors: list) -> np.ndarray:
    """
    Build a 3-D lookup table of shape (256, 256, 256) mapping each (R,G,B)
    colour to its class index.  Indexed directly as lut[r, g, b].
    Unknown colours map to 255 (ignore_index).
    dtype uint8 holds all 24 class indices (0-23) plus 255 comfortably.
    """
    lut = np.full((256, 256, 256), 255, dtype=np.uint8)
    for cls_idx, (r, g, b) in enumerate(class_colors):
        lut[int(r), int(g), int(b)] = cls_idx
    return lut


def _load_mask(path: str, lut: np.ndarray) -> np.ndarray:
    """Return a (H, W) int64 array of class indices from an RGB mask PNG.

    Pixel values are guaranteed to be in {0, …, N-1, 255} — no other
    values can appear because the LUT is initialised to 255 everywhere.
    """
    rgb = np.array(Image.open(path).convert("RGB"), dtype=np.uint8)
    return lut[rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]].astype(np.int64)


def _build_transforms(image_size: int, augment: bool) -> A.Compose:
    ops = [A.Resize(image_size, image_size, interpolation=1)]
    if augment:
        ops += [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
            A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=30, val_shift_limit=15, p=0.4),
            A.GaussNoise(p=0.3),
            A.Blur(blur_limit=3, p=0.2),
            A.Affine(scale=(0.75, 1.25), translate_percent=(-0.1, 0.1),
                     rotate=(-30, 30), p=0.5),
            A.CoarseDropout(num_holes_range=(4, 8), hole_height_range=(32, 64),
                            hole_width_range=(32, 64), p=0.3),
        ]
    ops += [
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ]
    return A.Compose(ops)


# ─────────────────────────────── Dataset ──────────────────────────────────────

class DroneDataset(Dataset):
    """Paired aerial image + semantic mask dataset (RGB color masks)."""

    def __init__(
        self,
        image_paths: list[str],
        mask_paths: list[str],
        color_lut: np.ndarray,
        image_size: int = 512,
        augment: bool = False,
    ) -> None:
        assert len(image_paths) == len(mask_paths), "Image / mask count mismatch"
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.color_lut = color_lut
        self.transform = _build_transforms(image_size, augment)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = np.array(Image.open(self.image_paths[idx]).convert("RGB"))
        mask = _load_mask(self.mask_paths[idx], self.color_lut)

        out = self.transform(image=image, mask=mask)
        return out["image"], out["mask"].long()


# ─────────────────────────────── builder ──────────────────────────────────────

def build_dataloaders(
    config: dict,
) -> tuple[DataLoader, DataLoader, int, int]:
    """
    Build train / val DataLoaders from the configuration dictionary.

    Returns
    -------
    train_loader, val_loader, n_train, n_val
    """
    data_cfg = config["data"]
    train_cfg = config["training"]
    model_cfg = config["model"]

    root = data_cfg["root_dir"]
    images_dir = os.path.join(root, data_cfg["images_dir"])
    masks_dir = os.path.join(root, data_cfg["masks_dir"])

    # Build paired file lists (sorted for reproducibility)
    image_paths: list[str] = []
    mask_paths: list[str] = []

    for fname in sorted(os.listdir(images_dir)):
        stem = os.path.splitext(fname)[0]
        mask_path = os.path.join(masks_dir, stem + ".png")
        if os.path.exists(mask_path):
            image_paths.append(os.path.join(images_dir, fname))
            mask_paths.append(mask_path)

    if not image_paths:
        raise FileNotFoundError(
            f"No matched image/mask pairs found.\n"
            f"  images_dir : {images_dir}\n"
            f"  masks_dir  : {masks_dir}"
        )

    # Reproducible random split
    n = len(image_paths)
    rng = random.Random(train_cfg["seed"])
    indices = list(range(n))
    rng.shuffle(indices)

    split = int(n * data_cfg["train_split"])
    train_idx = indices[:split]
    val_idx = indices[split:]

    train_images = [image_paths[i] for i in train_idx]
    train_masks = [mask_paths[i] for i in train_idx]
    val_images = [image_paths[i] for i in val_idx]
    val_masks = [mask_paths[i] for i in val_idx]

    image_size = model_cfg["image_size"]
    num_workers = data_cfg.get("num_workers", 4)

    # Build RGB-to-class-index lookup table from class_dict_seg.csv
    _, class_colors, _, _ = load_class_info(config)
    color_lut = _build_color_lut(class_colors)

    train_ds = DroneDataset(train_images, train_masks, color_lut, image_size=image_size, augment=True)
    val_ds = DroneDataset(val_images, val_masks, color_lut, image_size=image_size, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, len(train_ds), len(val_ds)


def load_class_info(config: dict) -> tuple[list[str], list[tuple[int, int, int]], dict, dict]:
    """
    Parse class_dict_seg.csv and return:
      class_names, class_colors, id2label, label2id
    """
    csv_path = os.path.join(config["data"]["root_dir"], config["data"]["class_dict"])
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df["name"] = df["name"].str.strip()

    class_names = df["name"].tolist()
    class_colors = list(
        zip(df["r"].astype(int), df["g"].astype(int), df["b"].astype(int))
    )
    id2label = {i: name for i, name in enumerate(class_names)}
    label2id = {name: i for i, name in enumerate(class_names)}

    return class_names, class_colors, id2label, label2id
