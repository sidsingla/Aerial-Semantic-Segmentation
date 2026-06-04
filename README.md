# Aerial Semantic Segmentation

Fine-tuning **SegFormer-B0** on the [Semantic Drone Dataset](https://www.kaggle.com/datasets/bulentsiyah/semantic-drone-dataset) for pixel-level scene understanding of aerial imagery.

---

## Dataset

Download from Kaggle: **[bulentsiyah/semantic-drone-dataset](https://www.kaggle.com/datasets/bulentsiyah/semantic-drone-dataset)**

| Item | Details |
|---|---|
| Original images | `aerial_drone_dataset/dataset/semantic_drone_dataset/original_images/` |
| Label masks | `aerial_drone_dataset/dataset/semantic_drone_dataset/label_images_semantic/` |
| RGB colour masks | `aerial_drone_dataset/RGB_color_image_masks/RGB_color_image_masks/` |
| Class dictionary | `aerial_drone_dataset/class_dict_seg.csv` |
| Classes | 24 (unlabeled, paved-area, grass, water, roof, person, car, …) |

Label masks are grayscale / palette-mode PNGs where each pixel value is the class index (0–23). Pixel value `255` is treated as *ignore* and excluded from loss and metrics.

---

## Project Structure

```
aerial_semantic_segmentation/
├── aerial_drone_dataset/          # raw data (not committed)
├── config.yaml                    # all configurable hyper-parameters
├── requirements.txt
├── setup_env.sh                   # create + populate conda env
│
├── explore_data.py                # EDA: stats, sample grid, class distribution
├── dataset.py                     # DroneDataset + DataLoader builder
├── model.py                       # SegFormer-B0 model builder
├── utils.py                       # metrics (pixel acc, mIoU) + visualisation
├── train.py                       # training loop + TensorBoard logging
└── evaluate.py                    # checkpoint evaluation + per-class IoU chart
```

---

## Setup

### 1 — Create the conda environment

```bash
bash setup_env.sh
conda activate py311-aerial-semantic-seg
```

> The script creates `py311-aerial-semantic-seg` (Python 3.11) and installs everything in `requirements.txt`.

### 2 — Verify the data

```bash
python explore_data.py
# → explore_outputs/sample_grid.png   (image / mask pairs)
# → explore_outputs/class_dist.png    (class pixel frequency)
```

---

## Configuration (`config.yaml`)

All key parameters live in one file:

| Section | Key | Default | Description |
|---|---|---|---|
| `data` | `train_split` | `0.8` | Fraction used for training |
| `data` | `num_workers` | `4` | DataLoader workers (set `0` on macOS if issues) |
| `model` | `name` | `nvidia/mit-b0` | HuggingFace model hub ID |
| `model` | `num_classes` | `24` | Number of segmentation classes |
| `model` | `image_size` | `512` | All images are resized to this value |
| `model` | `ignore_index` | `255` | Pixel label excluded from loss/metrics |
| `training` | `epochs` | `10` | Total training epochs |
| `training` | `batch_size` | `4` | Samples per GPU step |
| `training` | `learning_rate` | `6e-5` | AdamW peak LR |
| `training` | `lr_scheduler` | `polynomial` | `polynomial` \| `cosine` \| `linear` |
| `training` | `warmup_ratio` | `0.1` | Fraction of steps used for warmup |
| `training` | `gradient_clip` | `1.0` | Max grad norm (`0` to disable) |
| `paths` | `checkpoint_dir` | `checkpoints/` | Where to save `.pth` files |
| `paths` | `tensorboard_dir` | `runs/` | TensorBoard log directory |
| `paths` | `eval_dir` | `eval_outputs/` | Evaluation output directory |

---

## Training

```bash
python train.py                          # default: config.yaml
python train.py --config config.yaml
python train.py --device cpu             # force CPU (MPS/CUDA auto-detected)
```

**What happens:**

1. Splits data 80 / 20 (train / val) with a fixed seed.
2. Loads `nvidia/mit-b0` pretrained encoder; re-initialises the decode head for 24 classes.
3. Trains for 10 epochs with AdamW + polynomial LR decay + linear warmup.
4. After **every epoch**:
   - Validates on the held-out split.
   - Logs loss, pixel accuracy, and mIoU to TensorBoard.
   - Saves a prediction grid to `eval_outputs/epoch_NNN.png`.
   - Saves `checkpoints/best_model.pth` (best val mIoU) and `checkpoints/latest_model.pth`.

### Monitor with TensorBoard

```bash
tensorboard --logdir runs
# open http://localhost:6006
```

Tracked scalars:

| Tag | Description |
|---|---|
| `train/loss_step` | Step-level training loss |
| `train/lr` | Learning rate per step |
| `train/loss_epoch` | Epoch-averaged training loss |
| `val/loss` | Validation loss |
| `val/pixel_accuracy` | Pixel accuracy on validation set |
| `val/mean_iou` | Mean IoU on validation set |
| `val/predictions` | Prediction grid image |

---

## Evaluation

```bash
python evaluate.py
python evaluate.py --checkpoint checkpoints/best_model.pth
python evaluate.py --checkpoint checkpoints/best_model.pth --save_dir my_eval/
```

**Outputs:**

| File | Description |
|---|---|
| `eval_outputs/per_class_iou.png` | Per-class IoU bar chart |
| `eval_outputs/batch_NNN.png` | Sample prediction grids (8 batches) |
| Console | Overall pixel accuracy, mean IoU, per-class IoU table |

---

## Model

**SegFormer-B0** (`nvidia/mit-b0` from HuggingFace):

- Hierarchical Mix-Transformer encoder (B0 = lightest variant, ~3.7M params).
- Chosen for its **small model size and fast training/inference**, making it practical to run on CPU or Apple Silicon without a dedicated GPU.
- All-MLP decoder head re-initialised for 24 classes.
- Input: 512 × 512 RGB (ImageNet normalisation).
- Output: logits at H/4 × W/4, bilinearly upsampled to 512 × 512 for loss and metrics.

---

## Metrics

| Metric | Definition |
|---|---|
| **Pixel Accuracy** | Fraction of correctly classified pixels (ignoring `ignore_index`) |
| **Mean IoU (mIoU)** | Average Intersection-over-Union across classes present in the batch |

---

## Requirements

- Python 3.11
- PyTorch ≥ 2.3 (MPS / CUDA / CPU)
- transformers ≥ 4.40 (SegFormer)
- albumentations ≥ 1.4 (augmentations)
- tensorboard ≥ 2.16
