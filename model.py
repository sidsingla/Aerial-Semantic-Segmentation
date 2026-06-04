"""
model.py
--------
Build a SegFormer-B0 model for fine-tuning on the Semantic Drone Dataset.

The model is loaded from the HuggingFace Hub with pretrained Mix-Transformer
weights. The classification head is re-initialised for `num_classes` outputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation


def build_model(
    config: dict,
    id2label: dict[int, str],
    label2id: dict[str, int],
) -> SegformerForSemanticSegmentation:
    """
    Load SegFormer-B0 with a fresh decode head sized for `num_classes`.

    The encoder weights are initialised from `model.name` (nvidia/mit-b0)
    and the decode head is randomly initialised (fine-tuned from scratch).

    Parameters
    ----------
    config   : full YAML config dict
    id2label : {class_index: class_name}
    label2id : {class_name: class_index}
    """
    model_cfg = config["model"]
    pretrained = model_cfg["name"]          # "nvidia/mit-b0"
    num_classes = model_cfg["num_classes"]  # 24
    ignore_index = model_cfg.get("ignore_index", 255)

    # Load base config and override classification head settings
    seg_config = SegformerConfig.from_pretrained(
        pretrained,
        num_labels=num_classes,
        id2label=id2label,
        label2id=label2id,
        semantic_loss_ignore_index=ignore_index,
    )

    # Load backbone weights via safetensors (avoids torch.load CVE-2025-32434).
    # The decode head is re-initialised because num_labels changed.
    model = SegformerForSemanticSegmentation.from_pretrained(
        pretrained,
        config=seg_config,
        ignore_mismatched_sizes=True,
        use_safetensors=True,
    )

    return model


def upsample_logits(
    logits: torch.Tensor,
    target_size: tuple[int, int],
) -> torch.Tensor:
    """
    Bilinearly upsample SegFormer logits (H/4, W/4) to `target_size`.

    Parameters
    ----------
    logits      : (B, num_classes, H/4, W/4)
    target_size : (H, W) – typically the label / input image spatial size
    """
    return F.interpolate(
        logits,
        size=target_size,
        mode="bilinear",
        align_corners=False,
    )


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
