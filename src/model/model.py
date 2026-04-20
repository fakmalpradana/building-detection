"""
Full end-to-end building footprint extraction model.

Pipeline (arXiv:2309.01656):
    Raw patch (B, 3, H, W)
        │
        ▼
    SRGenerator  ──────────────────────────────  ×scale upsampling
        │
        ▼
    MultitaskModule  ──── SegmentationHead  →  (B, 2, H·s, W·s)
                     └─── FrameFieldHead   →  (B, 4, H·s, W·s)

The SR and multitask modules can be trained jointly or in two stages:
    Stage 1: Pre-train SR with L1 + adversarial loss (SRDiscriminator).
    Stage 2: Freeze SR, train multitask with segmentation + frame field losses.
    Stage 3 (optional): Joint fine-tuning with adaptive loss weighting.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sr_module import SRGenerator, SRDiscriminator
from .multitask import MultitaskModule


class BuildingExtractionModel(nn.Module):
    """
    Composite model: SR generator → multitask learning module.

    Args:
        sr_cfg:       dict with keys matching SRGenerator.__init__ signature
        multitask_cfg: dict with keys matching MultitaskModule.__init__ signature

    Outputs (dict):
        "sr_image"    : (B, 3, H·s, W·s) — super-resolved image
        "seg"         : (B, 2, H·s, W·s) — segmentation logits [interior, edge]
        "frame_field" : (B, 4, H·s, W·s) — frame field [Re(k0), Im(k0), Re(k1), Im(k1)]

    Usage::

        model = BuildingExtractionModel(sr_cfg, multitask_cfg)
        out = model(patch)              # patch: (B, 3, 256, 256)
        seg_probs = torch.sigmoid(out["seg"])
        frame_field = out["frame_field"]    # already tanh-bounded
    """

    def __init__(self, sr_cfg: Dict, multitask_cfg: Dict):
        super().__init__()
        self.sr_generator = SRGenerator(**sr_cfg)
        self.multitask    = MultitaskModule(**multitask_cfg)
        self.scale        = sr_cfg.get("scale", 2)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        sr_image = self.sr_generator(x)
        # Clamp to valid image range before passing to segmentation
        sr_image_clamped = sr_image.clamp(0.0, 1.0)
        task_out = self.multitask(sr_image_clamped)
        return {
            "sr_image":    sr_image,
            **task_out,
        }

    def freeze_sr(self):
        """Freeze SR generator parameters (call after SR pre-training)."""
        for p in self.sr_generator.parameters():
            p.requires_grad_(False)

    def unfreeze_sr(self):
        for p in self.sr_generator.parameters():
            p.requires_grad_(True)

    def multitask_parameters(self):
        return self.multitask.parameters()

    def sr_parameters(self):
        return self.sr_generator.parameters()


# ── Factory ────────────────────────────────────────────────────────────────────

def build_model(cfg: Dict) -> "BuildingExtractionModel":
    """
    Build the full model from a config dict (matches configs/default.yaml layout).

    Args:
        cfg: full config dict (model section)

    Returns:
        BuildingExtractionModel instance
    """
    sr_cfg = {
        "in_channels": cfg["sr"].get("in_channels", 3),
        "num_feat":    cfg["sr"].get("num_feat",    64),
        "num_block":   cfg["sr"].get("num_block",   6),
        "num_grow_ch": cfg["sr"].get("num_grow_ch", 32),
        "scale":       cfg["sr"].get("scale",       2),
    }
    mt_cfg = {
        "in_channels":      cfg["backbone"].get("in_channels",      3),
        "encoder_channels": cfg["backbone"].get("encoder_channels", [64, 128, 256, 512]),
        "decoder_channels": cfg["backbone"].get("decoder_channels", [256, 128, 64, 32]),
    }
    return BuildingExtractionModel(sr_cfg=sr_cfg, multitask_cfg=mt_cfg)


def build_discriminator(cfg: Dict) -> SRDiscriminator:
    return SRDiscriminator(
        in_channels=cfg["sr"].get("in_channels", 3),
        num_feat=cfg["sr"].get("num_feat", 64),
    )
