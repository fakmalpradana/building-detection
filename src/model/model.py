"""
Full end-to-end building footprint extraction model.

Pipeline (arXiv:2309.01656):
    Raw patch (B, 3, H, W)
        │
        ├─ use_sr=True  → SRGenerator (×scale) → SR image (B, 3, H·s, W·s)
        └─ use_sr=False → passthrough            → same image (B, 3, H, W)
                                    │
                                    ▼
                    MultitaskModule
                        ├── SegmentationHead  → (B, 2, H_out, W_out)
                        └── FrameFieldHead    → (B, 4, H_out, W_out)

SR is **optional** (default use_sr=False) so the pipeline works without
the extra memory footprint of the generator — useful on smaller GPUs or
when the input imagery already has sufficient resolution.

When use_sr=False:
  - No SRGenerator is instantiated (saves ~70 MB VRAM).
  - scale is forced to 1 → GT masks need no resizing.
  - No adversarial (GAN) training loop is executed.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sr_module import SRGenerator, SRDiscriminator
from .multitask import MultitaskModule


class BuildingExtractionModel(nn.Module):
    """
    Composite model: optional SR generator → multitask learning module.

    Args:
        sr_cfg:        dict with keys matching SRGenerator.__init__ signature.
                       Ignored when use_sr=False.
        multitask_cfg: dict with keys matching MultitaskModule.__init__ signature.
        use_sr:        if True, run SR before multitask; if False, bypass SR.
                       Default: False.

    Outputs (dict):
        "sr_image"    : (B, 3, H_out, W_out) — SR image or passthrough input
        "seg"         : (B, 2, H_out, W_out) — segmentation logits
        "frame_field" : (B, 4, H_out, W_out) — frame field [Re(k0), Im(k0), Re(k1), Im(k1)]

    Usage::

        # Lightweight mode (no SR) — default
        model = BuildingExtractionModel(sr_cfg, mt_cfg, use_sr=False)

        # Full SR mode
        model = BuildingExtractionModel(sr_cfg, mt_cfg, use_sr=True)

        out = model(patch)
        seg_probs   = torch.sigmoid(out["seg"])
        frame_field = out["frame_field"]
    """

    def __init__(self, sr_cfg: Dict, multitask_cfg: Dict, use_sr: bool = False):
        super().__init__()
        self.use_sr = use_sr

        if use_sr:
            self.sr_generator = SRGenerator(**sr_cfg)
            self.scale        = sr_cfg.get("scale", 2)
        else:
            self.sr_generator = None
            self.scale        = 1  # no upsampling → GT masks need no resize

        self.multitask = MultitaskModule(**multitask_cfg)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.use_sr and self.sr_generator is not None:
            sr_image = self.sr_generator(x)
            feat     = sr_image.clamp(0.0, 1.0)
        else:
            sr_image = x
            feat     = x

        task_out = self.multitask(feat)
        return {"sr_image": sr_image, **task_out}

    # ── Utility helpers ────────────────────────────────────────────────────────

    def freeze_sr(self):
        """Freeze SR generator params (call after SR pre-training stage)."""
        if self.sr_generator is not None:
            for p in self.sr_generator.parameters():
                p.requires_grad_(False)

    def unfreeze_sr(self):
        if self.sr_generator is not None:
            for p in self.sr_generator.parameters():
                p.requires_grad_(True)

    def multitask_parameters(self):
        return self.multitask.parameters()

    def sr_parameters(self):
        if self.sr_generator is not None:
            return self.sr_generator.parameters()
        return iter([])  # empty iterator when SR is disabled


# ── Factory ────────────────────────────────────────────────────────────────────

def build_model(cfg: Dict) -> "BuildingExtractionModel":
    """
    Build the full model from a config dict (matches configs/default.yaml).

    Args:
        cfg: model section of the config dict

    Returns:
        BuildingExtractionModel instance
    """
    use_sr = cfg.get("use_sr", False)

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
    return BuildingExtractionModel(sr_cfg=sr_cfg, multitask_cfg=mt_cfg, use_sr=use_sr)


def build_discriminator(cfg: Dict) -> Optional[SRDiscriminator]:
    """Return discriminator only when SR is enabled."""
    if not cfg.get("use_sr", False):
        return None
    return SRDiscriminator(
        in_channels=cfg["sr"].get("in_channels", 3),
        num_feat=cfg["sr"].get("num_feat", 64),
    )
