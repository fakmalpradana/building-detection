"""
Multitask Learning module.

Architecture (per arXiv:2309.01656 §IV-B):
  - Shared U-Net encoder-decoder backbone operating on SR imagery
  - Segmentation head  → 2 channels [interior_prob, edge_prob]
  - Frame Field head   → 4 channels [Re(k0), Im(k0), Re(k1), Im(k1)]
    where f(z) = z⁴ + k₁z² + k₀  encodes the 4-fold frame at each pixel

The frame field represents building edge orientations as complex coefficients.
At a boundary pixel with tangent angle θ:
    k₀ = -exp(4iθ)  →  [Re, Im] = [-cos(4θ), -sin(4θ)]
    k₁ = 0

At corners (two tangent directions θ₁, θ₂):
    k₀ = exp(2iθ₁) · exp(2iθ₂)
    k₁ = -(exp(2iθ₁) + exp(2iθ₂))

Both heads branch off the same decoder feature map so gradients flow through
a shared representation, enforcing consistency between segmentation and frame
field as described in the coupling losses (see losses.py).
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Building blocks ────────────────────────────────────────────────────────────

class ConvBnReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DoubleConv(nn.Module):
    """Two consecutive Conv-BN-ReLU layers (standard U-Net building block)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvBnReLU(in_ch, out_ch),
            ConvBnReLU(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.conv(x)
        return feat, self.pool(feat)  # (skip, pooled)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Handle potential size mismatches from odd dimensions
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


# ── U-Net Backbone ─────────────────────────────────────────────────────────────

class UNetBackbone(nn.Module):
    """
    Shared encoder-decoder backbone for multitask learning.

    Encoder channels:  [64, 128, 256, 512]
    Decoder channels:  [256, 128, 64, 32]
    Bottleneck:        1024 channels

    # TODO (Gemini CLI): Generate comprehensive docstrings with tensor shapes
    #                    at each skip connection for this backbone.
    """

    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels: List[int] = None,
        decoder_channels: List[int] = None,
    ):
        super().__init__()
        enc_ch = encoder_channels or [64, 128, 256, 512]
        dec_ch = decoder_channels or [256, 128, 64, 32]

        # Encoder
        self.enc1 = EncoderBlock(in_channels, enc_ch[0])
        self.enc2 = EncoderBlock(enc_ch[0],  enc_ch[1])
        self.enc3 = EncoderBlock(enc_ch[1],  enc_ch[2])
        self.enc4 = EncoderBlock(enc_ch[2],  enc_ch[3])

        # Bottleneck
        self.bottleneck = DoubleConv(enc_ch[3], enc_ch[3] * 2)

        # Decoder
        self.dec4 = DecoderBlock(enc_ch[3] * 2, enc_ch[3], dec_ch[0])
        self.dec3 = DecoderBlock(dec_ch[0],     enc_ch[2], dec_ch[1])
        self.dec2 = DecoderBlock(dec_ch[1],     enc_ch[1], dec_ch[2])
        self.dec1 = DecoderBlock(dec_ch[2],     enc_ch[0], dec_ch[3])

        self.out_channels = dec_ch[3]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1, p1 = self.enc1(x)
        s2, p2 = self.enc2(p1)
        s3, p3 = self.enc3(p2)
        s4, p4 = self.enc4(p3)

        b = self.bottleneck(p4)

        d4 = self.dec4(b,  s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        return d1  # (B, dec_ch[-1], H, W)


# ── Task Heads ────────────────────────────────────────────────────────────────

class SegmentationHead(nn.Module):
    """
    Predicts a 2-channel map:
      - ch 0: interior probability  (sigmoid → building interior)
      - ch 1: edge probability      (sigmoid → building boundary/edge)

    Sigmoid is NOT applied here — use BCEWithLogitsLoss during training and
    torch.sigmoid() during inference.
    """

    def __init__(self, in_ch: int):
        super().__init__()
        self.head = nn.Sequential(
            ConvBnReLU(in_ch, in_ch),
            nn.Conv2d(in_ch, 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)  # (B, 2, H, W)


class FrameFieldHead(nn.Module):
    """
    Predicts a 4-channel complex frame field map [Re(k0), Im(k0), Re(k1), Im(k1)].

    The output represents the polynomial f(z) = z⁴ + k₁z² + k₀ whose roots
    define four orientation vectors at each pixel, capturing both edge tangents
    and corner geometry of building footprints.

    tanh activation constrains outputs to [-1, 1] (unit-circle-compatible).
    """

    def __init__(self, in_ch: int):
        super().__init__()
        self.head = nn.Sequential(
            ConvBnReLU(in_ch, in_ch),
            nn.Conv2d(in_ch, 4, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)  # (B, 4, H, W)


# ── Multitask Module ──────────────────────────────────────────────────────────

class MultitaskModule(nn.Module):
    """
    Full multitask learning network (shared backbone + two heads).

    Returns a dict with keys:
        "seg"         : (B, 2, H, W)  logits — [interior, edge]
        "frame_field" : (B, 4, H, W)  tanh   — [Re(k0), Im(k0), Re(k1), Im(k1)]

    Usage::

        model = MultitaskModule(in_channels=3)
        out = model(sr_image)           # sr_image: (B, 3, H*scale, W*scale)
        seg_logits   = out["seg"]
        frame_field  = out["frame_field"]

    # TODO (Gemini CLI): Generate comprehensive docstrings for this class
    #                    including typical input/output tensor shapes and
    #                    an example inference snippet.
    """

    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels: List[int] = None,
        decoder_channels: List[int] = None,
    ):
        super().__init__()
        self.backbone   = UNetBackbone(in_channels, encoder_channels, decoder_channels)
        feat_ch         = self.backbone.out_channels
        self.seg_head   = SegmentationHead(feat_ch)
        self.ff_head    = FrameFieldHead(feat_ch)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.backbone(x)
        return {
            "seg":         self.seg_head(feat),
            "frame_field": self.ff_head(feat),
        }
