"""
Super-Resolution module.

Architecture mirrors the RealESRGAN generator used in arXiv:2309.01656:
  - Pixel-unshuffle stem to handle large spatial inputs efficiently
  - Stack of Residual-in-Residual Dense Blocks (RRDB) — no BatchNorm
  - Pixel-shuffle upsampling head for ×2 or ×4 reconstruction
  - Improved U-Net discriminator with skip connections for adversarial training

Reference: Wang et al. "Real-ESRGAN: Training Real-World Blind Super-Resolution
           with Pure Synthetic Data", ICCVW 2021.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ── Dense Layer ───────────────────────────────────────────────────────────────

class DenseLayer(nn.Module):
    def __init__(self, in_ch: int, grow_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, grow_ch, 3, 1, 1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


# ── Residual Dense Block (RDB) ────────────────────────────────────────────────

class ResidualDenseBlock(nn.Module):
    """5-layer dense block with residual scaling (β = 0.2)."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.d1 = DenseLayer(num_feat,              num_grow_ch)
        self.d2 = DenseLayer(num_feat + num_grow_ch,     num_grow_ch)
        self.d3 = DenseLayer(num_feat + 2 * num_grow_ch, num_grow_ch)
        self.d4 = DenseLayer(num_feat + 3 * num_grow_ch, num_grow_ch)
        self.d5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.res_scale = 0.2
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.d1(x)
        x2 = self.d2(torch.cat([x, x1], dim=1))
        x3 = self.d3(torch.cat([x, x1, x2], dim=1))
        x4 = self.d4(torch.cat([x, x1, x2, x3], dim=1))
        x5 = self.d5(torch.cat([x, x1, x2, x3, x4], dim=1))
        return x5 * self.res_scale + x


# ── Residual-in-Residual Dense Block (RRDB) ──────────────────────────────────

class RRDB(nn.Module):
    """Three RDBs wrapped in a second residual with scaling (β = 0.2)."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.res_scale = 0.2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * self.res_scale + x


# ── SR Generator ──────────────────────────────────────────────────────────────

class SRGenerator(nn.Module):
    """
    RealESRGAN-style generator.

    Uses pixel-unshuffle at the stem (reduces spatial dims by `scale`, increases
    channels by scale²) so the RRDB trunk operates on a compact feature map.
    The head reverses this with pixel-shuffle upsampling.

    Args:
        in_channels:  RGB = 3
        num_feat:     base feature channels (default 64)
        num_block:    number of RRDB blocks (default 6, paper uses 23 for full)
        num_grow_ch:  dense growth channels (default 32)
        scale:        SR upscale factor — 2 or 4
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_feat: int = 64,
        num_block: int = 6,
        num_grow_ch: int = 32,
        scale: int = 2,
    ):
        super().__init__()
        self.scale = scale

        # Pixel-unshuffle stem: (B, C, H, W) → (B, C·scale², H/scale, W/scale)
        self.conv_first = nn.Conv2d(in_channels * (scale ** 2), num_feat, 3, 1, 1)

        # RRDB trunk
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        # Upsample head (one pixel-shuffle per power of 2)
        ups_layers = []
        for _ in range(int(math.log2(scale))):
            ups_layers += [
                nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1),
                nn.PixelShuffle(2),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        self.upsample = nn.Sequential(*ups_layers)

        self.conv_hr   = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, in_channels, 3, 1, 1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pixel-unshuffle: reduces spatial, expands channel
        feat = F.pixel_unshuffle(x, self.scale)
        feat = self.conv_first(feat)

        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat

        feat = self.upsample(feat)
        feat = self.act(self.conv_hr(feat))
        return self.conv_last(feat)


# ── U-Net Discriminator ───────────────────────────────────────────────────────

class DiscriminatorBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SRDiscriminator(nn.Module):
    """
    Improved U-Net discriminator with skip connections.

    Outputs a spatial map of realness values (pixel-wise), giving the
    generator finer-grained gradients to recover sharp edges and corners
    in dense building areas — critical for the slum scenario in the paper.

    # TODO (Gemini CLI): Generate comprehensive docstrings for this module
    #                    including input/output tensor shapes and training tips.
    """

    def __init__(self, in_channels: int = 3, num_feat: int = 64):
        super().__init__()
        # Encoder
        self.enc1 = DiscriminatorBlock(in_channels, num_feat,      stride=1)
        self.enc2 = DiscriminatorBlock(num_feat,    num_feat * 2,  stride=2)
        self.enc3 = DiscriminatorBlock(num_feat * 2, num_feat * 4, stride=2)
        self.enc4 = DiscriminatorBlock(num_feat * 4, num_feat * 8, stride=2)

        # Decoder (with skip connections for U-Net style)
        self.dec4 = DiscriminatorBlock(num_feat * 8, num_feat * 4, stride=1)
        self.up4  = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.dec3 = DiscriminatorBlock(num_feat * 8, num_feat * 2, stride=1)
        self.up3  = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.dec2 = DiscriminatorBlock(num_feat * 4, num_feat,     stride=1)
        self.up2  = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.dec1 = DiscriminatorBlock(num_feat * 2, num_feat,     stride=1)

        # Pixel-wise realness output
        self.out_conv = nn.Conv2d(num_feat, 1, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        d4 = self.up4(self.dec4(e4))
        d3 = self.up3(self.dec3(torch.cat([d4, e3], dim=1)))
        d2 = self.up2(self.dec2(torch.cat([d3, e2], dim=1)))
        d1 = self.dec1(torch.cat([d2, e1], dim=1))

        return self.out_conv(d1)
