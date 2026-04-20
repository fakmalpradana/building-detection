"""
Loss functions for building footprint extraction.

Implements all losses described in arXiv:2309.01656 §IV-C:

  1. Segmentation loss   — weighted BCE on [interior, edge] maps
  2. Frame field losses:
       a. Smoothness loss      (L_smooth)   — penalise abrupt frame changes
       b. Interior alignment   (L_intalign) — interior gradient ∥ frame
       c. Edge alignment       (L_edgealign)— edge gradient ∥ frame
       d. Interior-edge loss   (L_intedge)  — boundary gradient ≈ edge mask
  3. Adaptive weighting  — Kendall et al. homoscedastic uncertainty:
       L_total = Σᵢ Lᵢ / exp(sᵢ) + sᵢ   where sᵢ = log σᵢ²
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Utility ────────────────────────────────────────────────────────────────────

def _spatial_gradient(t: torch.Tensor) -> torch.Tensor:
    """
    Compute central-difference spatial gradients.

    Args:
        t: (B, C, H, W)

    Returns:
        (B, C, 2, H, W) — last axis is [dy, dx]
    """
    pad = F.pad(t, [1, 1, 1, 1], mode="replicate")
    dy = (pad[:, :, 2:, 1:-1] - pad[:, :, :-2, 1:-1]) * 0.5
    dx = (pad[:, :, 1:-1, 2:] - pad[:, :, 1:-1, :-2]) * 0.5
    return torch.stack([dy, dx], dim=2)  # (B, C, 2, H, W)


def _frame_field_to_angles(ff: torch.Tensor) -> torch.Tensor:
    """
    Extract the dominant frame angle at each pixel from (k0, k1).

    For a single-direction frame (k1 ≈ 0), k0 = -exp(4iθ), so:
        4θ = atan2(-Im(k0), -Re(k0))   →   θ = atan2(-Im(k0), -Re(k0)) / 4

    Returns:
        (B, H, W) dominant angle in radians ∈ (-π/4, π/4]
    """
    k0_re = ff[:, 0]  # (B, H, W)
    k0_im = ff[:, 1]
    angle_4theta = torch.atan2(-k0_im, -k0_re)  # (B, H, W)
    return angle_4theta / 4.0


def _gradient_angle(grad: torch.Tensor) -> torch.Tensor:
    """
    Compute per-pixel gradient angle.

    Args:
        grad: (B, 1, 2, H, W)  [dy, dx]

    Returns:
        (B, H, W)
    """
    dy = grad[:, 0, 0]  # (B, H, W)
    dx = grad[:, 0, 1]
    return torch.atan2(dy, dx)


# ── Frame Field Sub-Losses ─────────────────────────────────────────────────────

def loss_smooth(frame_field: torch.Tensor) -> torch.Tensor:
    """
    L_smooth = (1/HW) Σ_x ‖∇k̂₀(x)‖² + ‖∇k̂₁(x)‖²

    Penalises abrupt changes in the frame field, encouraging spatial
    coherence across homogeneous building regions.
    """
    # (B, 4, 2, H, W)
    grad = _spatial_gradient(frame_field)
    # sum over gradient directions and frame channels
    return grad.pow(2).sum(dim=(2,)).mean()


def loss_intedge(
    f_int: torch.Tensor,
    f_edge: torch.Tensor,
) -> torch.Tensor:
    """
    L_intedge (Eq. 5 in the paper):

        (1/HW) Σ_x max(1 - f_int, ‖∇f_int‖₂) · |‖∇f_int‖₂ - f_edge|

    Enforces that the magnitude of the interior gradient equals the
    predicted edge probability, linking segmentation to edge prediction.

    Args:
        f_int:  (B, 1, H, W) — interior probability [0, 1]
        f_edge: (B, 1, H, W) — edge probability [0, 1]
    """
    grad = _spatial_gradient(f_int)          # (B, 1, 2, H, W)
    grad_norm = grad.pow(2).sum(dim=2).sqrt()  # (B, 1, H, W)
    weight = torch.max(1.0 - f_int, grad_norm)
    return (weight * (grad_norm - f_edge).abs()).mean()


def loss_align(
    seg_map: torch.Tensor,
    frame_field: torch.Tensor,
    mask: torch.Tensor = None,
) -> torch.Tensor:
    """
    Generic alignment loss: penalises angular difference (mod π/2) between
    the spatial gradient of `seg_map` and the dominant frame direction.

    L_align = 1 - mean( cos(4 · (θ_grad - θ_frame)) )

    The 4× factor exploits the 4-fold symmetry of the frame (i.e. all four
    directions of {e^iθ, e^i(θ+π/2), …} are equivalent under cos(4·)).

    Args:
        seg_map:     (B, 1, H, W)
        frame_field: (B, 4, H, W)
        mask:        optional (B, 1, H, W) float — 1 where loss applies

    # TODO (Gemini CLI): Optimize this tensor operation — consider batched
    #                    complex arithmetic to avoid the atan2 round-trip.
    """
    grad = _spatial_gradient(seg_map)           # (B, 1, 2, H, W)
    theta_grad  = _gradient_angle(grad)         # (B, H, W)
    theta_frame = _frame_field_to_angles(frame_field)  # (B, H, W)

    cos_align = torch.cos(4.0 * (theta_grad - theta_frame))  # (B, H, W)

    if mask is not None:
        mask = mask.squeeze(1)
        return (1.0 - cos_align * mask).sum() / (mask.sum().clamp(min=1))
    return (1.0 - cos_align).mean()


# ── Segmentation Loss ──────────────────────────────────────────────────────────

def loss_segmentation(
    seg_logits: torch.Tensor,
    gt_interior: torch.Tensor,
    gt_edge: torch.Tensor,
    edge_weight: float = 3.0,
) -> torch.Tensor:
    """
    Weighted BCE loss on interior and edge prediction channels.

    Edge pixels are up-weighted by `edge_weight` because they are sparse but
    critical for accurate polygonization of dense building areas.

    Args:
        seg_logits:  (B, 2, H, W) — raw logits from SegmentationHead
        gt_interior: (B, 1, H, W) — binary interior mask
        gt_edge:     (B, 1, H, W) — binary edge mask
        edge_weight: scalar weight on edge BCE term (default 3.0)
    """
    l_int  = F.binary_cross_entropy_with_logits(
        seg_logits[:, :1], gt_interior, reduction="mean"
    )
    # Build per-pixel weight map: edge pixels × edge_weight, others × 1
    w_edge = torch.ones_like(gt_edge)
    w_edge[gt_edge > 0.5] = edge_weight

    l_edge = F.binary_cross_entropy_with_logits(
        seg_logits[:, 1:], gt_edge, weight=w_edge, reduction="mean"
    )
    return l_int + l_edge


# ── Adaptive Loss Weighting ────────────────────────────────────────────────────

class AdaptiveWeightedLoss(nn.Module):
    """
    Homoscedastic uncertainty-based adaptive loss weighting.

    Per Kendall & Gal (NeurIPS 2018):
        L_total = Σᵢ Lᵢ / exp(sᵢ) + sᵢ

    where sᵢ = log σᵢ² are **learnable** log-variance parameters.
    This eliminates the need to hand-tune λ weights between segmentation
    and frame field losses, which was a key ablation finding in the paper.

    Args:
        n_tasks: number of independent loss terms (default 2: seg + frame)

    Usage::

        awl = AdaptiveWeightedLoss(n_tasks=2)
        optimizer = Adam(list(model.parameters()) + list(awl.parameters()), lr=1e-4)
        total = awl(loss_seg, loss_frame)
    """

    def __init__(self, n_tasks: int = 2):
        super().__init__()
        # Initialise log-variances near 0 so initial weights ≈ 1
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, *losses: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            total_loss: scalar
            weights:    (n_tasks,) — exp(-sᵢ) for logging
        """
        assert len(losses) == len(self.log_vars), (
            f"Expected {len(self.log_vars)} losses, got {len(losses)}"
        )
        total = sum(
            loss / self.log_vars[i].exp() + self.log_vars[i]
            for i, loss in enumerate(losses)
        )
        weights = torch.exp(-self.log_vars).detach()
        return total, weights


# ── Combined Frame Field Loss ──────────────────────────────────────────────────

def loss_frame_field(
    frame_field: torch.Tensor,
    seg_probs: torch.Tensor,
    gt_frame_field: torch.Tensor,
    gt_interior: torch.Tensor,
    gt_edge: torch.Tensor,
    cfg: Dict,
) -> torch.Tensor:
    """
    Aggregated frame field loss:

        λ_smooth  · L_smooth
      + λ_intalign · L_intalign
      + λ_edgealign · L_edgealign
      + λ_intedge  · L_intedge
      + L1(frame_field, gt_frame_field)   [supervised frame field regression]

    Args:
        frame_field:    (B, 4, H, W) — predicted frame field (tanh output)
        seg_probs:      (B, 2, H, W) — predicted seg probabilities (sigmoid)
        gt_frame_field: (B, 4, H, W) — ground-truth frame field
        gt_interior:    (B, 1, H, W) — GT interior mask
        gt_edge:        (B, 1, H, W) — GT edge mask
        cfg:            loss config dict (lambda_smooth, lambda_align_int, …)

    # TODO (Gemini CLI): Optimize this function — the four spatial gradient
    #                    calls can be fused into a single batched operation
    #                    for a significant speedup on large batch sizes.
    """
    f_int  = seg_probs[:, :1]   # (B, 1, H, W)
    f_edge = seg_probs[:, 1:]

    l_smooth    = loss_smooth(frame_field)
    l_intalign  = loss_align(f_int,  frame_field, mask=gt_interior)
    l_edgealign = loss_align(f_edge, frame_field, mask=gt_edge)
    l_intedge   = loss_intedge(f_int, f_edge)

    # Supervised regression to GT frame field (only on building pixels)
    build_mask = (gt_interior + gt_edge).clamp(0, 1)
    l1_ff = (F.l1_loss(frame_field, gt_frame_field, reduction="none") * build_mask).mean()

    l_ff = (
          cfg.get("lambda_smooth",     0.5) * l_smooth
        + cfg.get("lambda_align_int",  0.2) * l_intalign
        + cfg.get("lambda_align_edge", 0.2) * l_edgealign
        + cfg.get("lambda_intedge",    0.1) * l_intedge
        + 1.0 * l1_ff
    )
    return l_ff
