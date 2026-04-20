"""
Training loop for building footprint extraction.

Two-stage strategy matching the paper:
  Stage 1 (sr_pretrain_epochs > 0):
      Train only the SR generator with L1 + adversarial loss.
      Discriminator is updated with GAN loss (LSGAN variant).

  Stage 2 (remaining epochs):
      Optionally freeze SR, train the full model jointly with:
        - Segmentation loss (weighted BCE on interior + edge)
        - Frame field losses (smooth + alignment + intedge + L1 GT)
      Losses are balanced by AdaptiveWeightedLoss (learnable σ²).

Checkpointing, TensorBoard logging, and gradient clipping are included.

Usage (via main.py CLI, not called directly):
    python main.py --train --config configs/default.yaml
"""

import logging
import os
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .data.dataset import build_dataloaders
from .model.model import build_model, build_discriminator
from .model.losses import (
    AdaptiveWeightedLoss,
    loss_segmentation,
    loss_frame_field,
)

logger = logging.getLogger(__name__)


# ── Metric helpers ─────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_iou(pred_logits: torch.Tensor, gt: torch.Tensor, threshold: float = 0.5) -> float:
    pred  = (torch.sigmoid(pred_logits) > threshold).float()
    inter = (pred * gt).sum()
    union = pred.sum() + gt.sum() - inter
    return (inter / (union + 1e-8)).item()


# ── Checkpointing ──────────────────────────────────────────────────────────────

def save_checkpoint(
    path: str,
    epoch: int,
    model: nn.Module,
    discriminator: nn.Module,
    optimizer_g: optim.Optimizer,
    optimizer_d: optim.Optimizer,
    awl: AdaptiveWeightedLoss,
    best_iou: float,
):
    torch.save(
        {
            "epoch":        epoch,
            "model":        model.state_dict(),
            "discriminator": discriminator.state_dict(),
            "optimizer_g":  optimizer_g.state_dict(),
            "optimizer_d":  optimizer_d.state_dict(),
            "awl":          awl.state_dict(),
            "best_iou":     best_iou,
        },
        path,
    )


def load_checkpoint(
    path: str,
    model: nn.Module,
    discriminator: nn.Module,
    optimizer_g: optim.Optimizer,
    optimizer_d: optim.Optimizer,
    awl: AdaptiveWeightedLoss,
    device: torch.device,
) -> Dict:
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    discriminator.load_state_dict(ckpt["discriminator"])
    optimizer_g.load_state_dict(ckpt["optimizer_g"])
    optimizer_d.load_state_dict(ckpt["optimizer_d"])
    awl.load_state_dict(ckpt["awl"])
    return ckpt


# ── Discriminator (GAN) step ───────────────────────────────────────────────────

def discriminator_step(
    discriminator: nn.Module,
    optimizer_d: optim.Optimizer,
    sr_image: torch.Tensor,
    real_image: torch.Tensor,
) -> float:
    """LSGAN discriminator update: minimise (D(real)-1)² + D(fake)²."""
    optimizer_d.zero_grad()
    real_pred = discriminator(real_image)
    fake_pred = discriminator(sr_image.detach())
    loss_d = 0.5 * (
        nn.functional.mse_loss(real_pred, torch.ones_like(real_pred))
        + nn.functional.mse_loss(fake_pred, torch.zeros_like(fake_pred))
    )
    loss_d.backward()
    optimizer_d.step()
    return loss_d.item()


def generator_adversarial_loss(
    discriminator: nn.Module, sr_image: torch.Tensor
) -> torch.Tensor:
    """LSGAN generator term: (D(fake)-1)²."""
    fake_pred = discriminator(sr_image)
    return nn.functional.mse_loss(fake_pred, torch.ones_like(fake_pred))


# ── Training ───────────────────────────────────────────────────────────────────

def train(cfg: Dict):
    """
    Full training entry point.

    Args:
        cfg: complete config dict loaded from YAML

    # TODO (Gemini CLI): Add mixed-precision (torch.cuda.amp) support to this
    #                    training loop for 2× throughput on Ampere GPUs.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader, _ = build_dataloaders(
        processed_dir=cfg["data"]["processed_dir"],
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"]["num_workers"],
        patch_size=cfg["data"]["patch_size"],
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model         = build_model(cfg["model"]).to(device)
    discriminator = build_discriminator(cfg["model"]).to(device)
    awl           = AdaptiveWeightedLoss(n_tasks=2).to(device)

    # ── Optimisers ────────────────────────────────────────────────────────────
    optimizer_g = optim.Adam(
        list(model.parameters()) + list(awl.parameters()),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    optimizer_d = optim.Adam(
        discriminator.parameters(),
        lr=cfg["train"]["lr"],
        betas=(0.9, 0.999),
    )

    # ── Scheduler ─────────────────────────────────────────────────────────────
    sched_type = cfg["train"].get("scheduler", "cosine")
    if sched_type == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer_g,
            T_max=cfg["train"]["scheduler_T_max"],
        )
    elif sched_type == "step":
        scheduler = optim.lr_scheduler.StepLR(optimizer_g, step_size=30, gamma=0.5)
    else:
        scheduler = None

    # ── Resume ────────────────────────────────────────────────────────────────
    start_epoch = 0
    best_iou    = 0.0
    if cfg["train"].get("resume"):
        ckpt = load_checkpoint(
            cfg["train"]["resume"], model, discriminator,
            optimizer_g, optimizer_d, awl, device
        )
        start_epoch = ckpt["epoch"] + 1
        best_iou    = ckpt.get("best_iou", 0.0)
        logger.info(f"Resumed from epoch {start_epoch}")

    # ── Logging ───────────────────────────────────────────────────────────────
    os.makedirs(cfg["train"]["checkpoint_dir"], exist_ok=True)
    writer = SummaryWriter(log_dir=cfg["train"]["log_dir"])

    sr_pretrain_epochs = cfg["train"].get("sr_pretrain_epochs", 0)
    total_epochs       = cfg["train"]["epochs"]
    loss_cfg           = cfg["loss"]
    grad_clip          = cfg["train"].get("grad_clip", 1.0)
    log_every          = cfg["train"].get("log_every", 20)
    save_every         = cfg["train"].get("save_every", 5)

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, total_epochs):
        model.train()
        discriminator.train()

        is_sr_pretrain = epoch < sr_pretrain_epochs
        if is_sr_pretrain:
            model.freeze_sr()   # keep multitask frozen, train SR
            model.sr_generator.requires_grad_(True)
            model.multitask.requires_grad_(False)
        else:
            if cfg["train"].get("freeze_sr_after_pretrain", False):
                model.freeze_sr()
            model.multitask.requires_grad_(True)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{total_epochs}")
        epoch_loss = 0.0
        epoch_iou  = 0.0

        for step, batch in enumerate(pbar):
            images       = batch["image"].to(device)        # (B, 3, H, W)
            gt_interior  = batch["interior"].to(device)     # (B, 1, H, W)
            gt_edge      = batch["edge"].to(device)          # (B, 1, H, W)
            gt_ff        = batch["frame_field"].to(device)  # (B, 4, H, W)

            # Forward
            out        = model(images)
            sr_image   = out["sr_image"]
            seg_logits = out["seg"]          # (B, 2, H_sr, W_sr)
            ff_pred    = out["frame_field"]  # (B, 4, H_sr, W_sr)
            seg_probs  = torch.sigmoid(seg_logits)

            # ── GT resize to SR resolution ────────────────────────────────
            scale = model.scale
            if scale != 1:
                gt_interior_sr = torch.nn.functional.interpolate(
                    gt_interior, scale_factor=scale, mode="nearest"
                )
                gt_edge_sr = torch.nn.functional.interpolate(
                    gt_edge, scale_factor=scale, mode="nearest"
                )
                gt_ff_sr = torch.nn.functional.interpolate(
                    gt_ff, scale_factor=scale, mode="bilinear", align_corners=False
                )
                images_sr = torch.nn.functional.interpolate(
                    images, scale_factor=scale, mode="bilinear", align_corners=False
                )
            else:
                gt_interior_sr = gt_interior
                gt_edge_sr     = gt_edge
                gt_ff_sr       = gt_ff
                images_sr      = images

            # ── SR pre-training stage ─────────────────────────────────────
            if is_sr_pretrain:
                # Discriminator step
                loss_d = discriminator_step(discriminator, optimizer_d, sr_image, images_sr)

                # Generator: L1 + GAN
                optimizer_g.zero_grad()
                l_l1  = torch.nn.functional.l1_loss(sr_image, images_sr)
                l_gan = generator_adversarial_loss(discriminator, sr_image)
                loss_g = l_l1 + 0.1 * l_gan
                loss_g.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer_g.step()

                pbar.set_postfix(l1=f"{l_l1.item():.4f}", d=f"{loss_d:.4f}")
                epoch_loss += loss_g.item()
                continue

            # ── Full multitask training stage ─────────────────────────────
            # Discriminator step
            loss_d = discriminator_step(discriminator, optimizer_d, sr_image, images_sr)

            # Generator + multitask step
            optimizer_g.zero_grad()

            l_seg = loss_segmentation(
                seg_logits, gt_interior_sr, gt_edge_sr,
                edge_weight=loss_cfg.get("edge_loss_weight", 3.0),
            )
            l_ff = loss_frame_field(
                ff_pred, seg_probs, gt_ff_sr,
                gt_interior_sr, gt_edge_sr, loss_cfg,
            )

            if loss_cfg.get("adaptive_weights", True):
                total_loss, weights = awl(l_seg, l_ff)
            else:
                total_loss = (
                    loss_cfg.get("lambda_seg",   1.0) * l_seg
                    + loss_cfg.get("lambda_frame", 1.0) * l_ff
                )

            # Optional GAN term for SR
            l_gan = generator_adversarial_loss(discriminator, sr_image)
            total_loss = total_loss + 0.05 * l_gan

            total_loss.backward()
            nn.utils.clip_grad_norm_(list(model.parameters()) + list(awl.parameters()), grad_clip)
            optimizer_g.step()

            iou = compute_iou(seg_logits[:, :1], gt_interior_sr)
            epoch_loss += total_loss.item()
            epoch_iou  += iou

            if (step + 1) % log_every == 0:
                global_step = epoch * len(train_loader) + step
                writer.add_scalar("train/loss_total", total_loss.item(), global_step)
                writer.add_scalar("train/loss_seg",   l_seg.item(),        global_step)
                writer.add_scalar("train/loss_ff",    l_ff.item(),         global_step)
                writer.add_scalar("train/iou",        iou,                 global_step)

            pbar.set_postfix(
                loss=f"{total_loss.item():.4f}",
                iou=f"{iou:.4f}",
                l_seg=f"{l_seg.item():.4f}",
                l_ff=f"{l_ff.item():.4f}",
            )

        if scheduler is not None:
            scheduler.step()

        # ── Validation ────────────────────────────────────────────────────
        if not is_sr_pretrain:
            val_iou = _validate(model, val_loader, device, scale)
            writer.add_scalar("val/iou", val_iou, epoch)
            logger.info(f"[Epoch {epoch+1}] val_iou={val_iou:.4f}")

            if val_iou > best_iou:
                best_iou = val_iou
                save_checkpoint(
                    os.path.join(cfg["train"]["checkpoint_dir"], "best.pth"),
                    epoch, model, discriminator, optimizer_g, optimizer_d, awl, best_iou,
                )

        if (epoch + 1) % save_every == 0:
            save_checkpoint(
                os.path.join(cfg["train"]["checkpoint_dir"], f"epoch_{epoch+1:04d}.pth"),
                epoch, model, discriminator, optimizer_g, optimizer_d, awl, best_iou,
            )

    writer.close()
    logger.info(f"Training complete. Best IoU: {best_iou:.4f}")


@torch.no_grad()
def _validate(model: nn.Module, loader, device: torch.device, scale: int) -> float:
    model.eval()
    total_iou, n = 0.0, 0
    for batch in loader:
        images      = batch["image"].to(device)
        gt_interior = batch["interior"].to(device)
        out         = model(images)
        if scale != 1:
            gt_interior = torch.nn.functional.interpolate(
                gt_interior, scale_factor=scale, mode="nearest"
            )
        iou = compute_iou(out["seg"][:, :1], gt_interior)
        total_iou += iou
        n += 1
    model.train()
    return total_iou / max(n, 1)
