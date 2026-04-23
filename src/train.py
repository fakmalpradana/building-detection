"""
Training loop for building footprint extraction.

Supports two modes controlled by `model.use_sr` in the config:

  use_sr=False (default, recommended):
      Single-stage training — the full model (U-Net multitask) is trained
      end-to-end with segmentation + frame field losses balanced by
      AdaptiveWeightedLoss.  No GAN discriminator is used.

  use_sr=True:
      Two-stage strategy:
        Stage 1 (sr_pretrain_epochs > 0): train only the SR generator with
            L1 + adversarial (LSGAN) loss.
        Stage 2: optionally freeze SR, train the full model jointly.

TrainingMonitor handles both environments:
  - In Jupyter/Colab: live matplotlib loss curves updated each epoch via
    IPython.display.clear_output.
  - In a terminal: prints a clean ASCII epoch summary table.

Usage (via main.ipynb or main.py CLI):
    from src.train import train
    train(cfg)          # cfg is a full config dict
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from .data.dataset import build_dataloaders
from .model.model import build_model, build_discriminator
from .model.losses import (
    AdaptiveWeightedLoss,
    loss_segmentation,
    loss_frame_field,
)

logger = logging.getLogger(__name__)

# ── Notebook detection ─────────────────────────────────────────────────────────
try:
    from IPython import get_ipython as _get_ipy
    from IPython.display import display as _ipy_display, clear_output as _ipy_clear
    import matplotlib
    matplotlib.use("module://matplotlib_inline.backend_inline")
    import matplotlib.pyplot as plt
    _ip = _get_ipy()
    _IN_NOTEBOOK = _ip is not None and "IPKernelApp" in _ip.config
except Exception:
    _IN_NOTEBOOK = False


# ── Training Monitor ───────────────────────────────────────────────────────────

class TrainingMonitor:
    """
    Tracks and displays training metrics epoch-by-epoch.

    In Jupyter/Colab: renders an updating matplotlib figure (two subplots —
    loss curves and validation IoU) using IPython.display.clear_output.

    In terminal: prints a clean ASCII summary table per epoch.

    # TODO (Gemini CLI): Extend this monitor to export the loss history to a
    #                    CSV file and auto-save a high-DPI PNG of the final
    #                    training curve to the checkpoint directory.
    """

    def __init__(self, log_dir: str = "runs"):
        self.history: Dict[str, List] = {
            "epoch":      [],
            "train_loss": [],
            "seg_loss":   [],
            "ff_loss":    [],
            "val_iou":    [],
        }
        self.log_dir  = log_dir
        self._fig     = None
        self._axes    = None
        os.makedirs(log_dir, exist_ok=True)

        # Try TensorBoard (non-blocking — optional)
        try:
            from torch.utils.tensorboard import SummaryWriter
            self._writer = SummaryWriter(log_dir=log_dir)
        except Exception:
            self._writer = None

    def update(
        self,
        epoch: int,
        train_loss: float,
        seg_loss: float,
        ff_loss: float,
        val_iou: float,
    ):
        self.history["epoch"].append(epoch)
        self.history["train_loss"].append(train_loss)
        self.history["seg_loss"].append(seg_loss)
        self.history["ff_loss"].append(ff_loss)
        self.history["val_iou"].append(val_iou)

        if self._writer:
            self._writer.add_scalar("train/loss_total", train_loss, epoch)
            self._writer.add_scalar("train/loss_seg",   seg_loss,   epoch)
            self._writer.add_scalar("train/loss_ff",    ff_loss,    epoch)
            self._writer.add_scalar("val/iou",          val_iou,    epoch)

        if _IN_NOTEBOOK:
            self._plot_notebook()
        else:
            self._print_terminal(epoch, train_loss, seg_loss, ff_loss, val_iou)

    def _print_terminal(self, epoch, train_loss, seg_loss, ff_loss, val_iou):
        border = "─" * 70
        print(f"\n{border}")
        print(
            f"  Epoch {epoch:>4d}"
            f"  │  Total: {train_loss:>8.4f}"
            f"  │  Seg: {seg_loss:>8.4f}"
            f"  │  FF: {ff_loss:>8.4f}"
            f"  │  Val IoU: {val_iou:>6.4f}"
        )
        print(border)

    def _plot_notebook(self):
        """Redraw training curves in-place inside the Colab cell output."""
        if self._fig is None:
            self._fig, self._axes = plt.subplots(
                1, 2, figsize=(14, 4), facecolor="#0d1117"
            )
            self._fig.suptitle(
                "Training Progress", fontsize=14, fontweight="bold", color="white"
            )
            for ax in self._axes:
                ax.set_facecolor("#161b22")
                for spine in ax.spines.values():
                    spine.set_color("#30363d")
                ax.tick_params(colors="#8b949e")
                ax.yaxis.label.set_color("#8b949e")
                ax.xaxis.label.set_color("#8b949e")
                ax.title.set_color("white")

        _ipy_clear(wait=True)

        epochs = self.history["epoch"]
        ax1, ax2 = self._axes
        ax1.clear()
        ax2.clear()

        # Style re-apply after clear
        for ax in self._axes:
            ax.set_facecolor("#161b22")
            for spine in ax.spines.values():
                spine.set_color("#30363d")
            ax.tick_params(colors="#8b949e")

        # Loss curves
        ax1.plot(epochs, self.history["train_loss"], "o-",
                 color="#58a6ff", label="Total Loss", markersize=3, linewidth=1.5)
        ax1.plot(epochs, self.history["seg_loss"], "--",
                 color="#f85149", label="Seg Loss",   markersize=3, linewidth=1.2)
        ax1.plot(epochs, self.history["ff_loss"], "--",
                 color="#3fb950", label="FF Loss",    markersize=3, linewidth=1.2)
        ax1.set_xlabel("Epoch", color="#8b949e")
        ax1.set_ylabel("Loss",  color="#8b949e")
        ax1.set_title("Training Losses", color="white", fontsize=12)
        ax1.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="#c9d1d9")
        ax1.grid(alpha=0.15, color="#30363d")

        # Validation IoU
        ax2.plot(epochs, self.history["val_iou"], "o-",
                 color="#d2a8ff", label="Val IoU", markersize=3, linewidth=1.5)
        ax2.set_xlabel("Epoch",     color="#8b949e")
        ax2.set_ylabel("IoU Score", color="#8b949e")
        ax2.set_title("Validation IoU", color="white", fontsize=12)
        ax2.set_ylim(0, 1)
        ax2.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="#c9d1d9")
        ax2.grid(alpha=0.15, color="#30363d")

        self._fig.tight_layout()
        _ipy_display(self._fig)

    def close(self):
        if self._writer:
            self._writer.close()

    def save_csv(self, path: str):
        import csv
        keys = list(self.history.keys())
        rows = list(zip(*[self.history[k] for k in keys]))
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(keys)
            writer.writerows(rows)


# ── Metric helpers ─────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_iou(pred_logits: torch.Tensor, gt: torch.Tensor, threshold: float = 0.5) -> float:
    pred  = (torch.sigmoid(pred_logits) > threshold).float()
    inter = (pred * gt).sum()
    union = pred.sum() + gt.sum() - inter
    return (inter / (union + 1e-8)).item()


# ── Checkpointing ──────────────────────────────────────────────────────────────

def save_checkpoint(path: str, epoch: int, model, discriminator, optimizer_g,
                    optimizer_d, awl, best_iou: float):
    torch.save({
        "epoch":         epoch,
        "model":         model.state_dict(),
        "discriminator": discriminator.state_dict() if discriminator else None,
        "optimizer_g":   optimizer_g.state_dict(),
        "optimizer_d":   optimizer_d.state_dict() if optimizer_d else None,
        "awl":           awl.state_dict(),
        "best_iou":      best_iou,
    }, path)


def load_checkpoint(path: str, model, discriminator, optimizer_g,
                    optimizer_d, awl, device) -> Dict:
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    if discriminator and ckpt.get("discriminator"):
        discriminator.load_state_dict(ckpt["discriminator"])
    optimizer_g.load_state_dict(ckpt["optimizer_g"])
    if optimizer_d and ckpt.get("optimizer_d"):
        optimizer_d.load_state_dict(ckpt["optimizer_d"])
    awl.load_state_dict(ckpt["awl"])
    return ckpt


# ── GAN helpers (SR mode only) ─────────────────────────────────────────────────

def _discriminator_step(discriminator, optimizer_d, sr_image, real_image) -> float:
    optimizer_d.zero_grad()
    loss_d = 0.5 * (
        nn.functional.mse_loss(discriminator(real_image), torch.ones_like(discriminator(real_image)))
        + nn.functional.mse_loss(discriminator(sr_image.detach()), torch.zeros_like(discriminator(sr_image.detach())))
    )
    loss_d.backward()
    optimizer_d.step()
    return loss_d.item()


def _generator_adv_loss(discriminator, sr_image) -> torch.Tensor:
    fake_pred = discriminator(sr_image)
    return nn.functional.mse_loss(fake_pred, torch.ones_like(fake_pred))


# ── Main training function ─────────────────────────────────────────────────────

def train(cfg: Dict):
    """
    Full training entry point.

    Args:
        cfg: complete config dict (loaded from YAML or built in notebook).

    # TODO (Gemini CLI): Add torch.cuda.amp (mixed-precision) GradScaler to
    #                    this loop for ~2× throughput on A100/V100 GPUs.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")
    if _IN_NOTEBOOK:
        print(f"🖥️  Device: {device}  |  CUDA: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   GPU: {torch.cuda.get_device_name(0)}")

    use_sr = cfg["model"].get("use_sr", False)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader, _ = build_dataloaders(
        processed_dir=cfg["data"]["processed_dir"],
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"]["num_workers"],
        patch_size=cfg["data"]["patch_size"],
        cache=cfg["data"].get("cache", False),
    )
    if _IN_NOTEBOOK:
        print(f"📦 Dataset: {len(train_loader.dataset)} train  |  {len(val_loader.dataset)} val")

    # ── Model ─────────────────────────────────────────────────────────────────
    model         = build_model(cfg["model"]).to(device)
    discriminator = build_discriminator(cfg["model"])
    if discriminator:
        discriminator = discriminator.to(device)
    awl = AdaptiveWeightedLoss(n_tasks=2).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    if _IN_NOTEBOOK:
        mode_str = "SR + Multitask" if use_sr else "Multitask only (SR disabled)"
        print(f"🧠 Model: {mode_str}  |  {total_params:,} parameters")

    # ── Optimisers ────────────────────────────────────────────────────────────
    optimizer_g = optim.Adam(
        list(model.parameters()) + list(awl.parameters()),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    optimizer_d = (
        optim.Adam(discriminator.parameters(), lr=cfg["train"]["lr"])
        if discriminator else None
    )

    # ── Scheduler ─────────────────────────────────────────────────────────────
    sched_type = cfg["train"].get("scheduler", "cosine")
    if sched_type == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer_g, T_max=cfg["train"].get("scheduler_T_max", cfg["train"]["epochs"])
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
            optimizer_g, optimizer_d, awl, device,
        )
        start_epoch = ckpt["epoch"] + 1
        best_iou    = ckpt.get("best_iou", 0.0)
        if _IN_NOTEBOOK:
            print(f"⏩ Resumed from epoch {start_epoch}  (best IoU so far: {best_iou:.4f})")

    # ── Setup monitoring + checkpointing ──────────────────────────────────────
    os.makedirs(cfg["train"]["checkpoint_dir"], exist_ok=True)
    monitor     = TrainingMonitor(log_dir=cfg["train"].get("log_dir", "runs"))
    loss_cfg    = cfg["loss"]
    grad_clip   = cfg["train"].get("grad_clip", 1.0)
    log_every   = cfg["train"].get("log_every", 20)
    save_every  = cfg["train"].get("save_every", 5)
    sr_pretrain = cfg["train"].get("sr_pretrain_epochs", 0) if use_sr else 0
    total_epochs = cfg["train"]["epochs"]

    if _IN_NOTEBOOK:
        print(f"\n🚀 Starting training for {total_epochs} epochs...\n")

    # Initialize AMP GradScaler for massive speedup on modern GPUs
    scaler = torch.amp.GradScaler('cuda')

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, total_epochs):
        model.train()

        is_sr_pretrain = use_sr and (epoch < sr_pretrain)
        if is_sr_pretrain:
            model.sr_generator.requires_grad_(True)
            model.multitask.requires_grad_(False)
        else:
            if use_sr and cfg["train"].get("freeze_sr_after_pretrain", False):
                model.freeze_sr()
            model.multitask.requires_grad_(True)

        # Per-epoch accumulators
        sum_total_loss = 0.0
        sum_seg_loss   = 0.0
        sum_ff_loss    = 0.0
        sum_iou        = 0.0
        n_steps        = 0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1:>4d}/{total_epochs}",
            leave=True,
            ncols=100,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
        )

        for step, batch in enumerate(pbar):
            images      = batch["image"].to(device)
            gt_interior = batch["interior"].to(device)
            gt_edge     = batch["edge"].to(device)
            gt_ff       = batch["frame_field"].to(device)

            # ── Forward ───────────────────────────────────────────────────
            with torch.amp.autocast('cuda'):
                out        = model(images)
                sr_image   = out["sr_image"]
                seg_logits = out["seg"]
                ff_pred    = out["frame_field"]
                seg_probs  = torch.sigmoid(seg_logits)

                # ── Resize GT to SR output resolution (no-op if scale=1) ──────
                scale = model.scale
                if scale != 1:
                    gt_int_sr  = nn.functional.interpolate(gt_interior, scale_factor=scale, mode="nearest")
                    gt_edge_sr = nn.functional.interpolate(gt_edge,     scale_factor=scale, mode="nearest")
                    gt_ff_sr   = nn.functional.interpolate(gt_ff,       scale_factor=scale, mode="bilinear", align_corners=False)
                    images_sr  = nn.functional.interpolate(images,      scale_factor=scale, mode="bilinear", align_corners=False)
                else:
                    gt_int_sr, gt_edge_sr, gt_ff_sr, images_sr = gt_interior, gt_edge, gt_ff, images

            # ── SR pre-train stage (GAN only) ─────────────────────────────
            if is_sr_pretrain:
                if discriminator and optimizer_d:
                    _discriminator_step(discriminator, optimizer_d, sr_image, images_sr)

                optimizer_g.zero_grad()
                
                with torch.amp.autocast('cuda'):
                    l_l1  = nn.functional.l1_loss(sr_image, images_sr)
                    l_gan = _generator_adv_loss(discriminator, sr_image) if discriminator else torch.tensor(0.0, device=device)
                    loss_g = l_l1 + 0.1 * l_gan
                
                scaler.scale(loss_g).backward()
                scaler.unscale_(optimizer_g)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer_g)
                scaler.update()

                pbar.set_postfix(l1=f"{l_l1.item():.4f}")
                sum_total_loss += loss_g.item()
                n_steps += 1
                continue

            # ── Full multitask step ────────────────────────────────────────
            if discriminator and optimizer_d and use_sr:
                _discriminator_step(discriminator, optimizer_d, sr_image, images_sr)

            optimizer_g.zero_grad()

            with torch.amp.autocast('cuda'):
                l_seg = loss_segmentation(
                    seg_logits, gt_int_sr, gt_edge_sr,
                    edge_weight=loss_cfg.get("edge_loss_weight", 3.0),
                )
                l_ff = loss_frame_field(
                    ff_pred, seg_probs, gt_ff_sr, gt_int_sr, gt_edge_sr, loss_cfg,
                )

                if loss_cfg.get("adaptive_weights", True):
                    total_loss, weights = awl(l_seg, l_ff)
                else:
                    total_loss = (
                        loss_cfg.get("lambda_seg", 1.0) * l_seg
                        + loss_cfg.get("lambda_frame", 1.0) * l_ff
                    )

                if discriminator and use_sr:
                    total_loss = total_loss + 0.05 * _generator_adv_loss(discriminator, sr_image)

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer_g)
            nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(awl.parameters()), grad_clip
            )
            scaler.step(optimizer_g)
            scaler.update()

            iou = compute_iou(seg_logits[:, :1], gt_int_sr)
            sum_total_loss += total_loss.item()
            sum_seg_loss   += l_seg.item()
            sum_ff_loss    += l_ff.item()
            sum_iou        += iou
            n_steps        += 1

            pbar.set_postfix(
                loss=f"{total_loss.item():.4f}",
                seg=f"{l_seg.item():.4f}",
                ff=f"{l_ff.item():.4f}",
                iou=f"{iou:.4f}",
            )

        # ── End of epoch ──────────────────────────────────────────────────
        if scheduler:
            scheduler.step()

        mean_total = sum_total_loss / max(n_steps, 1)
        mean_seg   = sum_seg_loss   / max(n_steps, 1)
        mean_ff    = sum_ff_loss    / max(n_steps, 1)

        if not is_sr_pretrain:
            val_iou = _validate(model, val_loader, device, model.scale)
        else:
            val_iou = 0.0

        monitor.update(epoch + 1, mean_total, mean_seg, mean_ff, val_iou)

        if not is_sr_pretrain:
            if val_iou > best_iou:
                best_iou = val_iou
                save_checkpoint(
                    os.path.join(cfg["train"]["checkpoint_dir"], "best.pth"),
                    epoch, model, discriminator, optimizer_g, optimizer_d, awl, best_iou,
                )
                if _IN_NOTEBOOK:
                    print(f"  💾 New best checkpoint saved  (IoU={best_iou:.4f})")

        if (epoch + 1) % save_every == 0:
            save_checkpoint(
                os.path.join(cfg["train"]["checkpoint_dir"], f"epoch_{epoch+1:04d}.pth"),
                epoch, model, discriminator, optimizer_g, optimizer_d, awl, best_iou,
            )

    # ── Final save ────────────────────────────────────────────────────────────
    monitor.save_csv(os.path.join(cfg["train"]["checkpoint_dir"], "training_history.csv"))
    monitor.close()
    if _IN_NOTEBOOK:
        print(f"\n✅ Training complete!  Best Val IoU: {best_iou:.4f}")
        print(f"   Best checkpoint: {cfg['train']['checkpoint_dir']}/best.pth")
    else:
        logger.info(f"Training complete. Best Val IoU: {best_iou:.4f}")


@torch.no_grad()
def _validate(model: nn.Module, loader, device: torch.device, scale: int) -> float:
    model.eval()
    total_iou, n = 0.0, 0
    for batch in loader:
        images      = batch["image"].to(device)
        gt_interior = batch["interior"].to(device)
        out         = model(images)
        if scale != 1:
            gt_interior = nn.functional.interpolate(gt_interior, scale_factor=scale, mode="nearest")
        iou = compute_iou(out["seg"][:, :1], gt_interior)
        total_iou += iou
        n += 1
    model.train()
    return total_iou / max(n, 1)
