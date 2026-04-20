#!/usr/bin/env python3
"""
Building Footprint Extraction — CLI Entry Point

Usage examples:

  # 1. Preprocess raw data (tile + rasterise + compute frame field GT)
  python main.py preprocess \\
      --image-dir data/raw/images \\
      --label-dir data/raw/labels \\
      --output-dir data/processed \\
      --patch-size 256 --overlap 64

  # 2. Train the model
  python main.py train --config configs/default.yaml

  # 3. Run inference on a new orthophoto
  python main.py infer \\
      --input path/to/orthophoto.tif \\
      --checkpoint checkpoints/best.pth \\
      --output outputs/buildings.geojson \\
      --config configs/default.yaml

Architecture: arXiv:2309.01656 — Super Resolution + Frame Field Learning
"""

import logging
import sys
from pathlib import Path

import click
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("building-detection")


def _load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


# ── CLI group ──────────────────────────────────────────────────────────────────

@click.group()
@click.version_option("0.1.0")
def cli():
    """Building footprint extraction from orthophotos (arXiv:2309.01656)."""


# ── preprocess ────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--image-dir",   required=True, help="Directory of .tif orthophotos.")
@click.option("--label-dir",   required=True, help="Directory of .shp/.geojson/.gpkg labels.")
@click.option("--output-dir",  required=True, help="Root directory for processed patches.")
@click.option("--patch-size",  default=256,   show_default=True, help="Patch size in pixels.")
@click.option("--overlap",     default=64,    show_default=True, help="Patch overlap in pixels.")
@click.option(
    "--building-col", default=None,
    help="Attribute column to filter building features (default: use all polygons).",
)
@click.option(
    "--split", nargs=3, type=float, default=(0.6, 0.2, 0.2),
    show_default=True, help="Train/val/test split ratios.",
)
def preprocess(image_dir, label_dir, output_dir, patch_size, overlap, building_col, split):
    """
    Tile orthophotos + rasterise labels + compute frame field GT → .npz patches.

    # TODO (Gemini CLI): Add a --workers flag to parallelise preprocessing
    #                    across multiple CPU cores using multiprocessing.Pool.
    """
    from src.data.preprocessing import preprocess_dataset

    logger.info("Starting preprocessing pipeline…")
    preprocess_dataset(
        image_dir=image_dir,
        label_dir=label_dir,
        output_dir=output_dir,
        patch_size=patch_size,
        overlap=overlap,
        building_column=building_col,
        split_ratios=tuple(split),
    )
    logger.info(f"Preprocessing complete. Patches written to: {output_dir}")


# ── train ─────────────────────────────────────────────────────────────────────

@cli.command()
@click.option(
    "--config", default="configs/default.yaml", show_default=True,
    help="Path to YAML config file.",
)
@click.option("--processed-dir", default=None, help="Override data.processed_dir in config.")
@click.option("--checkpoint-dir", default=None, help="Override train.checkpoint_dir in config.")
@click.option("--epochs",  default=None, type=int, help="Override train.epochs in config.")
@click.option("--batch-size", default=None, type=int, help="Override train.batch_size.")
@click.option(
    "--device", default=None,
    help="Force device: 'cuda', 'cpu', or 'cuda:N'. Defaults to auto-detect.",
)
def train(config, processed_dir, checkpoint_dir, epochs, batch_size, device):
    """Train SR + multitask model with adaptive loss weighting."""
    cfg = _load_config(config)

    # CLI overrides
    if processed_dir:   cfg["data"]["processed_dir"]     = processed_dir
    if checkpoint_dir:  cfg["train"]["checkpoint_dir"]   = checkpoint_dir
    if epochs:          cfg["train"]["epochs"]           = epochs
    if batch_size:      cfg["train"]["batch_size"]       = batch_size

    if device:
        import torch
        torch.cuda.set_device(device)

    logger.info(f"Config loaded from: {config}")
    logger.info(f"Training for {cfg['train']['epochs']} epochs | "
                f"batch_size={cfg['train']['batch_size']}")

    from src.train import train as _train
    _train(cfg)


# ── infer ─────────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--input",      required=True, help="Input GeoTIFF orthophoto path.")
@click.option("--checkpoint", required=True, help="Model checkpoint .pth file.")
@click.option("--output",     required=True, help="Output path: .geojson or .gpkg.")
@click.option(
    "--config", default="configs/default.yaml", show_default=True,
    help="Path to YAML config file.",
)
@click.option(
    "--threshold", default=None, type=float,
    help="Override inference.confidence_threshold.",
)
@click.option(
    "--device", default=None,
    help="Force device: 'cuda', 'cpu', or 'cuda:N'. Defaults to auto-detect.",
)
def infer(input, checkpoint, output, config, threshold, device):
    """
    Run inference on a new orthophoto and export building polygons.

    The model performs:
      1. Super-resolution upsampling of the input.
      2. Multitask segmentation + frame field prediction.
      3. Frame field polygonization into clean vector footprints.
      4. Export to GeoJSON (WGS84) or GeoPackage (native CRS).

    # TODO (Gemini CLI): Add a --visualise flag that renders overlay tiles
    #                    (predicted polygons on top of the orthophoto) using
    #                    matplotlib for quick quality inspection.
    """
    cfg = _load_config(config)

    if threshold is not None:
        cfg["inference"]["confidence_threshold"] = threshold

    import torch
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(f"Running inference on {input} using device: {dev}")

    from src.inference import infer_and_export
    infer_and_export(
        tif_path=input,
        checkpoint_path=checkpoint,
        output_path=output,
        cfg=cfg,
        device=dev,
    )
    logger.info(f"Done. Output written to: {output}")


# ── info ──────────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--config", default="configs/default.yaml", show_default=True)
def info(config):
    """Print model parameter counts and architecture summary."""
    cfg = _load_config(config)
    from src.model.model import build_model

    model = build_model(cfg["model"])
    total = sum(p.numel() for p in model.parameters())
    sr_p  = sum(p.numel() for p in model.sr_generator.parameters())
    mt_p  = sum(p.numel() for p in model.multitask.parameters())

    click.echo("\n── Model Summary ─────────────────────────────────")
    click.echo(f"  SR Generator      : {sr_p:>12,} parameters")
    click.echo(f"  Multitask Module  : {mt_p:>12,} parameters")
    click.echo(f"  Total             : {total:>12,} parameters")
    click.echo(f"  SR scale          : ×{cfg['model']['sr']['scale']}")
    click.echo(f"  Input patch size  : {cfg['data']['patch_size']} px")
    click.echo(f"  SR output size    : {cfg['data']['patch_size'] * cfg['model']['sr']['scale']} px")
    click.echo("──────────────────────────────────────────────────\n")


if __name__ == "__main__":
    cli()
