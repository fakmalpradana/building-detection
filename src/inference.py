"""
Sliding-window inference on large GeoTIFF orthophotos.

Pipeline:
  1. Read the input .tif; preserve its CRS and affine transform.
  2. Generate patch windows (same patch_size / overlap as training).
  3. For each window batch:
     a. Extract and normalise the RGB patch.
     b. Run the model (SR + multitask).
     c. Accumulate interior probability and frame field maps with
        Gaussian-weighted overlap blending to avoid seam artefacts.
  4. After all patches: run polygonization on the merged outputs.
  5. Georeference the pixel-space polygons with the raster affine transform.
  6. Export to GeoJSON or GeoPackage.

# TODO (Gemini CLI): Optimise the sliding-window accumulation loop — replace
#                    the Python-level patch loop with a batched DataLoader
#                    that pre-loads windows in parallel worker threads and
#                    streams them to GPU for a substantial throughput gain.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import rasterio
import rasterio.transform
import torch
import torch.nn as nn
import geopandas as gpd
from shapely.geometry import mapping
from tqdm import tqdm

from .data.preprocessing import generate_patch_windows
from .model.model import build_model
from .polygonization import polygonize, georeference_polygons

logger = logging.getLogger(__name__)

# ImageNet stats (must match dataset.py)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ── Gaussian blend weight ──────────────────────────────────────────────────────

def _gaussian_weight(size: int, sigma_fraction: float = 0.35) -> np.ndarray:
    """
    2-D Gaussian weight map for overlap blending.

    Central pixels receive full weight; edge pixels are smoothly downweighted
    to reduce tile boundary artefacts.

    # TODO (Gemini CLI): Vectorise this to support non-square patches.
    """
    sigma = size * sigma_fraction
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel.astype(np.float32)


# ── Image preprocessing ────────────────────────────────────────────────────────

def _preprocess_patch(patch_hwc: np.ndarray) -> torch.Tensor:
    """uint8 (H, W, 3) → normalised (1, 3, H, W) float32 tensor."""
    img = patch_hwc.astype(np.float32) / 255.0
    img = (img - _MEAN) / _STD
    return torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)


def _read_patch(ds: rasterio.DatasetReader, row_off: int, col_off: int, size: int) -> np.ndarray:
    """Read an RGB patch; zero-pad if it extends beyond the image boundary."""
    H, W = ds.height, ds.width
    read_h = min(size, H - row_off)
    read_w = min(size, W - col_off)

    patch = np.zeros((size, size, 3), dtype=np.uint8)
    bands = min(ds.count, 3)
    raw = np.stack(
        [ds.read(i + 1, window=rasterio.windows.Window(col_off, row_off, read_w, read_h))
         for i in range(bands)],
        axis=-1,
    )
    if raw.dtype != np.uint8:
        raw = ((raw - raw.min()) / (raw.max() - raw.min() + 1e-8) * 255).astype(np.uint8)
    if bands < 3:
        raw = np.repeat(raw, 3, axis=-1)[:, :, :3]

    patch[:read_h, :read_w] = raw
    return patch


# ── Core inference ─────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(
    model: nn.Module,
    tif_path: str,
    cfg: dict,
    device: torch.device,
) -> dict:
    """
    Run sliding-window inference and return merged probability maps.

    Returns:
        dict with:
            "interior_prob"  : (H_sr, W_sr) float32 — merged interior probs
            "frame_field"    : (H_sr, W_sr, 4) float32 — merged frame field
            "transform"      : rasterio affine at SR resolution
            "crs"            : source raster CRS
    """
    model.eval()
    patch_size = cfg["inference"]["patch_size"]
    overlap    = cfg["inference"]["overlap"]
    scale      = cfg["model"]["sr"]["scale"]
    batch_size = cfg["inference"].get("batch_size", 8)

    ds = rasterio.open(tif_path)
    H, W = ds.height, ds.width
    H_sr, W_sr = H * scale, W * scale

    # Accumulation buffers
    interior_acc  = np.zeros((H_sr, W_sr), dtype=np.float64)
    ff_acc        = np.zeros((H_sr, W_sr, 4), dtype=np.float64)
    weight_acc    = np.zeros((H_sr, W_sr), dtype=np.float64)
    blend_w       = _gaussian_weight(patch_size * scale)

    windows = generate_patch_windows(H, W, patch_size, overlap)
    logger.info(f"Running inference on {Path(tif_path).name}: {len(windows)} patches.")

    # Batch processing
    for batch_start in tqdm(range(0, len(windows), batch_size), desc="Inferring"):
        batch_windows = windows[batch_start : batch_start + batch_size]
        patches = []
        for row_off, col_off in batch_windows:
            patch_hwc = _read_patch(ds, row_off, col_off, patch_size)
            patches.append(_preprocess_patch(patch_hwc))

        batch_tensor = torch.cat(patches, dim=0).to(device)  # (B, 3, H, W)
        out = model(batch_tensor)

        seg_probs   = torch.sigmoid(out["seg"]).cpu().numpy()      # (B, 2, H_sr, W_sr)
        ff_preds    = out["frame_field"].cpu().numpy()             # (B, 4, H_sr, W_sr)

        for idx, (row_off, col_off) in enumerate(batch_windows):
            # SR coordinates
            r_sr = row_off * scale
            c_sr = col_off * scale
            ps_sr = patch_size * scale

            # Clip to image bounds
            r_end = min(r_sr + ps_sr, H_sr)
            c_end = min(c_sr + ps_sr, W_sr)
            bh = r_end - r_sr
            bw = c_end - c_sr

            interior_acc[r_sr:r_end, c_sr:c_end] += (
                seg_probs[idx, 0, :bh, :bw] * blend_w[:bh, :bw]
            )
            ff_acc[r_sr:r_end, c_sr:c_end] += (
                ff_preds[idx, :, :bh, :bw].transpose(1, 2, 0) * blend_w[:bh, :bw, None]
            )
            weight_acc[r_sr:r_end, c_sr:c_end] += blend_w[:bh, :bw]

    ds.close()

    # Normalise by accumulated weights
    valid = weight_acc > 0
    interior_acc[valid] /= weight_acc[valid]
    ff_acc[valid] /= weight_acc[valid, None]

    # Scale the affine transform for SR resolution
    sr_transform = rasterio.transform.Affine(
        ds.transform.a / scale, ds.transform.b, ds.transform.c,
        ds.transform.d, ds.transform.e / scale, ds.transform.f,
    )

    return {
        "interior_prob": interior_acc.astype(np.float32),
        "frame_field":   ff_acc.astype(np.float32),
        "transform":     sr_transform,
        "crs":           ds.crs,
    }


# ── Full inference + export pipeline ──────────────────────────────────────────

def infer_and_export(
    tif_path: str,
    checkpoint_path: str,
    output_path: str,
    cfg: dict,
    device: Optional[torch.device] = None,
):
    """
    Full inference pipeline: load model → run → polygonize → export.

    Args:
        tif_path:         path to the input GeoTIFF orthophoto
        checkpoint_path:  path to model checkpoint (.pth)
        output_path:      output file path (.geojson or .gpkg)
        cfg:              full config dict
        device:           torch device (defaults to CUDA if available)

    Exports:
        GeoJSON or GeoPackage with building footprint polygons in the
        original raster CRS.

    # TODO (Gemini CLI): Add support for multi-GPU inference using
    #                    torch.nn.DataParallel to parallelise the batch loop.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build and load model
    model = build_model(cfg["model"]).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    logger.info(f"Loaded checkpoint from {checkpoint_path}")

    # Run inference
    results       = run_inference(model, tif_path, cfg, device)
    interior_prob = results["interior_prob"]
    frame_field   = results["frame_field"]
    transform     = results["transform"]
    crs           = results["crs"]

    # Polygonization
    poly_cfg = cfg.get("polygonization", {})
    logger.info("Polygonizing predictions…")
    polygons = polygonize(
        interior_prob,
        frame_field,
        confidence_threshold=cfg["inference"].get("confidence_threshold", 0.5),
        align_iterations=poly_cfg.get("align_iterations", 5),
        align_step_size=poly_cfg.get("align_step_size", 0.1),
        simplify_tolerance=poly_cfg.get("simplify_tolerance", 1.5),
        min_area=poly_cfg.get("min_area", 20),
        min_points=poly_cfg.get("min_points", 4),
    )

    if not polygons:
        logger.warning("No polygons extracted. Check confidence_threshold.")
        return

    # Georeference
    geo_polys = georeference_polygons(polygons, transform)

    # Build GeoDataFrame
    gdf = gpd.GeoDataFrame(
        {"geometry": geo_polys, "building_id": list(range(len(geo_polys)))},
        crs=crs,
    )
    # Convert to WGS84 for standard GeoJSON interoperability
    gdf_wgs84 = gdf.to_crs(epsg=4326)

    out_path = Path(output_path)
    os.makedirs(out_path.parent, exist_ok=True)

    fmt = out_path.suffix.lower()
    if fmt == ".geojson":
        gdf_wgs84.to_file(str(out_path), driver="GeoJSON")
    elif fmt == ".gpkg":
        gdf.to_file(str(out_path), driver="GPKG", layer="buildings")
    else:
        raise ValueError(f"Unsupported output format: {fmt}. Use .geojson or .gpkg")

    logger.info(f"Exported {len(gdf)} building polygons to {out_path}")
