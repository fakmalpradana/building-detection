"""
Geospatial preprocessing pipeline.

Steps performed for each raw orthophoto + vector label pair:

  1. Read the .tif with rasterio, extract RGB bands.
  2. Tile the image into overlapping patches (default 256 × 256).
  3. For each patch:
     a. Rasterize vector polygons → binary interior mask.
     b. Derive binary edge mask via morphological erosion.
     c. Compute frame field ground truth from polygon tangent directions.
  4. Write each patch + masks as a compressed .npz file for fast Dataset loading.

Frame field GT encoding:
    At each pixel the frame is encoded as (k0, k1) ∈ ℂ² stored as 4 floats
    [Re(k0), Im(k0), Re(k1), Im(k1)].

    For boundary pixels with tangent angle θ:
        k0 = -exp(4iθ)  →  [-cos(4θ), -sin(4θ)]
        k1 = 0          →  [0, 0]

    The tangent is derived from the distance-transform gradient of the
    interior mask: normal = ∇(EDT), tangent = normal rotated 90°.

    # TODO (Gemini CLI): Optimise the frame field GT computation — the
    #                    per-patch distance transform + gradient loop is the
    #                    bottleneck; consider batching over patches with
    #                    scipy.ndimage in parallel workers.
"""

import os
import math
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import rasterio
import rasterio.features
import rasterio.transform
import geopandas as gpd
import shapely.geometry as sg
from scipy.ndimage import distance_transform_edt
from rasterio.windows import Window

logger = logging.getLogger(__name__)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _read_rgb(tif_path: str) -> Tuple[np.ndarray, "rasterio.DatasetReader"]:
    """Read a GeoTIFF and return (H, W, 3) uint8 RGB array + open dataset."""
    ds = rasterio.open(tif_path)
    bands = min(ds.count, 3)
    img = np.stack([ds.read(i + 1) for i in range(bands)], axis=-1)
    if img.dtype != np.uint8:
        # Normalise to 0-255 if needed (e.g. uint16 imagery)
        img = (img.astype(np.float32) - img.min()) / (img.max() - img.min() + 1e-8)
        img = (img * 255).astype(np.uint8)
    if bands < 3:
        img = np.repeat(img, 3, axis=-1)[:, :, :3]
    return img, ds


def _load_vector_labels(
    label_path: str,
    ds: "rasterio.DatasetReader",
    building_column: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """Load vector labels, reproject to the raster CRS if needed."""
    gdf = gpd.read_file(label_path)
    if gdf.crs is None:
        logger.warning("Label CRS is None — assuming raster CRS.")
        gdf = gdf.set_crs(ds.crs)
    elif gdf.crs != ds.crs:
        gdf = gdf.to_crs(ds.crs)

    if building_column is not None and building_column in gdf.columns:
        gdf = gdf[gdf[building_column].notna()]

    gdf = gdf[gdf.geometry.notnull()]
    gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])]
    return gdf


def _rasterize_patch(
    gdf: gpd.GeoDataFrame,
    transform: "rasterio.Affine",
    height: int,
    width: int,
) -> np.ndarray:
    """Rasterize polygon geometries into a binary mask (H, W) uint8."""
    shapes = [(geom, 1) for geom in gdf.geometry if geom is not None]
    if not shapes:
        return np.zeros((height, width), dtype=np.uint8)
    mask = rasterio.features.rasterize(
        shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype=np.uint8,
    )
    return mask


def _compute_edge_mask(interior: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Binary edge mask: pixels on the interior boundary."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    eroded = cv2.erode(interior, kernel, iterations=1)
    return (interior - eroded).clip(0, 1).astype(np.uint8)


def _compute_frame_field_gt(interior: np.ndarray) -> np.ndarray:
    """
    Compute frame field GT from the binary interior mask.

    Algorithm:
      1. EDT of interior mask → distance field d(x)
      2. ∇d gives the outward normal direction at each pixel.
      3. Tangent θ = atan2(-dx, dy)  (perpendicular to normal).
      4. Encode as [Re(k0), Im(k0), Re(k1), Im(k1)]
                  = [-cos(4θ), -sin(4θ), 0, 0].
      5. Zero out pixels not belonging to buildings.

    Returns:
        (H, W, 4) float32
    """
    H, W = interior.shape
    ff = np.zeros((H, W, 4), dtype=np.float32)

    if interior.max() == 0:
        return ff

    # EDT inside the mask (distance to nearest background pixel)
    dist = distance_transform_edt(interior)

    # Central-difference gradient of the distance field
    dy = np.gradient(dist, axis=0)
    dx = np.gradient(dist, axis=1)

    norm = np.sqrt(dy ** 2 + dx ** 2) + 1e-8
    ny, nx = dy / norm, dx / norm

    # Tangent perpendicular to inward normal
    tx, ty = ny, -nx   # rotate normal 90° CCW
    theta = np.arctan2(ty, tx)  # (H, W)

    # Frame field coefficients: k0 = -exp(4iθ)
    ff[:, :, 0] = -np.cos(4.0 * theta)
    ff[:, :, 1] = -np.sin(4.0 * theta)
    # k1 = 0 (single-direction frame)

    # Mask out background pixels
    build_mask = interior.astype(bool)
    ff[~build_mask] = 0.0

    return ff


# ── Tiling ─────────────────────────────────────────────────────────────────────

def generate_patch_windows(
    height: int,
    width: int,
    patch_size: int,
    overlap: int,
) -> List[Tuple[int, int]]:
    """
    Yield (row_off, col_off) top-left corners for all tiles covering (H, W).

    # TODO (Gemini CLI): Optimise this sliding-window generator for very large
    #                    images (>50k × 50k px) using a lazy iterator with
    #                    stride-based indexing instead of list materialisation.
    """
    stride = patch_size - overlap
    windows = []
    row = 0
    while row < height:
        col = 0
        row_off = min(row, height - patch_size)
        while col < width:
            col_off = min(col, width - patch_size)
            windows.append((row_off, col_off))
            if col_off + patch_size >= width:
                break
            col += stride
        if row_off + patch_size >= height:
            break
        row += stride
    return windows


# ── Main Preprocessing Pipeline ────────────────────────────────────────────────

def preprocess_dataset(
    image_dir: str,
    label_dir: str,
    output_dir: str,
    patch_size: int = 256,
    overlap: int = 64,
    building_column: Optional[str] = None,
    label_exts: Tuple[str, ...] = (".shp", ".geojson", ".gpkg"),
    split_ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> None:
    """
    Full preprocessing pipeline: tile images, rasterize labels, compute GT.

    For each .tif in `image_dir`:
      - Finds a matching label file in `label_dir` (same stem, any of label_exts).
      - Tiles into (patch_size × patch_size) patches with given overlap.
      - Computes interior mask, edge mask, and frame field GT per patch.
      - Saves each patch as `<output_dir>/<split>/<stem>_r<row>_c<col>.npz`.

    .npz keys:
        image       : (H, W, 3) uint8     — RGB patch
        interior    : (H, W)    uint8     — building interior mask
        edge        : (H, W)    uint8     — building edge mask
        frame_field : (H, W, 4) float32   — frame field GT

    Args:
        image_dir:       directory containing .tif orthophotos
        label_dir:       directory containing .shp / .geojson / .gpkg files
        output_dir:      root directory for preprocessed patches
        patch_size:      side length of square patches in pixels
        overlap:         overlap between adjacent patches in pixels
        building_column: attribute column to filter buildings (None = all)
        label_exts:      accepted label file extensions
        split_ratios:    (train, val, test) proportions — must sum to 1
    """
    assert abs(sum(split_ratios) - 1.0) < 1e-6, "split_ratios must sum to 1"

    image_paths = sorted(Path(image_dir).glob("*.tif"))
    if not image_paths:
        raise FileNotFoundError(f"No .tif files found in {image_dir}")

    splits = ["train", "val", "test"]
    for split in splits:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)

    # Assign images to splits deterministically
    n = len(image_paths)
    n_train = math.ceil(n * split_ratios[0])
    n_val   = math.ceil(n * split_ratios[1])

    split_assignment = (
        ["train"] * n_train
        + ["val"]   * n_val
        + ["test"]  * max(0, n - n_train - n_val)
    )

    total_patches = 0
    for img_path, split in zip(image_paths, split_assignment):
        stem = img_path.stem

        # Find matching label file
        label_path = None
        for ext in label_exts:
            candidate = Path(label_dir) / f"{stem}{ext}"
            if candidate.exists():
                label_path = candidate
                break

        if label_path is None:
            logger.warning(f"No label found for {img_path.name} — skipping.")
            continue

        logger.info(f"Processing {img_path.name}  [split={split}]")
        img_array, ds = _read_rgb(str(img_path))
        H, W = img_array.shape[:2]

        gdf = _load_vector_labels(str(label_path), ds, building_column)
        windows = generate_patch_windows(H, W, patch_size, overlap)

        for row_off, col_off in windows:
            patch_img = img_array[
                row_off : row_off + patch_size,
                col_off : col_off + patch_size,
            ]
            # Derive the affine transform for this patch window
            patch_transform = ds.transform * rasterio.transform.Affine.translation(
                col_off, row_off
            )

            # Filter to polygons that intersect this patch
            patch_bounds = rasterio.transform.array_bounds(
                patch_size, patch_size, patch_transform
            )
            patch_box = sg.box(*patch_bounds)
            patch_gdf = gdf[gdf.geometry.intersects(patch_box)]

            interior = _rasterize_patch(
                patch_gdf, patch_transform, patch_size, patch_size
            )
            edge       = _compute_edge_mask(interior)
            frame_field = _compute_frame_field_gt(interior)

            out_path = os.path.join(
                output_dir, split, f"{stem}_r{row_off:05d}_c{col_off:05d}.npz"
            )
            np.savez_compressed(
                out_path,
                image=patch_img,
                interior=interior,
                edge=edge,
                frame_field=frame_field,
            )
            total_patches += 1

        ds.close()

    logger.info(f"Preprocessing complete. Total patches: {total_patches}")
