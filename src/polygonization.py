"""
Frame field polygonization post-processing.

Converts the model's dense prediction maps into clean vector polygons
following the two-stage approach in arXiv:2309.01656 §IV-C:

  Stage 1 — Initial contour extraction:
      Apply confidence threshold to interior mask → binary raster.
      Extract contours with OpenCV's findContours (CHAIN_APPROX_NONE).

  Stage 2 — Frame field alignment:
      Iteratively nudge each contour vertex toward the dominant frame
      direction, enforcing axis-aligned and diagonal edges.

  Stage 3 — Corner-based splitting and simplification:
      Detect corners (large frame-tangent deviation) → split polylines.
      Apply Douglas-Peucker simplification → final polygon vertices.

Output: list of shapely Polygon objects (pixel coords) that can be
georeferenced with a rasterio affine transform for export.

# TODO (Gemini CLI): Optimise the active contour alignment loop — it runs
#                    point-by-point in Python; vectorise with NumPy or
#                    rewrite the inner loop in Cython / Numba for a ≥10×
#                    speedup on patches with many buildings.
"""

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
from shapely.geometry import Polygon, MultiPolygon
import shapely.affinity


# ── Frame field utilities ──────────────────────────────────────────────────────

def _frame_dominant_angle(k0_re: float, k0_im: float) -> float:
    """
    Recover dominant frame angle from scalar k0 coefficients.

        k0 = -exp(4iθ)  →  4θ = atan2(-Im(k0), -Re(k0))
    """
    return math.atan2(-k0_im, -k0_re) / 4.0


def _nearest_frame_direction(point_angle: float, frame_angle: float) -> float:
    """
    Given the current tangent direction of a contour vertex and the dominant
    frame angle at that pixel, return the nearest frame direction modulo π/2.
    """
    # Frame has 4-fold symmetry: directions at {θ, θ+π/2, θ+π, θ+3π/2}
    diff = point_angle - frame_angle
    # Quantise diff to nearest multiple of π/2
    k = round(diff / (math.pi / 2))
    return frame_angle + k * math.pi / 2


# ── Contour extraction ─────────────────────────────────────────────────────────

def extract_contours(
    interior_prob: np.ndarray,
    confidence_threshold: float = 0.5,
    min_area: int = 20,
) -> List[np.ndarray]:
    """
    Extract raw contours from interior probability map.

    Args:
        interior_prob:        (H, W) float32 in [0, 1]
        confidence_threshold: binarisation threshold
        min_area:             minimum contour area in pixels

    Returns:
        List of (N, 2) int arrays — contour vertices in (x, y) pixel order
    """
    binary = (interior_prob > confidence_threshold).astype(np.uint8) * 255

    # Fill small holes to reduce fragmentation
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    result = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= min_area and len(cnt) >= 4:
            result.append(cnt.reshape(-1, 2))  # (N, 2) xy

    return result


# ── Frame field alignment ──────────────────────────────────────────────────────

def align_contour_to_frame_field(
    contour: np.ndarray,
    frame_field: np.ndarray,
    iterations: int = 5,
    step_size: float = 0.1,
    h: int = None,
    w: int = None,
) -> np.ndarray:
    """
    Iteratively attract contour vertices toward the nearest frame direction.

    At each iteration, for each vertex:
      1. Look up frame field (k0) at the vertex pixel.
      2. Compute contour tangent from neighbouring vertices.
      3. Compute nearest frame direction from the dominant angle.
      4. Move the vertex along the direction error by `step_size`.

    Args:
        contour:     (N, 2) float — current contour vertices (x, y)
        frame_field: (H, W, 4) float32 — model frame field output
        iterations:  number of alignment iterations
        step_size:   fraction of the direction error to apply per step
        h, w:        image dimensions for boundary clamping

    Returns:
        (N, 2) float — aligned contour vertices

    # TODO (Gemini CLI): Vectorise this per-vertex loop using NumPy
    #                    advanced indexing for a significant speedup.
    """
    H, W = frame_field.shape[:2]
    if h is None: h = H
    if w is None: w = W

    pts = contour.astype(np.float64)
    N   = len(pts)

    for _ in range(iterations):
        for i in range(N):
            x, y = pts[i]
            px = int(np.clip(round(x), 0, W - 1))
            py = int(np.clip(round(y), 0, H - 1))

            k0_re, k0_im = frame_field[py, px, 0], frame_field[py, px, 1]
            frame_angle  = _frame_dominant_angle(k0_re, k0_im)

            # Contour tangent from finite difference (cyclic)
            prev_pt = pts[(i - 1) % N]
            next_pt = pts[(i + 1) % N]
            tangent = next_pt - prev_pt
            tangent_angle = math.atan2(tangent[1], tangent[0])

            target_angle = _nearest_frame_direction(tangent_angle, frame_angle)
            angle_error  = target_angle - tangent_angle

            # Nudge vertex perpendicular to tangent by scaled error
            perp = np.array([-math.sin(tangent_angle), math.cos(tangent_angle)])
            pts[i] += step_size * angle_error * perp

        # Clamp to image bounds
        pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)

    return pts


# ── Corner detection and splitting ─────────────────────────────────────────────

def detect_corners(
    contour: np.ndarray,
    frame_field: np.ndarray,
    angle_threshold: float = math.pi / 6,
) -> List[int]:
    """
    Find corner indices where the contour tangent deviates significantly from
    the frame field direction. Corners are used to split the contour into
    polylines before simplification.

    Args:
        angle_threshold: angular deviation (radians) to classify as corner

    Returns:
        List of corner vertex indices
    """
    H, W = frame_field.shape[:2]
    N    = len(contour)
    corners = []

    for i in range(N):
        x, y = contour[i]
        px   = int(np.clip(round(x), 0, W - 1))
        py   = int(np.clip(round(y), 0, H - 1))

        k0_re, k0_im = frame_field[py, px, 0], frame_field[py, px, 1]
        k1_re, k1_im = frame_field[py, px, 2], frame_field[py, px, 3]

        # At corners k1 ≠ 0 — detect by magnitude of k1
        k1_mag = math.sqrt(k1_re ** 2 + k1_im ** 2)
        if k1_mag > angle_threshold:
            corners.append(i)

    return corners


def split_at_corners(contour: np.ndarray, corner_indices: List[int]) -> List[np.ndarray]:
    """Split contour at corner vertices into a list of polylines."""
    if not corner_indices:
        return [contour]
    N = len(contour)
    segs = []
    indices = sorted(set(corner_indices))
    for a, b in zip(indices, indices[1:] + [indices[0] + N]):
        seg = contour[a : b + 1] if b < N else np.vstack([contour[a:], contour[: b - N + 1]])
        if len(seg) >= 2:
            segs.append(seg)
    return segs


# ── Simplification ─────────────────────────────────────────────────────────────

def _rdp(pts: np.ndarray, epsilon: float) -> np.ndarray:
    """Douglas-Peucker simplification (recursive implementation)."""
    if len(pts) <= 2:
        return pts
    start, end = pts[0], pts[-1]
    seg = end - start
    seg_len = np.linalg.norm(seg)
    if seg_len < 1e-8:
        return np.array([start, end])
    unit_seg = seg / seg_len
    vecs = pts - start
    dists = np.abs(vecs[:, 0] * unit_seg[1] - vecs[:, 1] * unit_seg[0])
    max_idx = np.argmax(dists)
    if dists[max_idx] > epsilon:
        left  = _rdp(pts[:max_idx + 1], epsilon)
        right = _rdp(pts[max_idx:],     epsilon)
        return np.vstack([left[:-1], right])
    return np.array([start, end])


# ── Main polygonization function ───────────────────────────────────────────────

def polygonize(
    interior_prob: np.ndarray,
    frame_field: np.ndarray,
    confidence_threshold: float = 0.5,
    align_iterations: int = 5,
    align_step_size: float = 0.1,
    simplify_tolerance: float = 1.5,
    min_area: int = 20,
    min_points: int = 4,
) -> List[Polygon]:
    """
    Full polygonization pipeline: probabilities → shapely Polygons.

    Args:
        interior_prob:        (H, W) float32 — segmentation interior output
        frame_field:          (H, W, 4) float32 — frame field output
        confidence_threshold: binarisation threshold for interior mask
        align_iterations:     frame field alignment steps
        align_step_size:      per-step alignment nudge fraction
        simplify_tolerance:   Douglas-Peucker ε in pixels
        min_area:             minimum polygon area in pixels
        min_points:           minimum polygon vertex count

    Returns:
        List of shapely Polygon objects (pixel coordinate space)

    Usage::

        polys = polygonize(interior_prob, frame_field)
        # Georeference: apply rasterio affine transform
        geo_polys = [shapely.affinity.affine_transform(p, affine_coeffs) for p in polys]
    """
    contours = extract_contours(interior_prob, confidence_threshold, min_area)
    polygons = []

    for cnt in contours:
        # Stage 2: align to frame field
        aligned = align_contour_to_frame_field(
            cnt.astype(np.float64),
            frame_field,
            iterations=align_iterations,
            step_size=align_step_size,
        )

        # Stage 3: detect corners and split
        corners  = detect_corners(aligned, frame_field)
        segments = split_at_corners(aligned, corners)

        # Reassemble and simplify
        all_pts = np.vstack(segments) if segments else aligned
        simplified = _rdp(all_pts, simplify_tolerance)

        if len(simplified) < min_points:
            continue

        poly = Polygon(simplified)
        if not poly.is_valid:
            poly = poly.buffer(0)  # attempt repair
        if poly.is_valid and poly.area >= min_area:
            polygons.append(poly)

    return polygons


def georeference_polygons(
    polygons: List[Polygon],
    transform,
) -> List[Polygon]:
    """
    Convert pixel-space polygons to geographic coordinates using a rasterio
    affine transform.

    Args:
        polygons:  list of shapely Polygons in pixel (col, row) space
        transform: rasterio.transform.Affine for the patch

    Returns:
        list of shapely Polygons in the CRS of the source raster
    """
    a, b, c, d, e, f = (
        transform.a, transform.b, transform.c,
        transform.d, transform.e, transform.f,
    )
    # shapely affine_transform matrix: [a, b, d, e, xoff, yoff]
    coeffs = [a, b, d, e, c, f]
    return [shapely.affinity.affine_transform(p, coeffs) for p in polygons]
