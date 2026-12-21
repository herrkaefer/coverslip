"""Evaluation metrics and touching-cell watershed instance extraction.

Metrics computed here (all under `torch.no_grad()` — no gradient tracking needed!):
- Pixel-level segmentation: Dice (F1), IoU (Jaccard), Precision, Recall
- Morphology per detected cell: area, centroid, circularity, bounding box
- Instance-level counting: marker-guided nearest-seed separation of touching cells using
  predicted center distance-map peaks, plus object count, areas, and Counting MAE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class DetectedCell:
    """Summary measurement for one segmented cell instance (online-ImageJ table row)."""

    cell_id: int
    area_px: int
    centroid_y: float
    centroid_x: float
    mean_confidence: float
    circularity: float = 0.0
    # Bounding box in pixel coordinates: (y0, x0, y1, x1), with y1/x1 exclusive.
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)


def _compute_cell_circularity(region: np.ndarray) -> float:
    """Compute 4*pi*A / P^2 clipped to [0, 1] using boundary-pixel perimeter approximation.

    Why this formula? A perfect circle has the maximum possible area for a given perimeter,
    giving 1.0; thin/elongated or irregular shapes have extra perimeter for the same area and
    score lower. We approximate the perimeter by counting foreground pixels that touch the
    background (or image border) with a 4-neighborhood, which is dependency-free and stable
    for the small nuclei our microscope images contain.
    """
    area = float(region.sum())
    if area <= 0.0:
        return 0.0

    # Pad with background so cells touching the image border get a closed boundary.
    padded = np.pad(region, pad_width=1, mode="constant", constant_values=False)
    # A pixel is on the boundary if at least one of its 4-neighbors is background.
    eroded = ndimage.binary_erosion(padded)
    boundary = padded & ~eroded
    perimeter = float(boundary.sum())
    if perimeter <= 0.0:
        return 0.0

    circularity = 4.0 * np.pi * area / (perimeter * perimeter)
    return float(np.clip(circularity, 0.0, 1.0))


def compute_segmentation_metrics(
    mask_logits: Any,
    target_mask: Any,
    threshold: float = 0.5,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Compute batch-averaged Dice, IoU, Precision, and Recall from raw mask logits.

    Torch is imported lazily here because this module also serves the torch-free inference
    plugin (which only needs `extract_cell_instances` and NumPy/SciPy).

    Args:
        mask_logits: shape (B, 1, H, W), raw unnormalized model output for foreground.
        target_mask: shape (B, 1, H, W), binary ground truth in {0.0, 1.0}.
        threshold: probability cutoff after sigmoid (default 0.5).
    """
    import torch

    with torch.no_grad():
        probs = torch.sigmoid(mask_logits)
        preds = (probs >= threshold).to(torch.float32)
        targets = (target_mask >= 0.5).to(torch.float32)

        # Compute TP, FP, FN per image (flattening spatial dimensions).
        preds_flat = preds.flatten(start_dim=1)
        targets_flat = targets.flatten(start_dim=1)

        tp = (preds_flat * targets_flat).sum(dim=1)
        fp = (preds_flat * (1.0 - targets_flat)).sum(dim=1)
        fn = ((1.0 - preds_flat) * targets_flat).sum(dim=1)

        dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
        iou = (tp + eps) / (tp + fp + fn + eps)
        precision = (tp + eps) / (tp + fp + eps)
        recall = (tp + eps) / (tp + fn + eps)

        return {
            "dice": float(dice.mean().item()),
            "iou": float(iou.mean().item()),
            "precision": float(precision.mean().item()),
            "recall": float(recall.mean().item()),
        }


def extract_cell_instances(
    mask_prob: np.ndarray,
    dist_prob: np.ndarray,
    mask_threshold: float = 0.5,
    peak_threshold: float = 0.35,
    min_peak_distance: int = 7,
    min_cell_area: int = 16,
) -> tuple[np.ndarray, list[DetectedCell]]:
    """Split touching cells into separate instances using predicted foreground + distance peaks.

    How this works (pure NumPy/SciPy — zero heavy OpenCV dependency needed in inference image!):
    1. Threshold `mask_prob` to get binary foreground pixels.
    2. Find local maxima (peaks) in `dist_prob` inside the foreground -> one seed per cell center.
    3. Assign each foreground pixel to its nearest seed via Euclidean Voronoi expansion
       constrained inside the foreground mask (fast marker-guided separation).
    4. Filter tiny noise specks below `min_cell_area` and return per-cell measurements.

    Args:
        mask_prob: 2D float array (H, W) in [0, 1], foreground probability map.
        dist_prob: 2D float array (H, W) in [0, 1], predicted center distance map.

    Returns:
        instance_map: 2D int32 array (H, W), 0 = background, 1..K = detected cell IDs.
        cells: list of DetectedCell records with area, centroid, circularity, bbox and confidence.
    """
    foreground = mask_prob >= mask_threshold
    if not np.any(foreground):
        return np.zeros(mask_prob.shape, dtype=np.int32), []

    # Smooth predicted distance map lightly to suppress noisy single-pixel micro-peaks.
    dist_smooth = ndimage.gaussian_filter(dist_prob.astype(np.float32), sigma=1.0)

    # Local maximum filter: a pixel is a peak if it equals the max in a neighborhood window
    # AND exceeds `peak_threshold` AND lies inside the foreground mask.
    footprint_size = max(3, 2 * (min_peak_distance // 2) + 1)
    local_max = ndimage.maximum_filter(dist_smooth, size=footprint_size)
    peaks = (dist_smooth == local_max) & (dist_smooth >= peak_threshold) & foreground

    # Label each distinct center seed; if no sharp peak passes threshold, fall back to
    # standard connected components on the foreground mask so we never drop obvious isolated cells.
    markers, num_markers = ndimage.label(peaks)
    if num_markers == 0:
        raw_labels, num_raw = ndimage.label(foreground)
    else:
        # Nearest-seed partition inside the foreground mask:
        # distance_transform_edt with return_indices gives the closest seed pixel for every pixel.
        _, nearest_indices = ndimage.distance_transform_edt(markers == 0, return_indices=True)
        nearest_seed_label = markers[nearest_indices[0], nearest_indices[1]]
        raw_labels = np.where(foreground, nearest_seed_label, 0)
        num_raw = int(raw_labels.max())

    # Precompute bounding box of each raw label to avoid scanning the full image per instance.
    slice_boxes = ndimage.find_objects(raw_labels)
    instance_map = np.zeros(mask_prob.shape, dtype=np.int32)
    cells: list[DetectedCell] = []
    next_id = 1

    for raw_id in range(1, num_raw + 1):
        slices = slice_boxes[raw_id - 1] if raw_id - 1 < len(slice_boxes) else None
        if slices is None:
            continue
        ys_slice, xs_slice = slices
        region = raw_labels[ys_slice, xs_slice] == raw_id
        area = int(region.sum())
        if area < min_cell_area:
            continue

        ys, xs = np.nonzero(region)
        # Convert local crop coordinates back into full-image coordinates.
        y0 = int(ys_slice.start) + int(ys.min())
        y1 = int(ys_slice.start) + int(ys.max()) + 1
        x0 = int(xs_slice.start) + int(xs.min())
        x1 = int(xs_slice.start) + int(xs.max()) + 1
        abs_ys = ys + int(ys_slice.start)
        abs_xs = xs + int(xs_slice.start)

        instance_map[ys_slice, xs_slice][region] = next_id
        cells.append(
            DetectedCell(
                cell_id=next_id,
                area_px=area,
                centroid_y=float(abs_ys.mean()),
                centroid_x=float(abs_xs.mean()),
                mean_confidence=float(mask_prob[abs_ys, abs_xs].mean()),
                circularity=_compute_cell_circularity(region),
                bbox=(y0, x0, y1, x1),
            )
        )
        next_id += 1

    return instance_map, cells
