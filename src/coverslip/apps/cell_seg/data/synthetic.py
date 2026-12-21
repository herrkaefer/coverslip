"""Synthetic 2D biomedical microscopy generator (cells, touching pairs, and bubble artifacts).

Why build a synthetic generator in addition to supporting real public datasets?
1. Fast local experiments & CI tests with zero network downloads and exact instance labels.
2. Controlled hard cases: touching/overlapping cells (for testing watershed separation) and
   circular bubble/debris artifacts (to make sure the network learns to ignore non-cell objects).
3. Plate/slide-level grouping (`group_id`): images from the same plate share lighting/color
   characteristics, allowing us to practice and verify leakage-free Group Split.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def _draw_elliptical_cell(
    canvas: np.ndarray,
    instance_mask: np.ndarray,
    cell_id: int,
    cy: float,
    cx: float,
    ry: float,
    rx: float,
    angle_rad: float,
    color_rgb: np.ndarray,
) -> bool:
    """Render a soft-edged cell nucleus onto `canvas` and record its ID in `instance_mask`.

    Returns True if at least 20 pixels were painted (prevents degenerate 1-pixel labels).
    """
    h, w, _ = canvas.shape
    # Build a local bounding box around the ellipse instead of iterating over the full image.
    pad = int(max(ry, rx) + 4)
    y0, y1 = max(0, int(cy) - pad), min(h, int(cy) + pad + 1)
    x0, x1 = max(0, int(cx) - pad), min(w, int(cx) + pad + 1)
    if y1 <= y0 or x1 <= x0:
        return False

    yy, xx = np.mgrid[y0:y1, x0:x1]
    dy = yy - cy
    dx = xx - cx

    # Rotate coordinates into the ellipse's principal axes.
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    yr = dy * cos_a - dx * sin_a
    xr = dy * sin_a + dx * cos_a

    # Normalized squared radial distance: <= 1.0 means inside the cell ellipse.
    dist_sq = (yr / ry) ** 2 + (xr / rx) ** 2
    inside = dist_sq <= 1.0
    if int(inside.sum()) < 20:
        return False

    # Realistic microscopy appearance: brighter/denser core, softer falloff near membrane,
    # plus subtle internal chromatin texture.
    radial_profile = np.clip(1.0 - 0.55 * dist_sq, 0.0, 1.0)
    alpha = np.where(inside, 0.85 * radial_profile + 0.15, 0.0)

    patch = canvas[y0:y1, x0:x1]
    for c in range(3):
        patch[..., c] = patch[..., c] * (1.0 - alpha) + color_rgb[c] * alpha

    # Assign unique integer ID (1..N) to this cell's pixels for instance segmentation & counting.
    mask_patch = instance_mask[y0:y1, x0:x1]
    mask_patch[inside] = cell_id
    return True


def _draw_bubble_artifact(
    canvas: np.ndarray,
    cy: float,
    cx: float,
    radius: float,
    rng: np.random.Generator,
) -> None:
    """Draw a bright-ring air bubble or debris artifact (NOT added to `instance_mask`).

    This forces our U-Net to distinguish real cells from circular microscopy artifacts
    based on internal texture and rim appearance rather than blindly segmenting all circles.
    """
    h, w, _ = canvas.shape
    pad = int(radius + 4)
    y0, y1 = max(0, int(cy) - pad), min(h, int(cy) + pad + 1)
    x0, x1 = max(0, int(cx) - pad), min(w, int(cx) + pad + 1)
    if y1 <= y0 or x1 <= x0:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    # Air bubbles typically have a hollow interior and a sharp, bright refractive rim.
    rim = np.exp(-0.5 * ((r - radius) / 1.4) ** 2)
    hollow = np.where(r < radius * 0.85, 0.12, 0.0)
    intensity = float(rng.uniform(0.35, 0.65))

    patch = canvas[y0:y1, x0:x1]
    patch += (rim[..., None] * intensity) - (hollow[..., None] * 0.08)


def generate_single_microscopy_sample(
    image_size: int = 256,
    plate_style: dict[str, float] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one synthetic microscopy RGB image and its uint16 instance mask.

    Returns:
        image_uint8: shape (H, W, 3), dtype uint8, RGB image in [0, 255].
        instance_mask: shape (H, W), dtype uint16, where 0 = background and 1..N = cell IDs.
    """
    rng = rng or np.random.default_rng()
    style = plate_style or {
        "bg_r": float(rng.uniform(0.06, 0.16)),
        "bg_g": float(rng.uniform(0.08, 0.20)),
        "bg_b": float(rng.uniform(0.12, 0.28)),
        "cell_r": float(rng.uniform(0.45, 0.72)),
        "cell_g": float(rng.uniform(0.55, 0.88)),
        "cell_b": float(rng.uniform(0.75, 0.98)),
        "grad_strength": float(rng.uniform(0.04, 0.12)),
    }

    # 1) Create an uneven-illumination microscopy background (vignetting / lamp gradient).
    yy, xx = np.mgrid[0:image_size, 0:image_size] / float(image_size)
    illum = 1.0 + style["grad_strength"] * (
        (xx - 0.5) * float(rng.uniform(-1.0, 1.0)) + (yy - 0.5) * float(rng.uniform(-1.0, 1.0))
    )
    canvas = np.zeros((image_size, image_size, 3), dtype=np.float32)
    canvas[..., 0] = style["bg_r"] * illum
    canvas[..., 1] = style["bg_g"] * illum
    canvas[..., 2] = style["bg_b"] * illum

    instance_mask = np.zeros((image_size, image_size), dtype=np.uint16)

    # 2) Place isolated cells + deliberate touching pairs (hard cases for instance counting).
    n_cells = int(rng.integers(10, 26))
    cell_id = 1
    placed_centers: list[tuple[float, float, float]] = []

    for i in range(n_cells):
        ry = float(rng.uniform(7.5, 16.0))
        rx = float(ry * rng.uniform(0.75, 1.25))
        angle = float(rng.uniform(0.0, np.pi))

        # ~35% of cells are intentionally placed close to an existing cell to create touching pairs.
        if placed_centers and i > 0 and float(rng.random()) < 0.35:
            py, px, pr = placed_centers[int(rng.integers(0, len(placed_centers)))]
            theta = float(rng.uniform(0.0, 2.0 * np.pi))
            # Center-to-center distance ~= 0.85..1.05 * sum of radii -> kissing or slight overlap.
            gap = (pr + max(ry, rx)) * float(rng.uniform(0.82, 1.05))
            cy = float(np.clip(py + gap * np.sin(theta), 14, image_size - 15))
            cx = float(np.clip(px + gap * np.cos(theta), 14, image_size - 15))
        else:
            cy = float(rng.uniform(16, image_size - 17))
            cx = float(rng.uniform(16, image_size - 17))

        # Slight per-cell fluorescence intensity variation.
        jitter = rng.uniform(0.85, 1.12, size=3)
        color = np.clip(
            np.array([style["cell_r"], style["cell_g"], style["cell_b"]], dtype=np.float32)
            * jitter,
            0.0,
            1.0,
        )

        if _draw_elliptical_cell(canvas, instance_mask, cell_id, cy, cx, ry, rx, angle, color):
            placed_centers.append((cy, cx, max(ry, rx)))
            cell_id += 1

    # 3) Add 1-4 bubble/debris artifacts that MUST be ignored (mask stays 0).
    n_bubbles = int(rng.integers(1, 5))
    for _ in range(n_bubbles):
        by = float(rng.uniform(15, image_size - 16))
        bx = float(rng.uniform(15, image_size - 16))
        br = float(rng.uniform(8.0, 20.0))
        _draw_bubble_artifact(canvas, by, bx, br, rng)

    # 4) Simulate mild optical point-spread blur + camera sensor shot noise.
    for c in range(3):
        canvas[..., c] = gaussian_filter(canvas[..., c], sigma=float(rng.uniform(0.5, 1.0)))
    noise = rng.normal(0.0, float(rng.uniform(0.015, 0.035)), size=canvas.shape).astype(np.float32)
    canvas = np.clip(canvas + noise, 0.0, 1.0)

    image_uint8 = (canvas * 255.0).round().astype(np.uint8)
    return image_uint8, instance_mask


def generate_synthetic_dataset(
    output_dir: str | Path,
    num_plates: int = 12,
    samples_per_plate: int = 10,
    image_size: int = 256,
    seed: int = 42,
) -> Path:
    """Create a complete disk dataset with manifest.csv for reproducible PyTorch training.

    Directory structure (shared by both synthetic and imported real microscopy datasets):
        <output_dir>/
            images/<sample_id>.png      # 8-bit RGB microscopy image
            masks/<sample_id>.png       # 16-bit single-channel instance ID mask (0=bg, 1..N=cell)
            manifest.csv                # sample_id, group_id, image_path, mask_path, source
    """
    out = Path(output_dir)
    images_dir = out / "images"
    masks_dir = out / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    manifest_path = out / "manifest.csv"

    rows: list[dict[str, str]] = []
    for plate_idx in range(num_plates):
        group_id = f"plate_{plate_idx:02d}"
        # Every plate gets its own shared microscope staining & illumination signature.
        # Splitting naively across samples instead of plates would leak this signature!
        plate_style = {
            "bg_r": float(rng.uniform(0.05, 0.18)),
            "bg_g": float(rng.uniform(0.07, 0.22)),
            "bg_b": float(rng.uniform(0.10, 0.28)),
            "cell_r": float(rng.uniform(0.40, 0.78)),
            "cell_g": float(rng.uniform(0.52, 0.90)),
            "cell_b": float(rng.uniform(0.70, 0.98)),
            "grad_strength": float(rng.uniform(0.04, 0.14)),
        }

        for sample_idx in range(samples_per_plate):
            sample_id = f"{group_id}_img_{sample_idx:03d}"
            img_arr, mask_arr = generate_single_microscopy_sample(
                image_size=image_size,
                plate_style=plate_style,
                rng=rng,
            )

            rel_img = f"images/{sample_id}.png"
            rel_mask = f"masks/{sample_id}.png"
            Image.fromarray(img_arr).save(out / rel_img)
            # Save uint16 array directly as 16-bit PNG so instance IDs > 255 never overflow!
            Image.fromarray(mask_arr).save(out / rel_mask)

            rows.append(
                {
                    "sample_id": sample_id,
                    "group_id": group_id,
                    "image_path": rel_img,
                    "mask_path": rel_mask,
                    "source": "synthetic_microscopy_v1",
                    "modality": "synthetic",
                }
            )

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "group_id",
                "image_path",
                "mask_path",
                "source",
                "modality",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    return manifest_path
