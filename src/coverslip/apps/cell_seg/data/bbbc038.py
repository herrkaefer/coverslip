"""Importer for the public Broad Bioimage Benchmark Collection BBBC038v1 dataset.

Dataset reference (CC0 1.0 Public Domain):
    "We used image set BBBC038v1, available from the Broad Bioimage Benchmark Collection
    [Caicedo et al., Nature Methods, 2019]."

Why this importer exists:
    BBBC038v1 stores each sample in its own folder with ONE PNG per individual nucleus:
        stage1_train/<image_id>/images/<image_id>.png
        stage1_train/<image_id>/masks/<nucleus_1>.png
        stage1_train/<image_id>/masks/<nucleus_2>.png ...
    This module merges all per-nucleus binary PNGs into a single 16-bit instance ID mask
    (0 = background, 1..N = unique nucleus IDs) and writes our standard `manifest.csv` so
    both real BBBC038v1 data and synthetic data feed into the exact same PyTorch Dataset.
"""

from __future__ import annotations

import csv
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

# Official Broad Institute mirror for BBBC038v1 stage1_train (~80 MB, 670 microscopy images).
BBBC038_STAGE1_TRAIN_URL = "https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip"


def _infer_modality(img_rgb: np.ndarray) -> str:
    """Assign a coarse visual modality from background brightness and color saturation.

    BBBC038v1 combines multiple microscopy modalities (dark-background fluorescence,
    purple/pink H&E histology, and brightfield). We store this as an explicit `modality`
    column for stratified train/val/test group splitting.

    Note: BBBC038v1 stage1_train does not include patient/slide metadata, so we keep
    `group_id = sample_id` rather than inventing fake slide IDs. If a dataset provides
    real plate/slide/patient IDs in manifest.csv, the splitter uses those directly.
    """
    # Estimate background color using the outer border pixels of the image.
    border = np.concatenate(
        [img_rgb[0, :, :], img_rgb[-1, :, :], img_rgb[:, 0, :], img_rgb[:, -1, :]],
        axis=0,
    ).astype(np.float32)
    mean_rgb = border.mean(axis=0)  # (3,)
    luminance = float(mean_rgb.mean())
    chroma = float(mean_rgb.max() - mean_rgb.min())

    # Quantize into coarse modality buckets so related imaging styles stay traceable.
    if luminance < 60.0:
        return "fluorescence_dark"
    if chroma > 18.0:
        return "histology_stained"
    return "brightfield_light"


def import_bbbc038_directory(
    raw_dir: str | Path,
    output_dir: str | Path,
    max_samples: int | None = None,
) -> Path:
    """Convert an extracted BBBC038v1 `stage1_train` folder into Coverslip's standard format.

    Args:
        raw_dir: Directory containing `<sample_id>/images/` and `<sample_id>/masks/` subfolders.
        output_dir: Destination directory where `images/`, `masks/`, and `manifest.csv` are saved.
        max_samples: Optional cap on number of samples (useful for fast local experiments).

    Returns:
        Path to the generated `manifest.csv`.
    """
    src_root = Path(raw_dir)
    out = Path(output_dir)
    images_dir = out / "images"
    masks_dir = out / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    # Sort folder names for deterministic ordering across OS filesystems.
    sample_dirs = sorted(p for p in src_root.iterdir() if p.is_dir())
    if max_samples is not None:
        sample_dirs = sample_dirs[:max_samples]

    rows: list[dict[str, str]] = []
    for sample_dir in sample_dirs:
        img_folder = sample_dir / "images"
        mask_folder = sample_dir / "masks"
        if not img_folder.is_dir() or not mask_folder.is_dir():
            continue

        img_files = sorted(img_folder.glob("*.png"))
        mask_files = sorted(mask_folder.glob("*.png"))
        if not img_files or not mask_files:
            continue

        sample_id = sample_dir.name
        # Convert RGBA/grayscale inputs consistently to 3-channel RGB uint8.
        with Image.open(img_files[0]) as img_pil:
            img_rgb = np.array(img_pil.convert("RGB"), dtype=np.uint8)

        h, w, _ = img_rgb.shape
        # Use uint16 so images with >255 nuclei (common in dense tissue!) never overflow.
        instance_mask = np.zeros((h, w), dtype=np.uint16)

        for idx, mask_file in enumerate(mask_files, start=1):
            with Image.open(mask_file) as m_pil:
                m_arr = np.array(m_pil.convert("L"))
            # Each file contains one binary nucleus mask (> 0 means inside that nucleus).
            instance_mask[m_arr > 0] = idx

        modality = _infer_modality(img_rgb)
        # No patient/slide metadata exists in BBBC038v1 -> use each sample as its own group.
        group_id = sample_id
        rel_img = f"images/{sample_id}.png"
        rel_mask = f"masks/{sample_id}.png"

        Image.fromarray(img_rgb).save(out / rel_img)
        Image.fromarray(instance_mask).save(out / rel_mask)

        rows.append(
            {
                "sample_id": sample_id,
                "group_id": group_id,
                "image_path": rel_img,
                "mask_path": rel_mask,
                "source": "bbbc038v1_cc0",
                "modality": modality,
            }
        )

    if not rows:
        raise ValueError(f"No valid BBBC038 sample folders found under {src_root}")

    manifest_path = out / "manifest.csv"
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


def download_and_import_bbbc038(
    raw_cache_dir: str | Path = "data/raw/bbbc038",
    output_dir: str | Path = "data/processed/bbbc038",
    url: str = BBBC038_STAGE1_TRAIN_URL,
    max_samples: int | None = None,
) -> Path:
    """Download BBBC038v1 stage1_train.zip (if not cached), unzip, and convert to manifest.csv."""
    raw_root = Path(raw_cache_dir)
    raw_root.mkdir(parents=True, exist_ok=True)
    zip_path = raw_root / "stage1_train.zip"
    extract_dir = raw_root / "stage1_train"

    if not zip_path.exists():
        print(f"Downloading BBBC038v1 from {url} -> {zip_path} ...")
        urllib.request.urlretrieve(url, zip_path)

    if not extract_dir.exists():
        print(f"Extracting {zip_path} -> {extract_dir} ...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    return import_bbbc038_directory(extract_dir, output_dir, max_samples=max_samples)
