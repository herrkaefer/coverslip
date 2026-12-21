"""One-click dataset preparation CLI for `cell_seg`.

Usage examples:
    # Fast synthetic microscopy dataset with controllable plates/cells
    uv run python -m coverslip.apps.cell_seg.data.prepare synthetic \
        --output-dir data/processed/synthetic --plates 12 --samples-per-plate 10

    # Real BBBC038v1 dataset (downloads ~80 MB CC0 archive on first run)
    uv run python -m coverslip.apps.cell_seg.data.prepare bbbc038 \
        --raw-dir data/raw/bbbc038 --output-dir data/processed/bbbc038

    # Print summary statistics for any prepared dataset
    uv run python -m coverslip.apps.cell_seg.data.prepare stats \
        --manifest data/processed/bbbc038/manifest.csv
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from coverslip.apps.cell_seg.data.bbbc038 import download_and_import_bbbc038
from coverslip.apps.cell_seg.data.dataset import load_manifest
from coverslip.apps.cell_seg.data.synthetic import generate_synthetic_dataset


def summarize_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Compute reproducible dataset statistics used in docs and training logs."""
    records = load_manifest(manifest_path)
    groups = Counter(r.group_id for r in records)
    sources = Counter(r.source for r in records)

    widths: list[int] = []
    heights: list[int] = []
    for record in records:
        with Image.open(record.image_path) as img:
            w, h = img.size
        widths.append(int(w))
        heights.append(int(h))

    # Use explicit modality column when present; legacy manifests fall back to group prefix.
    modalities = Counter(r.modality or r.group_id.split("_")[0] for r in records)
    return {
        "manifest_path": str(manifest_path),
        "num_samples": len(records),
        "num_groups": len(groups),
        # Avoid dumping hundreds of per-sample groups for datasets without slide metadata.
        "groups": dict(groups) if len(groups) <= 30 else {"note": f"{len(groups)} groups omitted"},
        "sources": dict(sources),
        "modalities": dict(modalities),
        "width_min": min(widths) if widths else 0,
        "width_max": max(widths) if widths else 0,
        "height_min": min(heights) if heights else 0,
        "height_max": max(heights) if heights else 0,
    }


def prepare_synthetic(
    output_dir: str | Path = "data/processed/synthetic",
    num_plates: int = 12,
    samples_per_plate: int = 10,
    image_size: int = 256,
    seed: int = 42,
) -> Path:
    """Generate the synthetic microscopy dataset and return its manifest path."""
    manifest = generate_synthetic_dataset(
        output_dir=output_dir,
        num_plates=num_plates,
        samples_per_plate=samples_per_plate,
        image_size=image_size,
        seed=seed,
    )
    print(json.dumps(summarize_manifest(manifest), indent=2))
    return manifest


def prepare_bbbc038(
    raw_dir: str | Path = "data/raw/bbbc038",
    output_dir: str | Path = "data/processed/bbbc038",
    max_samples: int | None = None,
) -> Path:
    """Download (cached) and convert BBBC038v1, then print dataset statistics."""
    manifest = download_and_import_bbbc038(
        raw_cache_dir=raw_dir,
        output_dir=output_dir,
        max_samples=max_samples,
    )
    print(json.dumps(summarize_manifest(manifest), indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Coverslip cell_seg datasets.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_syn = sub.add_parser("synthetic", help="Generate synthetic microscopy data.")
    p_syn.add_argument("--output-dir", default="data/processed/synthetic")
    p_syn.add_argument("--plates", type=int, default=12)
    p_syn.add_argument("--samples-per-plate", type=int, default=10)
    p_syn.add_argument("--image-size", type=int, default=256)
    p_syn.add_argument("--seed", type=int, default=42)

    p_bbbc = sub.add_parser("bbbc038", help="Download/import BBBC038v1.")
    p_bbbc.add_argument("--raw-dir", default="data/raw/bbbc038")
    p_bbbc.add_argument("--output-dir", default="data/processed/bbbc038")
    p_bbbc.add_argument("--max-samples", type=int, default=None)

    p_stats = sub.add_parser("stats", help="Print manifest statistics.")
    p_stats.add_argument("--manifest", required=True)

    args = parser.parse_args()
    if args.command == "synthetic":
        prepare_synthetic(
            output_dir=args.output_dir,
            num_plates=args.plates,
            samples_per_plate=args.samples_per_plate,
            image_size=args.image_size,
            seed=args.seed,
        )
    elif args.command == "bbbc038":
        prepare_bbbc038(
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            max_samples=args.max_samples,
        )
    elif args.command == "stats":
        print(json.dumps(summarize_manifest(args.manifest), indent=2))


if __name__ == "__main__":
    main()
