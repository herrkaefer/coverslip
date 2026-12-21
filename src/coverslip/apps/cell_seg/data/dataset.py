"""PyTorch Dataset, leakage-free Group Split, and DataLoader factory for cell segmentation.

Core PyTorch concepts demonstrated here:
- Group-level train/val splitting (by plate_id / slide_id / patient_id) to prevent data leakage.
- Converting instance ID masks (0=bg, 1..N=cells) into two complementary supervision targets:
  1) Binary foreground mask (for pixel-level BCE + Soft Dice segmentation)
  2) Per-instance normalized distance map (peaks at every cell center -> splits touching cells!)
- Safe DataLoader config (`drop_last=True` for BatchNorm stability, conditional `pin_memory`).
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt
from torch.utils.data import DataLoader, Dataset

from coverslip.apps.cell_seg.data.transforms import JointSegmentationTransform


@dataclass(frozen=True)
class SampleRecord:
    """One row from manifest.csv linking an image, its mask, and its leakage group."""

    sample_id: str
    group_id: str  # Plate/slide/patient ID (or sample_id when no metadata exists).
    image_path: Path
    mask_path: Path
    source: str = ""
    # Coarse imaging modality used for stratified group splitting (e.g. fluorescence_dark).
    modality: str = ""


def load_manifest(manifest_path: str | Path) -> list[SampleRecord]:
    """Read manifest.csv and resolve relative image/mask paths against the manifest directory."""
    path = Path(manifest_path)
    root = path.parent
    records: list[SampleRecord] = []

    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(
                SampleRecord(
                    sample_id=row["sample_id"],
                    group_id=row["group_id"],
                    image_path=root / row["image_path"],
                    mask_path=root / row["mask_path"],
                    source=row.get("source", ""),
                    modality=row.get("modality", ""),
                )
            )
    return records


def _record_modality(record: SampleRecord) -> str:
    """Return explicit modality, inferring a coarse bucket for legacy manifests."""
    if record.modality:
        return record.modality
    for prefix in ("fluorescence_dark", "histology_stained", "brightfield_light"):
        if record.group_id.startswith(prefix):
            return prefix
    # Synthetic plates share one coarse modality so groups are still split by plate_id.
    return record.group_id.split("_")[0]


def group_train_val_test_split(
    records: list[SampleRecord],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    """Stratified three-way group split into train / val / test with zero group leakage.

    Why three sets?
      - train: update model weights.
      - val (validation / evaluation during training): choose best checkpoint & tune settings.
      - test: held-out final report, touched only once after training finishes.

    Why stratified by modality + grouped by group_id?
      - Splitting by group prevents the same plate/slide/patient from appearing in two splits.
      - Stratifying groups by modality guarantees every sufficiently large modality has groups
        in train, val, and test (so per-modality metrics are meaningful).
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    if not 0.0 <= test_ratio < 1.0:
        raise ValueError(f"test_ratio must be in [0, 1), got {test_ratio}")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1.0")

    # Map each group to one modality; validate that a group never mixes modalities.
    group_modality: dict[str, str] = {}
    for record in records:
        modality = _record_modality(record)
        previous = group_modality.get(record.group_id)
        if previous is not None and previous != modality:
            raise ValueError(
                f"group_id '{record.group_id}' mixes modalities '{previous}' and '{modality}'."
            )
        group_modality[record.group_id] = modality

    strata: dict[str, list[str]] = {}
    for group_id, modality in group_modality.items():
        strata.setdefault(modality, []).append(group_id)

    rng = random.Random(seed)
    train_groups: set[str] = set()
    val_groups: set[str] = set()
    test_groups: set[str] = set()

    for modality in sorted(strata):
        groups = sorted(strata[modality])
        rng.shuffle(groups)
        n = len(groups)
        if n >= 3:
            n_test = max(1, round(n * test_ratio))
            n_val = max(1, round(n * val_ratio))
            # Keep at least one group for train in every stratum.
            n_test = min(n_test, n - 2)
            n_val = min(n_val, n - 1 - n_test)
            n_train = n - n_val - n_test
            train_groups.update(groups[:n_train])
            val_groups.update(groups[n_train : n_train + n_val])
            test_groups.update(groups[n_train + n_val :])
        elif n == 2:
            # Small strata cannot appear in all 3 splits without leakage; keep one train,
            # put one in val (if possible later borrowed for test globally).
            train_groups.add(groups[0])
            val_groups.add(groups[1])
        else:
            train_groups.add(groups[0])

    # If the whole dataset has >=3 groups but tiny strata left val/test empty, move one
    # group deterministically so evaluation/test can still run.
    if not val_groups:
        movable = sorted(train_groups)
        if len(movable) >= 2:
            g = movable.pop()
            train_groups.remove(g)
            val_groups.add(g)
    if test_ratio > 0.0 and not test_groups:
        candidates = sorted(train_groups - val_groups)
        if len(candidates) >= 2:
            g = candidates[-1]
            train_groups.remove(g)
            test_groups.add(g)
    if not train_groups or not val_groups:
        raise ValueError("Need at least 3 groups for a leakage-free train/val/test split.")

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups), "Data leakage between train/val/test groups!"

    train_records = [r for r in records if r.group_id in train_groups]
    val_records = [r for r in records if r.group_id in val_groups]
    test_records = [r for r in records if r.group_id in test_groups]
    return train_records, val_records, test_records


def group_train_val_split(
    records: list[SampleRecord],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[SampleRecord], list[SampleRecord]]:
    """Legacy two-way group split kept for backwards compatibility with old notebooks/tests."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    unique_groups = sorted({r.group_id for r in records})
    if len(unique_groups) < 2:
        raise ValueError(
            f"Need at least 2 distinct groups for a leakage-free split, found {len(unique_groups)}."
        )

    rng = random.Random(seed)
    shuffled_groups = list(unique_groups)
    rng.shuffle(shuffled_groups)

    n_val_groups = max(1, min(len(shuffled_groups) - 1, round(len(shuffled_groups) * val_ratio)))
    val_groups = set(shuffled_groups[:n_val_groups])
    train_groups = set(shuffled_groups[n_val_groups:])
    assert train_groups.isdisjoint(val_groups), "Data leakage between train and val groups!"

    train_records = [r for r in records if r.group_id in train_groups]
    val_records = [r for r in records if r.group_id in val_groups]
    return train_records, val_records


def compute_instance_distance_map(instance_mask: np.ndarray) -> np.ndarray:
    """Compute a per-cell normalized Euclidean distance transform in [0.0, 1.0].

    Why compute distance *per instance* instead of on the merged binary mask?
    When two cells touch, computing EDT on each cell ID separately guarantees that each cell
    has its own peak (1.0 at its center) separated by a clear valley (0.0) along the touching
    boundary. Training U-Net to regress this map lets watershed split touching cells reliably!

    Args:
        instance_mask: 2D integer array of shape (H, W) where 0 = background, 1..N = cell IDs.

    Returns:
        dist_map: float32 array of shape (H, W) with values in [0.0, 1.0].
    """
    dist_map = np.zeros(instance_mask.shape, dtype=np.float32)
    unique_ids = np.unique(instance_mask)

    for cell_id in unique_ids:
        if cell_id == 0:
            continue
        binary_cell = instance_mask == cell_id
        # Tight bounding box around the single cell speeds up EDT by ~20x over full-image EDT.
        ys, xs = np.nonzero(binary_cell)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1

        # Pad by 1 zero pixel on all sides so cells touching the image border still decay cleanly.
        crop = np.pad(binary_cell[y0:y1, x0:x1], pad_width=1, mode="constant", constant_values=0)
        edt = distance_transform_edt(crop)[1:-1, 1:-1]
        max_val = float(edt.max())
        if max_val > 0.0:
            dist_map[y0:y1, x0:x1] = np.maximum(
                dist_map[y0:y1, x0:x1], (edt / max_val).astype(np.float32)
            )
    return dist_map


class CellSegmentationDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset returning normalized RGB images and dual segmentation targets."""

    def __init__(
        self,
        records: list[SampleRecord],
        transform: JointSegmentationTransform | None = None,
    ) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]

        # 1) Load RGB image -> float32 tensor in [0, 1], shape (3, H, W).
        # Note: PIL images have shape (H, W, 3); PyTorch Conv2d expects channels-first (C, H, W)!
        with Image.open(record.image_path) as img_pil:
            img_np = np.array(img_pil.convert("RGB"), dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(img_np).permute(2, 0, 1)  # (H, W, 3) -> (3, H, W)

        # 2) Load 16-bit instance ID mask -> int64 tensor, shape (1, H, W).
        with Image.open(record.mask_path) as mask_pil:
            mask_np = np.array(mask_pil, dtype=np.int64)
        instance_tensor = torch.from_numpy(mask_np).unsqueeze(0)  # (H, W) -> (1, H, W)

        # 3) Apply synchronized spatial + image-only photometric transforms.
        if self.transform is not None:
            image_tensor, instance_tensor = self.transform(image_tensor, instance_tensor)

        # 4) Derive training targets AFTER spatial transforms so they stay pixel-aligned.
        inst_2d = instance_tensor.squeeze(0).numpy()  # (H, W)
        foreground_mask = (instance_tensor > 0).to(torch.float32)  # (1, H, W), values in {0, 1}
        dist_map_np = compute_instance_distance_map(inst_2d)
        dist_map = torch.from_numpy(dist_map_np).unsqueeze(0)  # (1, H, W), values in [0, 1]

        # Count surviving unique foreground cell IDs after any resizing/cropping.
        cell_ids = np.unique(inst_2d)
        cell_count = int(np.count_nonzero(cell_ids))

        return {
            "image": image_tensor,  # (3, H, W), float32
            "mask": foreground_mask,  # (1, H, W), float32
            "dist_map": dist_map,  # (1, H, W), float32
            "cell_count": cell_count,  # int
            "sample_id": record.sample_id,
            "group_id": record.group_id,
            "modality": record.modality or _record_modality(record),
        }


def _seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy inside each DataLoader worker for reproducible augmentations."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloaders(
    train_records: list[SampleRecord],
    val_records: list[SampleRecord],
    image_size: tuple[int, int] = (256, 256),
    batch_size: int = 8,
    num_workers: int = 0,
    device_type: str = "cpu",
    seed: int = 42,
) -> tuple[DataLoader[dict[str, Any]], DataLoader[dict[str, Any]]]:
    """Create train and validation DataLoaders with production best practices."""
    train_ds = CellSegmentationDataset(
        records=train_records,
        transform=JointSegmentationTransform(image_size=image_size, augment=True, normalize=True),
    )
    val_ds = CellSegmentationDataset(
        records=val_records,
        transform=JointSegmentationTransform(image_size=image_size, augment=False, normalize=True),
    )

    # `pin_memory=True` speeds up host->GPU transfers on CUDA, but is not supported on Apple MPS.
    pin_memory = device_type == "cuda"

    # Dedicated generator ensures deterministic batch shuffling across runs with the same seed.
    generator = torch.Generator()
    generator.manual_seed(seed)

    # `drop_last=True` avoids a 1-sample final training batch, which would crash BatchNorm2d!
    # (If dataset has fewer samples than batch_size, fall back to drop_last=False.)
    drop_last_train = len(train_ds) >= batch_size

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader
