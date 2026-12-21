"""Stage 1 tests: synthetic generator, BBBC038 importer, group split, transforms, and DataLoader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from coverslip.apps.cell_seg.data import (
    CellSegmentationDataset,
    JointSegmentationTransform,
    SampleRecord,
    build_dataloaders,
    compute_instance_distance_map,
    generate_synthetic_dataset,
    group_train_val_split,
    group_train_val_test_split,
    import_bbbc038_directory,
    load_manifest,
)


def test_group_split_has_zero_leakage(tmp_path: Path) -> None:
    manifest = generate_synthetic_dataset(
        output_dir=tmp_path, num_plates=6, samples_per_plate=3, image_size=64, seed=7
    )
    records = load_manifest(manifest)
    assert len(records) == 18

    train_records, val_records = group_train_val_split(records, val_ratio=0.33, seed=42)
    train_groups = {r.group_id for r in train_records}
    val_groups = {r.group_id for r in val_records}

    # Critical ML invariant: zero overlap between training and validation plates.
    assert train_groups.isdisjoint(val_groups)
    assert len(train_records) + len(val_records) == len(records)
    assert len(val_groups) == 2


def test_bbbc038_importer_merges_per_nucleus_masks(tmp_path: Path) -> None:
    # Simulate Broad Institute BBBC038v1 folder layout with 2 separate nucleus mask files.
    raw_sample = tmp_path / "raw" / "sample_abc"
    (raw_sample / "images").mkdir(parents=True)
    (raw_sample / "masks").mkdir(parents=True)

    img = np.full((32, 32, 3), 20, dtype=np.uint8)  # dark fluorescence background
    Image.fromarray(img).save(raw_sample / "images" / "sample_abc.png")

    m1 = np.zeros((32, 32), dtype=np.uint8)
    m1[4:12, 4:12] = 255
    Image.fromarray(m1).save(raw_sample / "masks" / "nuc_01.png")

    m2 = np.zeros((32, 32), dtype=np.uint8)
    m2[18:26, 18:26] = 255
    Image.fromarray(m2).save(raw_sample / "masks" / "nuc_02.png")

    manifest = import_bbbc038_directory(tmp_path / "raw", tmp_path / "processed")
    records = load_manifest(manifest)
    assert len(records) == 1
    # BBBC038v1 has no patient/slide metadata -> group_id stays the unique sample_id,
    # while modality carries the coarse imaging bucket for stratified splitting.
    assert records[0].group_id == "sample_abc"
    assert records[0].modality == "fluorescence_dark"

    # Merged instance mask must preserve both separate nucleus IDs (1 and 2).
    merged_mask = np.array(Image.open(records[0].mask_path))
    assert set(np.unique(merged_mask).tolist()) == {0, 1, 2}


def test_nearest_resize_preserves_exact_instance_ids() -> None:
    # Two adjacent cells with IDs 1 and 3 — bilinear resize would falsely create ID 2!
    image = torch.rand(3, 64, 64)
    mask = torch.zeros(1, 64, 64, dtype=torch.int64)
    mask[:, 10:30, 10:30] = 1
    mask[:, 10:30, 30:50] = 3

    transform = JointSegmentationTransform(image_size=(96, 96), augment=False, normalize=True)
    out_img, out_mask = transform(image, mask)

    assert out_img.shape == (3, 96, 96)
    assert out_mask.shape == (1, 96, 96)
    assert set(torch.unique(out_mask).tolist()) == {0, 1, 3}


def test_per_instance_distance_map_separates_touching_cells() -> None:
    # Create two touching 11x11 square cells side by side with zero gap between them.
    inst = np.zeros((32, 32), dtype=np.int64)
    inst[10:21, 4:15] = 1  # center at (15, 9)
    inst[10:21, 15:26] = 2  # center at (15, 20), touching cell 1 along x=14/15

    dist_map = compute_instance_distance_map(inst)

    # Both cell centers reach 1.0, while the touching boundary pixels are strictly lower (< 0.5).
    assert dist_map[15, 9] == pytest.approx(1.0)
    assert dist_map[15, 20] == pytest.approx(1.0)
    assert dist_map[15, 14] < 0.5
    assert dist_map[15, 15] < 0.5


def test_dataloader_batch_shapes_and_ranges(tmp_path: Path) -> None:
    manifest = generate_synthetic_dataset(
        output_dir=tmp_path, num_plates=4, samples_per_plate=4, image_size=96, seed=99
    )
    records = load_manifest(manifest)
    train_recs, val_recs = group_train_val_split(records, val_ratio=0.25, seed=99)

    train_loader, val_loader = build_dataloaders(
        train_recs, val_recs, image_size=(96, 96), batch_size=4, num_workers=0, device_type="cpu"
    )

    batch = next(iter(train_loader))
    assert batch["image"].shape == (4, 3, 96, 96)
    assert batch["image"].dtype == torch.float32
    assert batch["mask"].shape == (4, 1, 96, 96)
    assert set(torch.unique(batch["mask"]).tolist()).issubset({0.0, 1.0})
    assert batch["dist_map"].shape == (4, 1, 96, 96)
    assert float(batch["dist_map"].min()) >= 0.0
    assert float(batch["dist_map"].max()) <= 1.0
    assert len(batch["sample_id"]) == 4

    val_ds = CellSegmentationDataset(val_recs)
    assert len(val_ds) == len(val_recs)
    assert next(iter(val_loader))["image"].shape[1:] == (3, 96, 96)


def test_stratified_three_way_group_split_covers_each_modality(tmp_path: Path) -> None:
    # Build 3 modalities x 10 groups each (each group has 2 images) to verify stratification.
    records: list[SampleRecord] = []
    for modality in ("brightfield_light", "fluorescence_dark", "histology_stained"):
        for group_idx in range(10):
            group_id = f"{modality}_slide_{group_idx}"
            for image_idx in range(2):
                records.append(
                    SampleRecord(
                        sample_id=f"{group_id}_img_{image_idx}",
                        group_id=group_id,
                        image_path=tmp_path / "dummy.png",
                        mask_path=tmp_path / "dummy_mask.png",
                        modality=modality,
                    )
                )

    train, val, test = group_train_val_test_split(
        records, val_ratio=0.2, test_ratio=0.2, seed=42
    )
    sets = [train, val, test]
    group_sets = [{r.group_id for r in split} for split in sets]

    # No group (slide) may appear in more than one split.
    assert group_sets[0].isdisjoint(group_sets[1])
    assert group_sets[0].isdisjoint(group_sets[2])
    assert group_sets[1].isdisjoint(group_sets[2])
    assert sum(len(split) for split in sets) == len(records)

    # Every modality must be represented in train, val, and held-out test.
    for split_records in sets:
        assert {r.modality for r in split_records} == {
            "brightfield_light",
            "fluorescence_dark",
            "histology_stained",
        }


def test_synthetic_three_way_split_uses_plates_without_leakage(tmp_path: Path) -> None:
    manifest = generate_synthetic_dataset(
        output_dir=tmp_path, num_plates=12, samples_per_plate=2, image_size=64, seed=42
    )
    records = load_manifest(manifest)
    assert {r.modality for r in records} == {"synthetic"}

    train, val, test = group_train_val_test_split(
        records, val_ratio=0.15, test_ratio=0.15, seed=42
    )
    train_groups = {r.group_id for r in train}
    val_groups = {r.group_id for r in val}
    test_groups = {r.group_id for r in test}
    assert train_groups and val_groups and test_groups
    assert (train_groups | val_groups | test_groups) == {r.group_id for r in records}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)
