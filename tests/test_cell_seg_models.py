"""Stage 2 tests: ScratchUNet, ResNetUNet, SoftDice/DualHead loss, and instance extraction."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from coverslip.apps.cell_seg import (
    DualHeadSegmentationLoss,
    ResNetUNet,
    ScratchUNet,
    SoftDiceLoss,
    compute_segmentation_metrics,
    count_parameters,
    extract_cell_instances,
)
from coverslip.apps.cell_seg.data import compute_instance_distance_map


@pytest.mark.parametrize("hw", [(128, 128), (130, 130)])
def test_scratch_unet_handles_even_and_odd_resolutions(hw: tuple[int, int]) -> None:
    model = ScratchUNet(in_channels=3, out_channels=2, base_channels=16)
    x = torch.randn(2, 3, hw[0], hw[1])
    y = model(x)
    assert y.shape == (2, 2, hw[0], hw[1])


def test_resnet_unet_forward_and_encoder_freeze_toggle() -> None:
    # Use pretrained=False in unit tests so CI runs offline in milliseconds.
    model = ResNetUNet(out_channels=2, pretrained=False)
    x = torch.randn(2, 3, 128, 128)
    y = model(x)
    assert y.shape == (2, 2, 128, 128)

    full_counts = count_parameters(model)
    assert full_counts["trainable"] == full_counts["total"]

    model.freeze_encoder()
    frozen_counts = count_parameters(model)
    assert 0 < frozen_counts["trainable"] < frozen_counts["total"]

    model.unfreeze_encoder()
    assert count_parameters(model)["trainable"] == full_counts["total"]


def test_soft_dice_loss_extremes_and_empty_mask_stability() -> None:
    loss_fn = SoftDiceLoss()
    target = torch.zeros(2, 1, 16, 16)
    target[:, :, 4:10, 4:10] = 1.0

    # Strongly confident correct logits (+10 on fg, -10 on bg) -> loss close to 0.
    good_logits = torch.where(target > 0.5, torch.tensor(10.0), torch.tensor(-10.0))
    assert float(loss_fn(good_logits, target)) < 0.01

    # Inverted logits -> loss close to 1.
    bad_logits = -good_logits
    assert float(loss_fn(bad_logits, target)) > 0.99

    # Empty mask (all zeros) must remain finite (no 0/0 NaN).
    empty_target = torch.zeros(2, 1, 16, 16)
    empty_loss = loss_fn(torch.full_like(empty_target, -5.0), empty_target)
    assert torch.isfinite(empty_loss)


def test_dual_head_loss_backprop_updates_all_parameters() -> None:
    model = ScratchUNet(base_channels=8, dropout=0.0)
    criterion = DualHeadSegmentationLoss()

    x = torch.randn(2, 3, 64, 64)
    target_mask = (torch.rand(2, 1, 64, 64) > 0.7).to(torch.float32)
    target_dist = torch.rand(2, 1, 64, 64) * target_mask

    logits = model(x)
    loss, breakdown = criterion(logits, target_mask, target_dist)
    assert torch.isfinite(loss)
    assert set(breakdown) == {"total", "bce", "dice", "dist"}

    # Backward pass: verify every trainable parameter receives a finite gradient.
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"


def test_metrics_and_watershed_split_touching_cells() -> None:
    # Build ground truth with 2 touching circular/square cells and verify instance extraction.
    inst = np.zeros((48, 48), dtype=np.int64)
    inst[14:30, 8:24] = 1
    inst[14:30, 24:40] = 2  # directly touching cell 1 along x=23/24

    mask_prob = (inst > 0).astype(np.float32)
    dist_prob = compute_instance_distance_map(inst)

    # Naive connected components on mask_prob alone would count only 1 blob!
    # Our distance-peak instance extractor must split them back into 2 distinct cells.
    pred_inst, cells = extract_cell_instances(mask_prob, dist_prob, min_peak_distance=7)
    assert len(cells) == 2
    assert int(pred_inst.max()) == 2

    # Check segmentation metric helper on near-perfect logits.
    target_t = torch.from_numpy(mask_prob).unsqueeze(0).unsqueeze(0)
    logits_t = torch.where(target_t > 0.5, torch.tensor(6.0), torch.tensor(-6.0))
    scores = compute_segmentation_metrics(logits_t, target_t)
    assert scores["dice"] == pytest.approx(1.0, abs=1e-4)
    assert scores["iou"] == pytest.approx(1.0, abs=1e-4)


def test_detected_cell_circularity_and_bbox() -> None:
    # Circle-like disc -> high circularity near 1.0; thin rectangle -> much lower circularity.
    yy, xx = np.mgrid[0:64, 0:64]
    disc = ((yy - 24) ** 2 + (xx - 24) ** 2) <= 12**2
    rect = np.zeros((64, 64), dtype=bool)
    rect[54:58, 8:56] = True

    mask_prob = np.zeros((64, 64), dtype=np.float32)
    mask_prob[disc] = 0.9
    mask_prob[rect] = 0.9
    dist_prob = compute_instance_distance_map(
        np.where(disc, 1, np.where(rect, 2, 0)).astype(np.int64)
    )
    _, cells = extract_cell_instances(
        mask_prob, dist_prob, min_peak_distance=5, min_cell_area=16
    )
    # Disc has ~450 px, thin rectangle has 4*48 = 192 px.
    disc_cell = max(cells, key=lambda c: c.area_px)
    rect_cell = min(cells, key=lambda c: c.area_px)
    assert disc_cell.circularity > 0.85
    assert rect_cell.circularity < 0.5
    assert 0.0 <= disc_cell.circularity <= 1.0
    y0, x0, y1, x1 = disc_cell.bbox
    assert (y0, x0, y1, x1) == (12, 12, 37, 37)
