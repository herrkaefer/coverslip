"""Segmentation loss functions for imbalanced biomedical masks and touching-cell distance maps.

Why combine BCEWithLogitsLoss + SoftDiceLoss?
1. Class imbalance: in microscopy images, 80-95% of pixels can be background. Plain pixel
   accuracy (or pure BCE) can look good while missing small nuclei.
2. SoftDiceLoss directly optimizes region overlap (F1 / Dice score), regardless of how small
   the foreground ratio is.
3. BCEWithLogitsLoss provides smooth, well-behaved per-pixel gradients early in training AND
   fuses sigmoid + log inside one numerically stable op (avoids log(0) -> NaN overflow!).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SoftDiceLoss(nn.Module):
    """Differentiable Soft Dice loss operating on raw logits (before sigmoid).

    Dice coefficient for two sets A, B is:  2 * |A ∩ B| / (|A| + |B|).
    Soft Dice replaces hard binary predictions with probabilities p = sigmoid(logits) so
    gradients can flow smoothly during backpropagation (`loss.backward()`).
    """

    def __init__(self, smooth: float = 1e-5) -> None:
        super().__init__()
        # Small constant added to numerator & denominator prevents 0/0 = NaN on empty masks.
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits, targets: shape (B, 1, H, W). Convert raw logits -> probabilities in (0, 1).
        probs = torch.sigmoid(logits)

        # Flatten spatial dims per image: (B, 1, H, W) -> (B, H*W) so each image is scored equally.
        probs_flat = probs.flatten(start_dim=1)
        targets_flat = targets.flatten(start_dim=1)

        intersection = (probs_flat * targets_flat).sum(dim=1)  # (B,)
        denom = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)  # (B,)
        dice_per_image = (2.0 * intersection + self.smooth) / (denom + self.smooth)

        # Loss = 1 - Dice (0.0 means perfect overlap, 1.0 means zero overlap).
        return (1.0 - dice_per_image).mean()


class DualHeadSegmentationLoss(nn.Module):
    """Multi-task loss for our 2-channel U-Net output: [mask_logits, dist_logits].

    Total loss = bce_weight * BCEWithLogits(mask)
               + dice_weight * SoftDice(mask)
               + dist_weight * SmoothL1(sigmoid(dist_logits), dist_map)
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        dist_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.dist_weight = dist_weight

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss()
        # SmoothL1 (Huber) loss is gentler on outlier pixels than raw MSE while staying smooth at 0.
        self.dist_loss = nn.SmoothL1Loss(beta=0.1)

    def forward(
        self,
        logits: torch.Tensor,
        target_mask: torch.Tensor,
        target_dist: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Slice the 2-channel output keeping the channel dim: (B, 2, H, W) -> two (B, 1, H, W).
        mask_logits = logits[:, 0:1, :, :]
        dist_logits = logits[:, 1:2, :, :]

        loss_bce = self.bce(mask_logits, target_mask)
        loss_dice = self.dice(mask_logits, target_mask)
        # Distance target lies in [0, 1], so pass dist_logits through sigmoid before SmoothL1.
        loss_dist = self.dist_loss(torch.sigmoid(dist_logits), target_dist)

        total = (
            self.bce_weight * loss_bce
            + self.dice_weight * loss_dice
            + self.dist_weight * loss_dist
        )

        # IMPORTANT PyTorch habit: ALWAYS `.detach().item()` before storing metrics for logging!
        # Storing raw tensors keeps the entire autograd computation graph alive -> GPU OOM leak!
        breakdown = {
            "total": float(total.detach().item()),
            "bce": float(loss_bce.detach().item()),
            "dice": float(loss_dice.detach().item()),
            "dist": float(loss_dist.detach().item()),
        }
        return total, breakdown
