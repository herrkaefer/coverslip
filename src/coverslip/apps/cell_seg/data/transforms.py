"""Synchronized image + instance-mask transforms for segmentation training & validation.

Key Computer Vision invariants enforced here:
1. Spatial transforms (flip, rotate, resize) MUST apply the exact same parameters to both
   `image` and `instance_mask`.
2. Resizing an `image` uses BILINEAR interpolation, while resizing an `instance_mask` MUST
   use NEAREST interpolation — bilinear would blend integer IDs (e.g. 1 and 3 -> fake ID 2).
3. Photometric augmentations (brightness, contrast, Gaussian noise) apply ONLY to `image`,
   never to `instance_mask`.
"""

from __future__ import annotations

import random

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from coverslip.apps.cell_seg.constants import IMAGENET_MEAN, IMAGENET_STD


class JointSegmentationTransform:
    """Applies paired spatial transforms to (image, instance_mask) and photometric jitter to image.

    Expected input tensors:
        image: float32 tensor of shape (3, H, W) in [0.0, 1.0].
        instance_mask: int64 tensor of shape (1, H, W) with integer IDs (0 = bg, 1..N = cells).
    """

    def __init__(
        self,
        image_size: tuple[int, int] = (256, 256),
        augment: bool = True,
        normalize: bool = True,
    ) -> None:
        self.image_size = image_size
        self.augment = augment
        self.normalize = normalize

    def __call__(
        self, image: torch.Tensor, instance_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 1) Resize to target (H, W) with different interpolation modes for image vs. integer mask.
        target_h, target_w = self.image_size
        if image.shape[-2:] != (target_h, target_w):
            image = TF.resize(
                image,
                [target_h, target_w],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
            instance_mask = TF.resize(
                instance_mask,
                [target_h, target_w],
                interpolation=InterpolationMode.NEAREST,
            )

        if self.augment:
            # 2) Synchronized geometric augmentations (microscopy has full rotational symmetry!).
            if random.random() < 0.5:
                image = TF.hflip(image)
                instance_mask = TF.hflip(instance_mask)

            if random.random() < 0.5:
                image = TF.vflip(image)
                instance_mask = TF.vflip(instance_mask)

            # Random 0/90/180/270 deg rotation — exact pixel mapping, no interpolation blur.
            k = random.randint(0, 3)
            if k > 0:
                image = torch.rot90(image, k=k, dims=(-2, -1))
                instance_mask = torch.rot90(instance_mask, k=k, dims=(-2, -1))

            # 3) Image-only photometric augmentations (simulates staining/exposure variation).
            brightness_factor = random.uniform(0.85, 1.15)
            contrast_factor = random.uniform(0.85, 1.15)
            image = TF.adjust_brightness(image, brightness_factor)
            image = TF.adjust_contrast(image, contrast_factor)

            # Mild additive Gaussian sensor noise (clamped back to [0, 1] before normalization).
            if random.random() < 0.5:
                noise_std = random.uniform(0.005, 0.025)
                image = torch.clamp(image + torch.randn_like(image) * noise_std, 0.0, 1.0)

        # 4) Channel-wise standardization: (x - mean) / std.
        if self.normalize:
            image = TF.normalize(image, mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD))

        # Ensure contiguous memory layout before feeding into Conv2d kernels.
        return image.contiguous(), instance_mask.contiguous()
