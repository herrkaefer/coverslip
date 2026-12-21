"""Torch-free constants shared by training transforms and lightweight serving plugins."""

from __future__ import annotations

# Standard ImageNet channel statistics (mean/std) used for normalized RGB inputs.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
