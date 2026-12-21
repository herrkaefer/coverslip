"""Device management and reproducibility helpers for PyTorch workloads.

Torch is imported lazily inside functions so lightweight ONNX-only serving processes can
import `coverslip.core` without installing or loading PyTorch.
"""

from __future__ import annotations

import os
import random
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch


def get_device(preferred: str | None = None) -> torch.device:
    """Resolve the best available PyTorch compute device.

    Priority when `preferred` is None: CUDA -> Apple MPS -> CPU.
    Passing an explicit device (e.g. "cpu" in CI tests) always overrides auto-detection.
    """
    import torch

    if preferred is not None:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments.

    Note: Setting `deterministic=True` forces deterministic algorithms where supported,
    which helps debugging/testing but can reduce GPU/MPS throughput or fail on ops
    without a deterministic kernel.
    """
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if (
        hasattr(torch, "mps")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        torch.mps.manual_seed(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
