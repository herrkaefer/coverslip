"""Core platform abstractions: device selection, seeding, and pluggable model registry."""

from coverslip.core.device import get_device, seed_everything
from coverslip.core.registry import (
    BaseModelPlugin,
    ModelMetadata,
    ModelRegistry,
    PredictionOutput,
)

__all__ = [
    "BaseModelPlugin",
    "ModelMetadata",
    "ModelRegistry",
    "PredictionOutput",
    "get_device",
    "seed_everything",
]
