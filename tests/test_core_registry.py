"""Stage 0 smoke tests for device selection, seeding, and pluggable model registry."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from coverslip.core import (
    BaseModelPlugin,
    ModelMetadata,
    ModelRegistry,
    PredictionOutput,
    get_device,
    seed_everything,
)


class DummyPlugin(BaseModelPlugin):
    def __init__(self, model_id: str = "dummy:v1") -> None:
        self.metadata = ModelMetadata(
            model_id=model_id,
            task_type="vision_segmentation",
            display_name="Dummy Segmentation",
            version="v1",
            runtime="pytorch",
            description="Minimal test plugin.",
            input_size=(64, 64),
            classes=("background", "foreground"),
        )

    def load(self) -> None:
        self.is_loaded = True

    def predict(self, raw_input: bytes, **options: Any) -> PredictionOutput:
        return PredictionOutput(
            model_id=self.metadata.model_id,
            task_type=self.metadata.task_type,
            summary={"bytes_received": len(raw_input)},
            confidence_mean=0.95,
            uncertainty_mean=0.05,
            timings_ms={"preprocess": 0.1, "inference": 0.5, "postprocess": 0.1},
        )


def test_seed_everything_makes_cpu_tensors_reproducible() -> None:
    seed_everything(123)
    a = torch.randn(4, 4)
    seed_everything(123)
    b = torch.randn(4, 4)
    assert torch.equal(a, b)


def test_get_device_explicit_override() -> None:
    assert get_device("cpu") == torch.device("cpu")


def test_registry_lifecycle_and_duplicate_guard() -> None:
    registry = ModelRegistry()
    assert not registry.is_ready()

    plugin = DummyPlugin()
    registry.register(plugin)
    assert not registry.is_ready()

    with pytest.raises(ValueError, match="already registered"):
        registry.register(DummyPlugin())

    registry.load_all()
    assert registry.is_ready()

    out = registry.get("dummy:v1").predict(b"abc")
    assert out.summary["bytes_received"] == 3
