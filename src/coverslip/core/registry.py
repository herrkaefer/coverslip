"""Pluggable Model Registry contracts.

Any vision or 2D-signal model (cell segmentation, coin counting, spectrograms, etc.)
can plug into the same FastAPI serving, SQL telemetry, and Web UI infrastructure by
implementing `BaseModelPlugin` and registering itself in `ModelRegistry`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelMetadata:
    """Immutable identity and capabilities of a registered model version."""

    model_id: str  # Unique key, e.g. "cell-nuclei:unet-v1"
    task_type: str  # Drives UI & API rendering, e.g. "vision_segmentation"
    display_name: str
    version: str
    runtime: str  # e.g. "pytorch", "onnxruntime"
    description: str
    input_size: tuple[int, int]  # (height, width)
    classes: tuple[str, ...]
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PredictionOutput:
    """Task-agnostic structured prediction envelope returned by every plugin."""

    model_id: str
    task_type: str
    summary: dict[str, Any]  # Domain metrics, e.g. {"object_count": 42, "mean_area_px": 310.5}
    confidence_mean: float
    uncertainty_mean: float
    timings_ms: dict[str, float]  # {"preprocess": ..., "inference": ..., "postprocess": ...}
    overlays: dict[str, Any] = field(default_factory=dict)  # Masks, heatmaps, boxes, etc.
    warnings: list[str] = field(default_factory=list)


class BaseModelPlugin(ABC):
    """Interface every pluggable model must implement."""

    metadata: ModelMetadata
    is_loaded: bool = False

    @abstractmethod
    def load(self) -> None:
        """Load weights/session into memory once at startup or on demand."""

    @abstractmethod
    def predict(self, raw_input: bytes, **options: Any) -> PredictionOutput:
        """Run synchronous preprocess -> inference -> postprocess.

        Note: Kept synchronous on purpose! CPU/GPU inference is compute-bound, so the
        async FastAPI layer runs this inside a dedicated worker/threadpool executor
        to avoid blocking the asyncio event loop.
        """


class ModelRegistry:
    """In-memory registry of model plugins, supporting multi-version coexistence."""

    def __init__(self) -> None:
        self._plugins: dict[str, BaseModelPlugin] = {}

    def register(self, plugin: BaseModelPlugin, *, overwrite: bool = False) -> None:
        model_id = plugin.metadata.model_id
        if model_id in self._plugins and not overwrite:
            raise ValueError(f"Model '{model_id}' is already registered.")
        self._plugins[model_id] = plugin

    def get(self, model_id: str) -> BaseModelPlugin:
        if model_id not in self._plugins:
            available = ", ".join(sorted(self._plugins)) or "<none>"
            raise KeyError(f"Unknown model_id '{model_id}'. Registered: {available}")
        return self._plugins[model_id]

    def list_metadata(self, task_type: str | None = None) -> list[ModelMetadata]:
        items = [p.metadata for p in self._plugins.values()]
        if task_type is not None:
            items = [m for m in items if m.task_type == task_type]
        return sorted(items, key=lambda m: m.model_id)

    def load_all(self) -> None:
        for plugin in self._plugins.values():
            if not plugin.is_loaded:
                plugin.load()

    def is_ready(self) -> bool:
        return bool(self._plugins) and all(p.is_loaded for p in self._plugins.values())
