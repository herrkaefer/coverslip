"""Placeholder plugin showing how a coin-counting model registers into Coverslip."""

from __future__ import annotations

from typing import Any

from coverslip.core import BaseModelPlugin, ModelMetadata, PredictionOutput


class CoinCountPlugin(BaseModelPlugin):
    """Stub plugin for future US coin segmentation & denomination value counting."""

    def __init__(self, version: str = "v0-placeholder") -> None:
        self.metadata = ModelMetadata(
            model_id=f"coin-count:{version}",
            task_type="vision_segmentation",
            display_name="US Coin Counter (Planned)",
            version=version,
            runtime="pytorch",
            description="Placeholder plugin for tabletop US coin segmentation and value sum.",
            input_size=(256, 256),
            classes=("background", "penny", "nickel", "dime", "quarter"),
        )

    def load(self) -> None:
        raise NotImplementedError("CoinCountPlugin weights and training pipeline not yet built.")

    def predict(self, raw_input: bytes, **options: Any) -> PredictionOutput:
        raise NotImplementedError("CoinCountPlugin inference not yet implemented.")
