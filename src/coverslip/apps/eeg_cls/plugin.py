"""Placeholder plugin showing how an EEG/biosignal model registers into Coverslip."""

from __future__ import annotations

from typing import Any

from coverslip.core import BaseModelPlugin, ModelMetadata, PredictionOutput


class EEGClassifierPlugin(BaseModelPlugin):
    """Stub plugin for future 2D EEG/biosignal spectrogram classification."""

    def __init__(self, version: str = "v0-placeholder") -> None:
        self.metadata = ModelMetadata(
            model_id=f"eeg-cls:{version}",
            task_type="signal_classification",
            display_name="EEG 2D Spectrogram Classifier (Planned)",
            version=version,
            runtime="pytorch",
            description="Placeholder plugin for multi-channel EEG time-frequency classification.",
            input_size=(64, 128),
            classes=("rest", "left_hand", "right_hand"),
        )

    def load(self) -> None:
        raise NotImplementedError(
            "EEGClassifierPlugin weights and training pipeline not yet built."
        )

    def predict(self, raw_input: bytes, **options: Any) -> PredictionOutput:
        raise NotImplementedError("EEGClassifierPlugin inference not yet implemented.")
