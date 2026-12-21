"""Application 1: Biomedical cell / nuclei segmentation and instance counting.

Exports are resolved lazily (PEP 562) so importing the serving plugin or data helpers does
not require PyTorch. Training-only symbols still raise a clear import error if torch is absent.
"""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "DetectedCell": "coverslip.apps.cell_seg.metrics",
    "DualHeadSegmentationLoss": "coverslip.apps.cell_seg.losses",
    "ResNetUNet": "coverslip.apps.cell_seg.models",
    "ScratchUNet": "coverslip.apps.cell_seg.models",
    "SoftDiceLoss": "coverslip.apps.cell_seg.losses",
    "TrainConfig": "coverslip.apps.cell_seg.train",
    "compute_segmentation_metrics": "coverslip.apps.cell_seg.metrics",
    "count_parameters": "coverslip.apps.cell_seg.models",
    "extract_cell_instances": "coverslip.apps.cell_seg.metrics",
    "run_training": "coverslip.apps.cell_seg.train",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_EXPORTS[name])
    return getattr(module, name)
