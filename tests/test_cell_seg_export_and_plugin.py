"""Tests for ONNX export parity and CellSegPlugin PyTorch/ONNX Runtime contracts."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from coverslip.apps.cell_seg.data.synthetic import generate_single_microscopy_sample
from coverslip.apps.cell_seg.export import export_checkpoint_to_onnx
from coverslip.apps.cell_seg.models import ResNetUNet, ScratchUNet
from coverslip.apps.cell_seg.plugin import CellSegPlugin
from coverslip.core.registry import ModelRegistry


def _make_image_bytes(size: int = 96, seed: int = 5) -> bytes:
    img, _ = generate_single_microscopy_sample(
        image_size=size, rng=np.random.default_rng(seed)
    )
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def scratch_onnx(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("export")
    model = ScratchUNet(in_channels=3, out_channels=2, base_channels=8)
    ckpt = root / "scratch.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": "scratch_unet",
            "base_channels": 8,
            "image_size": [64, 64],
            "epoch": 1,
            "val_metrics": {"dice": 0.9},
        },
        ckpt,
    )
    onnx_path = root / "scratch_unet.onnx"
    export_checkpoint_to_onnx(ckpt, onnx_path)
    return ckpt, onnx_path


def test_onnx_export_parity_scratch_and_resnet(tmp_path: Path) -> None:
    # ScratchUNet export already exercised by fixture; verify ResNetUNet(pretrained=False) too.
    for model_name, model, extra in [
        ("scratch_unet", ScratchUNet(base_channels=4), {"base_channels": 4}),
        ("resnet_unet", ResNetUNet(out_channels=2, pretrained=False), {}),
    ]:
        ckpt = tmp_path / f"{model_name}.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_name": model_name,
                "image_size": [64, 64],
                "epoch": 1,
                "val_metrics": {"dice": 0.5},
                **extra,
            },
            ckpt,
        )
        out = tmp_path / f"{model_name}.onnx"
        meta = export_checkpoint_to_onnx(
            ckpt, out, model_id=f"cell-nuclei:{model_name}-onnx-v1"
        )
        assert out.is_file()
        assert out.with_suffix(".meta.json").is_file()
        assert meta["parity_max_abs_diff"] < 1e-4
        assert meta["onnx_sha256"]


@pytest.mark.parametrize("runtime", ["pytorch", "onnxruntime"])
def test_plugin_contract_registry_and_overlays(
    runtime: str, scratch_onnx: tuple[Path, Path]
) -> None:
    ckpt, onnx_path = scratch_onnx
    weights = onnx_path if runtime == "onnxruntime" else ckpt
    plugin = CellSegPlugin(weights, runtime=runtime)
    registry = ModelRegistry()
    registry.register(plugin)
    assert not registry.is_ready()
    registry.load_all()
    assert registry.is_ready()
    assert plugin.is_ready()

    out = plugin.predict(_make_image_bytes(), mask_threshold=0.5)
    assert out.model_id == plugin.metadata.model_id
    assert out.task_type == "vision_segmentation"
    for key in (
        "cell_count",
        "mean_area_px",
        "median_area_px",
        "mean_circularity",
        "foreground_ratio",
        "image_width",
        "image_height",
        "cells",
    ):
        assert key in out.summary
    assert out.summary["image_width"] == 96
    assert out.summary["image_height"] == 96
    assert all(v > 0 for v in out.timings_ms.values())
    assert 0.0 <= out.confidence_mean <= 1.0
    assert 0.0 <= out.uncertainty_mean <= 1.0
    assert set(out.overlays) == {
        "mask_overlay_png",
        "instance_overlay_png",
        "uncertainty_heatmap_png",
    }
    for encoded in out.overlays.values():
        decoded = base64.b64decode(encoded)
        with Image.open(io.BytesIO(decoded)) as im:
            assert im.format == "PNG"
            im.verify()


def test_plugin_threshold_changes_output_and_input_validation(
    scratch_onnx: tuple[Path, Path],
) -> None:
    _, onnx_path = scratch_onnx
    plugin = CellSegPlugin(onnx_path, runtime="onnxruntime")
    plugin.load()
    image_bytes = _make_image_bytes()

    low = plugin.predict(image_bytes, mask_threshold=0.05, min_cell_area=1)
    high = plugin.predict(image_bytes, mask_threshold=0.95, min_cell_area=1)
    assert low.summary["foreground_ratio"] >= high.summary["foreground_ratio"]

    with pytest.raises(ValueError, match="Empty"):
        plugin.predict(b"")
    with pytest.raises(ValueError, match="Invalid|corrupted"):
        plugin.predict(b"not-an-image")
    # Oversized dimensions: 5000px side exceeds guardrail (uses tiny compressed PNG).
    big = Image.new("RGB", (4200, 16), color=(10, 20, 30))
    buf = io.BytesIO()
    big.save(buf, format="PNG")
    with pytest.raises(ValueError, match="exceed|dimensions"):
        plugin.predict(buf.getvalue())
    with pytest.raises(ValueError):
        plugin.predict(image_bytes, mask_threshold=1.5)
