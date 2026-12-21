"""Export trained cell_seg checkpoints to ONNX and verify PyTorch/ORT parity.

Why ONNX in production?
    Training needs PyTorch (~1-2 GB installed), but serving only needs the computation graph.
    ONNX Runtime CPU inference keeps the production Docker image lightweight (~300-500 MB)
    and avoids importing PyTorch in the API process at all.

Usage:
    uv run python -m coverslip.apps.cell_seg.export \
        --checkpoint artifacts/bbbc038_resnet/best.pt \
        --output artifacts/exported/resnet34_unet.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from coverslip.apps.cell_seg.constants import IMAGENET_MEAN, IMAGENET_STD
from coverslip.apps.cell_seg.models import ResNetUNet, ScratchUNet

DEFAULT_MODEL_IDS = {
    "scratch_unet": "cell-nuclei:scratch-unet-onnx-v1",
    "resnet_unet": "cell-nuclei:resnet34-onnx-v1",
}
DEFAULT_DISPLAY_NAMES = {
    "scratch_unet": "ScratchUNet (ONNX)",
    "resnet_unet": "ResNet34-UNet (ONNX)",
}


def sha256_file(path: str | Path) -> str:
    """Return hex SHA256 digest of a file (used for integrity and provenance)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Rebuild the exact architecture and load checkpoint weights (no network access)."""
    payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    model_name = payload["model_name"]
    if model_name == "scratch_unet":
        model = ScratchUNet(
            in_channels=3,
            out_channels=2,
            base_channels=int(payload.get("base_channels", 32)),
        )
    elif model_name == "resnet_unet":
        model = ResNetUNet(out_channels=2, pretrained=False)
    else:
        raise ValueError(f"Unsupported model_name in checkpoint: {model_name}")
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def verify_onnx_parity(
    model: torch.nn.Module,
    onnx_path: str | Path,
    input_size: tuple[int, int] = (256, 256),
    max_abs_diff_threshold: float = 1e-4,
    seed: int = 0,
) -> float:
    """Compare PyTorch and ONNX Runtime outputs on the same deterministic input tensor.

    Returns the maximum absolute difference and raises AssertionError if it exceeds threshold.
    """
    import onnxruntime as ort

    rng = np.random.default_rng(seed)
    dummy = rng.standard_normal((1, 3, input_size[0], input_size[1])).astype(np.float32)
    model.eval()
    with torch.inference_mode():
        torch_out = model(torch.from_numpy(dummy)).cpu().numpy()

    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    ort_out = session.run(None, {input_name: dummy})[0]

    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
    if not max_abs_diff < max_abs_diff_threshold:
        raise AssertionError(
            f"ONNX parity failed: max_abs_diff={max_abs_diff:.6g} "
            f">= {max_abs_diff_threshold:.6g}"
        )
    return max_abs_diff


def export_checkpoint_to_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    *,
    model_id: str | None = None,
    display_name: str | None = None,
    version: str = "v1",
    opset_version: int = 17,
) -> dict[str, Any]:
    """Export checkpoint -> dynamic-batch ONNX + sidecar `.meta.json`.

    Dynamic batch axis lets the serving layer batch requests later without re-exporting.
    """
    ckpt_path = Path(checkpoint_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model, payload = load_model_from_checkpoint(ckpt_path)
    model_name = payload["model_name"]
    input_size = tuple(int(v) for v in payload.get("image_size", [256, 256]))
    dummy = torch.randn(1, 3, input_size[0], input_size[1], dtype=torch.float32)

    with torch.inference_mode():
        torch.onnx.export(
            model,
            dummy,
            str(out_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=opset_version,
            do_constant_folding=True,
            dynamo=False,
        )

    max_abs_diff = verify_onnx_parity(model, out_path, input_size=input_size)

    meta = {
        "model_id": model_id or DEFAULT_MODEL_IDS[model_name],
        "display_name": display_name or DEFAULT_DISPLAY_NAMES[model_name],
        "version": version,
        "runtime": "onnxruntime",
        "task_type": "vision_segmentation",
        "description": (
            f"Cell/nuclei segmentation ({model_name}) exported from PyTorch to ONNX "
            "with dual heads: foreground mask + center distance map."
        ),
        "input_size": list(input_size),
        "norm_mean": list(IMAGENET_MEAN),
        "norm_std": list(IMAGENET_STD),
        "classes": ["background", "cell_nuclei"],
        "training_val_metrics": payload.get("val_metrics", {}),
        "source_checkpoint": ckpt_path.name,
        "source_model_name": model_name,
        "source_epoch": payload.get("epoch"),
        "opset_version": opset_version,
        "onnx_sha256": sha256_file(out_path),
        "parity_max_abs_diff": max_abs_diff,
        "size_bytes": out_path.stat().st_size,
    }
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export cell_seg checkpoint to ONNX.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--display-name", default=None)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    meta = export_checkpoint_to_onnx(
        args.checkpoint,
        args.output,
        model_id=args.model_id,
        display_name=args.display_name,
        version=args.version,
        opset_version=args.opset,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
