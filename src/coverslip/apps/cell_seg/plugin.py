"""Cell segmentation inference plugin supporting PyTorch and ONNX Runtime backends.

Design goals:
1. Same `BaseModelPlugin` contract as every other Coverslip app; `predict()` is synchronous
   because inference is compute-heavy and the FastAPI layer offloads it to a thread pool.
2. Production runtime (`onnxruntime`) never imports `torch` — all torch imports are lazy,
   so the lightweight Docker serving image can omit PyTorch entirely.
3. Complete pipeline: strict input validation -> resize + ImageNet normalize -> dual-head
   inference -> probability upsampling -> touching-cell separation -> PNG overlays/base64.
"""

from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from coverslip.apps.cell_seg.constants import IMAGENET_MEAN, IMAGENET_STD
from coverslip.apps.cell_seg.metrics import extract_cell_instances
from coverslip.core.registry import BaseModelPlugin, ModelMetadata, PredictionOutput

# Guardrails against decompression bombs / malformed uploads in the public demo.
MAX_IMAGE_PIXELS = 4096 * 4096
MAX_IMAGE_SIDE = 4096
SUPPORTED_FORMATS = {"PNG", "JPEG", "TIFF", "BMP", "WEBP"}

_PALETTE = [
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
]


def _b64_png(array: np.ndarray) -> str:
    """Encode an RGB uint8 numpy array as base64 PNG string."""
    buffer = io.BytesIO()
    Image.fromarray(array.astype(np.uint8)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _resize_prob(prob: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Resize a float32 probability map back to original image resolution (bilinear)."""
    pil = Image.fromarray(prob.astype(np.float32))
    pil = pil.resize((size_hw[1], size_hw[0]), resample=Image.BILINEAR)
    return np.asarray(pil, dtype=np.float32)


def _uncertainty_heatmap_rgb(uncertainty: np.ndarray) -> np.ndarray:
    """Map uncertainty in [0, 1] to a simple blue-cyan-yellow-red instrument colormap."""
    u = np.clip(uncertainty, 0.0, 1.0)
    r = np.clip(1.5 * u - 0.25, 0.0, 1.0)
    g = np.clip(1.5 - abs(4.0 * u - 2.0) * 0.55, 0.0, 1.0)
    b = np.clip(1.0 - 1.6 * u, 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


class CellSegPlugin(BaseModelPlugin):
    """Cell/nuclei segmentation plugin (mask + distance map) for PyTorch or ONNX Runtime."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        runtime: str = "onnxruntime",
        model_id: str | None = None,
        display_name: str | None = None,
        version: str = "v1",
        task_type: str = "vision_segmentation",
        description: str | None = None,
        input_size: tuple[int, int] = (256, 256),
        norm_mean: tuple[float, float, float] = IMAGENET_MEAN,
        norm_std: tuple[float, float, float] = IMAGENET_STD,
        threads: int = 2,
        meta_path: str | Path | None = None,
    ) -> None:
        if runtime not in {"pytorch", "onnxruntime"}:
            raise ValueError(f"Unsupported runtime: {runtime}")

        self.weights_path = Path(weights_path)
        self.runtime = runtime
        self.threads = max(1, int(threads))
        self.norm_mean = np.asarray(norm_mean, dtype=np.float32).reshape(1, 1, 3)
        self.norm_std = np.asarray(norm_std, dtype=np.float32).reshape(1, 1, 3)

        # Load sidecar metadata if present so model identity/metrics stay in sync with export.
        meta: dict[str, Any] = {}
        sidecar = Path(meta_path) if meta_path is not None else self.weights_path.with_suffix(
            ".meta.json"
        )
        if sidecar.is_file():
            meta = json.loads(sidecar.read_text(encoding="utf-8"))

        resolved_id = model_id or meta.get("model_id") or f"cell-nuclei:{self.weights_path.stem}"
        resolved_version = version if version != "v1" else meta.get("version", version)
        resolved_input = meta.get("input_size") or list(input_size)
        self.metadata = ModelMetadata(
            model_id=resolved_id,
            task_type=meta.get("task_type", task_type),
            display_name=display_name
            or meta.get("display_name")
            or f"CellSeg ({self.weights_path.stem})",
            version=resolved_version,
            runtime=runtime,
            description=description or meta.get("description", "Cell nuclei segmentation."),
            input_size=(int(resolved_input[0]), int(resolved_input[1])),
            classes=tuple(meta.get("classes", ("background", "cell_nuclei"))),
            extra={
                "training_val_metrics": meta.get("training_val_metrics", {}),
                "parity_max_abs_diff": meta.get("parity_max_abs_diff"),
                "onnx_sha256": meta.get("onnx_sha256"),
                "weights_file": self.weights_path.name,
            },
        )
        self.meta = meta
        self.is_loaded = False
        self._model: Any = None
        self._session: Any = None
        self._input_name: str = ""
        self._output_name: str = ""

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Weights file not found: {self.weights_path}")

        if self.runtime == "onnxruntime":
            # Lazy import: production image installs onnxruntime but NOT torch.
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(self.weights_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name
            self._output_name = self._session.get_outputs()[0].name
        else:
            import torch

            from coverslip.apps.cell_seg.export import load_model_from_checkpoint

            model, payload = load_model_from_checkpoint(self.weights_path)
            self._model = model
            self._torch = torch
            self._source_model_name = payload.get("model_name")
            # Keep metadata input_size aligned with the checkpoint's training resolution.
            ckpt_size = payload.get("image_size")
            if ckpt_size:
                self.metadata = replace(
                    self.metadata,
                    input_size=(int(ckpt_size[0]), int(ckpt_size[1])),
                    extra={
                        **self.metadata.extra,
                        "source_model_name": payload.get("model_name"),
                        "source_epoch": payload.get("epoch"),
                    },
                )

        self.is_loaded = True

    def is_ready(self) -> bool:
        return bool(self.is_loaded)

    # ------------------------------------------------------------------ predict
    def _validate_and_preprocess(
        self, raw_input: bytes
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
        """Validate raw upload bytes, return normalized input tensor + original RGB + size."""
        if not isinstance(raw_input, (bytes, bytearray)):
            raise ValueError("Input must be raw image bytes.")
        if len(raw_input) == 0:
            raise ValueError("Empty image upload (0 bytes).")

        try:
            with Image.open(io.BytesIO(raw_input)) as probe:
                if probe.format not in SUPPORTED_FORMATS:
                    raise ValueError(
                        f"Unsupported image format '{probe.format}'. "
                        f"Expected one of {sorted(SUPPORTED_FORMATS)}."
                    )
                width, height = probe.size
                probe.verify()
        except ValueError:
            raise
        except Exception as exc:  # PIL raises several format-specific exceptions.
            raise ValueError(f"Invalid or corrupted image bytes: {exc}") from exc

        if width <= 0 or height <= 0:
            raise ValueError("Image has invalid dimensions.")
        if width > MAX_IMAGE_SIDE or height > MAX_IMAGE_SIDE:
            raise ValueError(
                f"Image dimensions {width}x{height} exceed max side {MAX_IMAGE_SIDE}px."
            )
        if width * height > MAX_IMAGE_PIXELS:
            raise ValueError(
                f"Image pixel count {width * height} exceeds limit {MAX_IMAGE_PIXELS}."
            )

        try:
            with Image.open(io.BytesIO(raw_input)) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        except Exception as exc:
            raise ValueError(f"Could not decode image: {exc}") from exc

        orig_h, orig_w = rgb.shape[:2]
        target_h, target_w = self.metadata.input_size
        resized = Image.fromarray(rgb).resize(
            (target_w, target_h), resample=Image.BILINEAR
        )
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - self.norm_mean) / self.norm_std
        chw = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
        return chw, rgb, (orig_h, orig_w)

    def _infer_logits(self, chw: np.ndarray) -> np.ndarray:
        """Run backend forward pass and return raw logits shaped (1, 2, H, W)."""
        if self.runtime == "onnxruntime":
            return np.asarray(
                self._session.run([self._output_name], {self._input_name: chw})[0]
            )
        with self._torch.inference_mode():
            return self._model(self._torch.from_numpy(chw)).cpu().numpy()

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    def _build_overlays(
        self,
        rgb: np.ndarray,
        mask_prob: np.ndarray,
        instance_map: np.ndarray,
        cells: list[Any],
        uncertainty: np.ndarray,
        mask_threshold: float,
    ) -> dict[str, str]:
        """Create 3 base64 PNG overlays: mask, instance outlines+IDs, uncertainty heatmap."""
        base = rgb.astype(np.float32)
        foreground = mask_prob >= mask_threshold

        # 1) Semi-transparent foreground mask (green where predicted cell).
        mask_overlay = base.copy()
        mask_overlay[foreground] = (
            mask_overlay[foreground] * 0.55 + np.array([40, 220, 120], dtype=np.float32) * 0.45
        )
        mask_png = _b64_png(mask_overlay)

        # 2) Colored instance outlines + centroid cell IDs.
        inst_overlay = base.copy()
        for cell_id in np.unique(instance_map):
            if cell_id == 0:
                continue
            color = np.array(_PALETTE[(int(cell_id) - 1) % len(_PALETTE)], dtype=np.float32)
            region = instance_map == cell_id
            inst_overlay[region] = inst_overlay[region] * 0.65 + color * 0.35
            boundary = region & ~ndimage.binary_erosion(region)
            inst_overlay[boundary] = color
        inst_img = Image.fromarray(np.clip(inst_overlay, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(inst_img)
        for cell in cells:
            draw.text(
                (int(round(cell.centroid_x)) + 2, int(round(cell.centroid_y)) + 2),
                str(cell.cell_id),
                fill=(255, 255, 255),
            )
        buf = io.BytesIO()
        inst_img.save(buf, format="PNG")
        instance_png = base64.b64encode(buf.getvalue()).decode("ascii")

        # 3) Uncertainty heatmap blended with original image.
        heat = _uncertainty_heatmap_rgb(uncertainty).astype(np.float32)
        blended = base * 0.45 + heat * 0.55
        uncertainty_png = _b64_png(blended)

        return {
            "mask_overlay_png": mask_png,
            "instance_overlay_png": instance_png,
            "uncertainty_heatmap_png": uncertainty_png,
        }

    def predict(self, raw_input: bytes, **options: Any) -> PredictionOutput:
        if not self.is_loaded:
            raise RuntimeError("CellSegPlugin is not loaded; call load() first.")

        mask_threshold = float(options.get("mask_threshold", 0.5))
        peak_threshold = float(options.get("peak_threshold", 0.35))
        min_cell_area = int(options.get("min_cell_area", 16))
        min_peak_distance = int(options.get("min_peak_distance", 7))
        if not 0.0 < mask_threshold < 1.0:
            raise ValueError("mask_threshold must be in (0, 1).")
        if not 0.0 <= peak_threshold <= 1.0:
            raise ValueError("peak_threshold must be in [0, 1].")
        if min_cell_area < 1:
            raise ValueError("min_cell_area must be >= 1.")

        t_start = time.perf_counter()
        t0 = time.perf_counter()
        chw, rgb, (orig_h, orig_w) = self._validate_and_preprocess(raw_input)
        preprocess_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        logits = self._infer_logits(chw)
        if logits.ndim != 4 or logits.shape[1] != 2:
            raise RuntimeError(f"Unexpected model output shape: {logits.shape}")
        probs = self._sigmoid(logits[0])
        mask_prob_small = probs[0]
        dist_prob_small = probs[1]
        mask_prob = _resize_prob(mask_prob_small, (orig_h, orig_w))
        dist_prob = _resize_prob(dist_prob_small, (orig_h, orig_w))
        inference_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        instance_map, cells = extract_cell_instances(
            mask_prob=mask_prob,
            dist_prob=dist_prob,
            mask_threshold=mask_threshold,
            peak_threshold=peak_threshold,
            min_peak_distance=min_peak_distance,
            min_cell_area=min_cell_area,
        )

        foreground = mask_prob >= mask_threshold
        warnings: list[str] = []
        if np.any(foreground):
            confidence_mean = float(mask_prob[foreground].mean())
            foreground_ratio = float(foreground.mean())
        else:
            confidence_mean = 0.0
            foreground_ratio = 0.0
            warnings.append("No foreground detected at the current mask_threshold.")

        # Binary pixel entropy H(p) = -p log2 p - (1-p) log2(1-p), averaged over the image.
        p = np.clip(mask_prob.astype(np.float64), 1e-6, 1.0 - 1e-6)
        entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
        uncertainty_map = entropy.astype(np.float32)
        uncertainty_mean = float(uncertainty_map.mean())

        areas = [c.area_px for c in cells]
        circularities = [c.circularity for c in cells]
        cells_payload = [
            {
                "cell_id": c.cell_id,
                "area_px": c.area_px,
                "centroid_y": round(c.centroid_y, 2),
                "centroid_x": round(c.centroid_x, 2),
                "mean_confidence": round(c.mean_confidence, 4),
                "circularity": round(c.circularity, 4),
                "bbox": [int(v) for v in c.bbox],
            }
            for c in cells
        ]
        overlays = self._build_overlays(
            rgb, mask_prob, instance_map, cells, uncertainty_map, mask_threshold
        )
        postprocess_ms = (time.perf_counter() - t0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return PredictionOutput(
            model_id=self.metadata.model_id,
            task_type=self.metadata.task_type,
            summary={
                "cell_count": len(cells),
                "mean_area_px": float(np.mean(areas)) if areas else 0.0,
                "median_area_px": float(np.median(areas)) if areas else 0.0,
                "mean_circularity": float(np.mean(circularities)) if circularities else 0.0,
                "foreground_ratio": foreground_ratio,
                "image_width": int(orig_w),
                "image_height": int(orig_h),
                "cells": cells_payload,
            },
            confidence_mean=confidence_mean,
            uncertainty_mean=uncertainty_mean,
            timings_ms={
                "preprocess": round(max(preprocess_ms, 0.001), 3),
                "inference": round(max(inference_ms, 0.001), 3),
                "postprocess": round(max(postprocess_ms, 0.001), 3),
                "total": round(max(total_ms, 0.001), 3),
            },
            overlays=overlays,
            warnings=warnings,
        )
