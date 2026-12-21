"""Async FastAPI tests: probes, predict pipeline, error boundaries, non-blocking loop."""

from __future__ import annotations

import asyncio
import base64
import io
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import torch
from PIL import Image
from sqlalchemy import func, select

from coverslip.api.app import create_app
from coverslip.api.config import Settings
from coverslip.apps.cell_seg.data.synthetic import generate_single_microscopy_sample
from coverslip.apps.cell_seg.export import export_checkpoint_to_onnx
from coverslip.apps.cell_seg.models import ScratchUNet
from coverslip.apps.cell_seg.plugin import CellSegPlugin
from coverslip.core.registry import (
    BaseModelPlugin,
    ModelMetadata,
    ModelRegistry,
    PredictionOutput,
)
from coverslip.db.models import InferenceLog, UserFeedback

REPO_ROOT = Path(__file__).resolve().parent.parent


class SlowPlugin(BaseModelPlugin):
    """Test plugin sleeping 0.3s to prove the event loop is not blocked during inference."""

    def __init__(self) -> None:
        self.metadata = ModelMetadata(
            model_id="slow:test-v1",
            task_type="vision_segmentation",
            display_name="Slow Test Plugin",
            version="v1",
            runtime="test",
            description="Sleeps to test async offloading.",
            input_size=(64, 64),
            classes=("background", "foreground"),
        )

    def load(self) -> None:
        self.is_loaded = True

    def predict(self, raw_input: bytes, **options: Any) -> PredictionOutput:
        time.sleep(0.3)
        return PredictionOutput(
            model_id=self.metadata.model_id,
            task_type=self.metadata.task_type,
            summary={
                "cell_count": 1,
                "mean_area_px": 10.0,
                "median_area_px": 10.0,
                "mean_circularity": 0.8,
                "foreground_ratio": 0.1,
                "image_width": 64,
                "image_height": 64,
                "cells": [],
            },
            confidence_mean=0.9,
            uncertainty_mean=0.1,
            timings_ms={
                "preprocess": 1.0,
                "inference": 300.0,
                "postprocess": 1.0,
                "total": 302.0,
            },
            overlays={},
        )


@pytest.fixture(scope="module")
def exported_onnx(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("api_model")
    model = ScratchUNet(base_channels=4)
    ckpt = root / "scratch.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": "scratch_unet",
            "base_channels": 4,
            "image_size": [64, 64],
            "epoch": 1,
            "val_metrics": {"dice": 0.85},
        },
        ckpt,
    )
    onnx_path = root / "scratch_unet.onnx"
    export_checkpoint_to_onnx(ckpt, onnx_path)
    return onnx_path


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir(exist_ok=True)
    img, _ = generate_single_microscopy_sample(
        image_size=64, rng=np.random.default_rng(3)
    )
    Image.fromarray(img).save(samples_dir / "demo_cells.png")
    base = dict(
        model_dir=tmp_path / "models",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'api.db'}",
        inference_workers=2,
        max_upload_mb=10.0,
        cors_origins=["*"],
        samples_dir=samples_dir,
        web_dir=REPO_ROOT / "web",
        ort_threads=1,
        port=8000,
        auto_discover_models=False,
    )
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    )


async def test_health_ready_models_samples_and_static(tmp_path: Path, exported_onnx: Path):
    settings = _make_settings(tmp_path)
    registry = ModelRegistry()
    registry.register(CellSegPlugin(exported_onnx, runtime="onnxruntime", threads=1))
    app = create_app(settings=settings, registry=registry)

    async with app.router.lifespan_context(app):
        async with _client(app) as client:
            assert (await client.get("/healthz")).status_code == 200
            ready = await client.get("/readyz")
            assert ready.status_code == 200
            assert ready.json()["status"] == "ready"

            models = await client.get("/api/v1/models")
            assert models.status_code == 200
            payload = models.json()
            assert len(payload) == 1
            assert payload[0]["model_id"] == "cell-nuclei:scratch-unet-onnx-v1"
            assert payload[0]["is_loaded"] is True

            samples = await client.get("/api/v1/samples")
            assert samples.status_code == 200
            sample_list = samples.json()
            assert sample_list[0]["name"] == "demo_cells.png"
            assert (await client.get(sample_list[0]["url"])).status_code == 200

            root = await client.get("/")
            assert root.status_code == 200
            for marker in ("modelSelect", "tabWorkbench", "canvasStage"):
                assert marker in root.text
            assert (await client.get("/static/app.js")).status_code == 200
            assert (await client.get("/static/styles.css")).status_code == 200


async def test_readyz_returns_503_without_loaded_models(tmp_path: Path):
    app = create_app(settings=_make_settings(tmp_path), registry=ModelRegistry())
    async with app.router.lifespan_context(app):
        async with _client(app) as client:
            assert (await client.get("/healthz")).status_code == 200
            resp = await client.get("/readyz")
            assert resp.status_code == 503
            assert resp.json()["status"] == "not_ready"


async def test_predict_end_to_end_and_feedback_analytics_closed_loop(
    tmp_path: Path, exported_onnx: Path
):
    settings = _make_settings(tmp_path)
    registry = ModelRegistry()
    registry.register(CellSegPlugin(exported_onnx, runtime="onnxruntime", threads=1))
    app = create_app(settings=settings, registry=registry)

    img, _ = generate_single_microscopy_sample(
        image_size=80, rng=np.random.default_rng(9)
    )
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    image_bytes = buf.getvalue()

    async with app.router.lifespan_context(app):
        async with _client(app) as client:
            resp = await client.post(
                "/api/v1/predict",
                files={"file": ("cells.png", image_bytes, "image/png")},
                data={
                    "model_id": "cell-nuclei:scratch-unet-onnx-v1",
                    "mask_threshold": "0.5",
                    "peak_threshold": "0.35",
                    "min_cell_area": "16",
                },
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["summary"]["cell_count"] == len(body["summary"]["cells"])
            assert body["summary"]["image_width"] == 80
            assert all(v > 0 for v in body["timings_ms"].values())
            for encoded in body["overlays"].values():
                with Image.open(io.BytesIO(base64.b64decode(encoded))) as im:
                    assert im.format == "PNG"

            # Verify telemetry row was persisted.
            async with app.state.db_sessionmaker() as session:
                count = await session.scalar(select(func.count()).select_from(InferenceLog))
                assert count == 1

            inference_id = body["inference_id"]
            corrected = body["summary"]["cell_count"] + 3
            fb = await client.post(
                "/api/v1/feedback",
                json={
                    "inference_id": inference_id,
                    "corrected_count": corrected,
                    "rating": 4,
                    "comment": "manual correction",
                },
            )
            assert fb.status_code == 200, fb.text

            analytics = await client.get("/api/v1/analytics/summary")
            assert analytics.status_code == 200
            summary = analytics.json()
            assert summary["totals"]["total_requests"] == 1
            assert summary["feedback"]["feedback_count"] == 1
            assert summary["feedback"]["online_counting_mae"] == pytest.approx(3.0)
            assert summary["feedback"]["mean_rating"] == pytest.approx(4.0)
            assert summary["recent_inferences"][0]["id"] == inference_id

            async with app.state.db_sessionmaker() as session:
                fb_count = await session.scalar(select(func.count()).select_from(UserFeedback))
                assert fb_count == 1


async def test_slow_inference_does_not_block_healthz(tmp_path: Path):
    settings = _make_settings(tmp_path, inference_workers=2)
    registry = ModelRegistry()
    registry.register(SlowPlugin())
    app = create_app(settings=settings, registry=registry)

    async with app.router.lifespan_context(app):
        async with _client(app) as client:
            predict_task = asyncio.create_task(
                client.post(
                    "/api/v1/predict",
                    files={"file": ("x.png", b"dummy-bytes", "image/png")},
                    data={"model_id": "slow:test-v1"},
                )
            )
            # Let the prediction enter the worker thread, then probe liveness.
            await asyncio.sleep(0.05)
            t0 = time.perf_counter()
            health = await client.get("/healthz")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert health.status_code == 200
            assert elapsed_ms < 100.0, f"/healthz blocked for {elapsed_ms:.1f} ms"
            assert not predict_task.done()

            resp = await predict_task
            assert resp.status_code == 200
            assert resp.json()["summary"]["cell_count"] == 1


async def test_error_boundaries(tmp_path: Path, exported_onnx: Path):
    settings = _make_settings(tmp_path)
    registry = ModelRegistry()
    registry.register(CellSegPlugin(exported_onnx, runtime="onnxruntime", threads=1))
    app = create_app(settings=settings, registry=registry)

    async with app.router.lifespan_context(app):
        async with _client(app) as client:
            # Unknown model -> 404.
            resp = await client.post(
                "/api/v1/predict",
                files={"file": ("a.png", b"abc", "image/png")},
                data={"model_id": "does-not-exist"},
            )
            assert resp.status_code == 404

            # Corrupted image -> 400.
            resp = await client.post(
                "/api/v1/predict",
                files={"file": ("bad.png", b"not-an-image", "image/png")},
                data={"model_id": "cell-nuclei:scratch-unet-onnx-v1"},
            )
            assert resp.status_code == 400

            # Invalid threshold -> 422 from FastAPI/Pydantic form validation.
            resp = await client.post(
                "/api/v1/predict",
                files={"file": ("a.png", b"abc", "image/png")},
                data={
                    "model_id": "cell-nuclei:scratch-unet-onnx-v1",
                    "mask_threshold": "2.0",
                },
            )
            assert resp.status_code == 422

            # Feedback for nonexistent inference -> 404.
            resp = await client.post(
                "/api/v1/feedback", json={"inference_id": "missing-id", "rating": 5}
            )
            assert resp.status_code == 404


async def test_upload_size_limit_returns_413(tmp_path: Path):
    settings = _make_settings(tmp_path, max_upload_mb=0.0005)  # ~512 bytes
    registry = ModelRegistry()
    registry.register(SlowPlugin())
    app = create_app(settings=settings, registry=registry)

    async with app.router.lifespan_context(app):
        async with _client(app) as client:
            resp = await client.post(
                "/api/v1/predict",
                files={"file": ("big.png", b"x" * 2000, "image/png")},
                data={"model_id": "slow:test-v1"},
            )
            assert resp.status_code == 413
