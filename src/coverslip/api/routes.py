"""REST API routes: health probes, models, samples, non-blocking predict, feedback, analytics."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from coverslip.api.schemas import (
    AnalyticsSummaryResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
    SampleInfo,
)
from coverslip.db.analytics import fetch_analytics_summary
from coverslip.db.models import InferenceLog, UserFeedback
from coverslip.db.session import get_db_session

router = APIRouter()

# Reusable dependency annotation (keeps FastAPI Depends out of function defaults for ruff B008).
DbSession = Annotated[AsyncSession, Depends(get_db_session)]


# ------------------------------------------------------------------ health probes
@router.get("/healthz", response_model=HealthResponse)
async def healthz() -> dict[str, str]:
    """Liveness probe: intentionally does zero I/O so it answers even under heavy load."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(
    request: Request,
    session: DbSession,
) -> JSONResponse:
    """Readiness probe: checks model registry and database connectivity."""
    registry = request.app.state.registry
    registry_ready = bool(registry.is_ready())
    database_ready = True
    try:
        await session.execute(text("SELECT 1"))
    except Exception:
        database_ready = False

    if not (registry_ready and database_ready):
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "registry_ready": registry_ready,
                "database_ready": database_ready,
            },
        )
    return JSONResponse(
        status_code=200,
        content={"status": "ready", "registry_ready": True, "database_ready": True},
    )


# ------------------------------------------------------------------ metadata & samples
@router.get("/api/v1/models", response_model=list[ModelInfoResponse])
async def list_models(
    request: Request, task_type: str | None = None
) -> list[ModelInfoResponse]:
    registry = request.app.state.registry
    metadata_list = registry.list_metadata(task_type=task_type)
    responses: list[ModelInfoResponse] = []
    for meta in metadata_list:
        plugin = registry.get(meta.model_id)
        responses.append(
            ModelInfoResponse(
                model_id=meta.model_id,
                task_type=meta.task_type,
                display_name=meta.display_name,
                version=meta.version,
                runtime=meta.runtime,
                description=meta.description,
                input_size=meta.input_size,
                classes=meta.classes,
                is_loaded=bool(plugin.is_loaded),
                extra=meta.extra,
            )
        )
    return responses


def _sample_label(stem: str) -> str:
    """Turn a sample filename stem into a friendly UI label."""
    return stem.replace("_", " ").replace("-", " ").title()


def _load_sample_metadata(samples_dir: Path) -> dict[str, dict[str, str]]:
    """Read optional labels/modality/split metadata from assets/samples/samples.json."""
    metadata_path = samples_dir / "samples.json"
    if not metadata_path.is_file():
        return {}
    try:
        raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    metadata: dict[str, dict[str, str]] = {}
    for filename, entry in raw.items():
        if isinstance(entry, dict):
            metadata[str(filename)] = {str(k): str(v) for k, v in entry.items()}
        elif isinstance(entry, str):
            metadata[str(filename)] = {"label": entry}
    return metadata


@router.get("/api/v1/samples", response_model=list[SampleInfo])
async def list_samples(request: Request) -> list[SampleInfo]:
    samples_dir: Path = request.app.state.settings.samples_dir
    if not samples_dir.is_dir():
        return []
    metadata = _load_sample_metadata(samples_dir)
    items: list[SampleInfo] = []
    for path in sorted(samples_dir.iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}:
            continue
        try:
            with Image.open(path) as img:
                width, height = img.size
        except Exception:
            continue
        meta = metadata.get(path.name, {})
        items.append(
            SampleInfo(
                name=path.name,
                label=meta.get("label", _sample_label(path.stem)),
                url=f"/api/v1/samples/{path.name}",
                width=int(width),
                height=int(height),
                size_bytes=path.stat().st_size,
                modality=meta.get("modality", ""),
                split=meta.get("split", ""),
                description=meta.get("description", ""),
            )
        )
    return items


@router.get("/api/v1/samples/{name}")
async def get_sample(name: str, request: Request) -> FileResponse:
    samples_dir: Path = request.app.state.settings.samples_dir
    # Prevent path traversal: resolve and verify the requested file stays inside samples_dir.
    candidate = (samples_dir / name).resolve()
    try:
        candidate.relative_to(samples_dir.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid sample name.") from exc
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(candidate)


# ------------------------------------------------------------------ prediction
@router.post("/api/v1/predict", response_model=PredictResponse)
async def predict(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    model_id: Annotated[str, Form(...)],
    session: DbSession,
    mask_threshold: Annotated[float, Form(ge=0.05, le=0.95)] = 0.5,
    peak_threshold: Annotated[float, Form(ge=0.0, le=1.0)] = 0.35,
    min_cell_area: Annotated[int, Form(ge=1, le=5000)] = 16,
) -> PredictResponse:
    settings = request.app.state.settings
    registry = request.app.state.registry

    # 1) Resolve model first (404 for an unknown model_id) and check it is loaded.
    try:
        plugin = registry.get(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not plugin.is_loaded:
        raise HTTPException(status_code=503, detail=f"Model '{model_id}' is not loaded.")

    # 2) Enforce upload size limit before buffering too much into memory.
    max_bytes = settings.max_upload_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds limit of {settings.max_upload_mb} MB.",
            )
        chunks.append(chunk)
    raw_bytes = b"".join(chunks)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    options = {
        "mask_threshold": float(mask_threshold),
        "peak_threshold": float(peak_threshold),
        "min_cell_area": int(min_cell_area),
    }

    # 3) Run the synchronous NumPy/ONNX/PyTorch inference in the dedicated thread pool so
    #    the asyncio event loop stays free to answer /healthz and other requests.
    loop = asyncio.get_running_loop()
    executor = request.app.state.executor
    try:
        output = await loop.run_in_executor(
            executor, functools.partial(plugin.predict, raw_bytes, **options)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        # Record failed inference attempts (metadata only) for operational visibility.
        error_log = InferenceLog(
            id=str(uuid.uuid4()),
            model_id=plugin.metadata.model_id,
            task_type=plugin.metadata.task_type,
            runtime=plugin.metadata.runtime,
            image_sha256=hashlib.sha256(raw_bytes).hexdigest(),
            options_json=json.dumps(options),
            status="error",
            error_message=str(exc)[:1000],
        )
        session.add(error_log)
        await session.commit()
        raise HTTPException(status_code=500, detail="Inference failed.") from exc

    # 4) Persist compact telemetry (no image bytes / overlays!).
    summary = output.summary
    inference_id = str(uuid.uuid4())
    log_row = InferenceLog(
        id=inference_id,
        model_id=output.model_id,
        task_type=output.task_type,
        runtime=plugin.metadata.runtime,
        image_width=int(summary.get("image_width", 0)),
        image_height=int(summary.get("image_height", 0)),
        image_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        object_count=int(summary.get("cell_count", summary.get("object_count", 0))),
        mean_area_px=float(summary.get("mean_area_px", 0.0)),
        confidence_mean=float(output.confidence_mean),
        uncertainty_mean=float(output.uncertainty_mean),
        latency_preprocess_ms=float(output.timings_ms.get("preprocess", 0.0)),
        latency_inference_ms=float(output.timings_ms.get("inference", 0.0)),
        latency_postprocess_ms=float(output.timings_ms.get("postprocess", 0.0)),
        latency_total_ms=float(output.timings_ms.get("total", 0.0)),
        options_json=json.dumps(options),
        status="ok",
    )
    session.add(log_row)
    await session.commit()

    return PredictResponse(
        inference_id=inference_id,
        model_id=output.model_id,
        task_type=output.task_type,
        summary=summary,
        confidence_mean=float(output.confidence_mean),
        uncertainty_mean=float(output.uncertainty_mean),
        timings_ms={k: float(v) for k, v in output.timings_ms.items()},
        overlays=output.overlays,
        warnings=list(output.warnings),
    )


# ------------------------------------------------------------------ feedback
@router.post("/api/v1/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    payload: FeedbackRequest,
    session: DbSession,
) -> FeedbackResponse:
    exists = await session.scalar(
        select(InferenceLog.id).where(InferenceLog.id == payload.inference_id)
    )
    if exists is None:
        raise HTTPException(status_code=404, detail="Unknown inference_id.")

    row = UserFeedback(
        id=str(uuid.uuid4()),
        inference_id=payload.inference_id,
        corrected_count=payload.corrected_count,
        rating=payload.rating,
        comment=payload.comment,
    )
    session.add(row)
    await session.commit()
    return FeedbackResponse(
        id=row.id,
        inference_id=row.inference_id,
        created_at=row.created_at.isoformat(),
    )


# ------------------------------------------------------------------ analytics
@router.get("/api/v1/analytics/summary", response_model=AnalyticsSummaryResponse)
async def analytics_summary(
    session: DbSession,
) -> dict:
    return await fetch_analytics_summary(session)
