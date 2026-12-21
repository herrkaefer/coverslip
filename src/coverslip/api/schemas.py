"""Pydantic request/response schemas for the Coverslip REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    registry_ready: bool | None = None
    database_ready: bool | None = None


class ModelInfoResponse(BaseModel):
    model_id: str
    task_type: str
    display_name: str
    version: str
    runtime: str
    description: str
    input_size: tuple[int, int]
    classes: tuple[str, ...]
    is_loaded: bool
    extra: dict[str, Any] = Field(default_factory=dict)


class SampleInfo(BaseModel):
    name: str
    label: str
    url: str
    width: int
    height: int
    size_bytes: int
    modality: str = ""
    split: str = ""
    description: str = ""


class PredictResponse(BaseModel):
    inference_id: str
    model_id: str
    task_type: str
    summary: dict[str, Any]
    confidence_mean: float
    uncertainty_mean: float
    timings_ms: dict[str, float]
    overlays: dict[str, str]
    warnings: list[str] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    inference_id: str = Field(min_length=1, max_length=36)
    corrected_count: int | None = Field(default=None, ge=0, le=100000)
    rating: int | None = Field(default=None, ge=1, le=5)
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    id: str
    inference_id: str
    created_at: str


class TotalsResponse(BaseModel):
    total_requests: int
    ok_requests: int
    success_rate: float


class ModelStatsResponse(BaseModel):
    model_id: str
    total_requests: int
    ok_requests: int
    success_rate: float
    avg_total_ms: float
    avg_inference_ms: float
    p50_total_ms: float
    p95_total_ms: float
    p50_inference_ms: float
    p95_inference_ms: float
    avg_confidence: float
    avg_uncertainty: float


class TrendPointResponse(BaseModel):
    bucket: str
    request_count: int
    avg_confidence: float
    avg_uncertainty: float


class FeedbackStatsResponse(BaseModel):
    feedback_count: int
    mean_rating: float
    online_counting_mae: float


class RecentInferenceResponse(BaseModel):
    id: str
    created_at: str
    model_id: str
    task_type: str
    runtime: str
    image_width: int
    image_height: int
    object_count: int
    mean_area_px: float
    confidence_mean: float
    uncertainty_mean: float
    latency_preprocess_ms: float
    latency_inference_ms: float
    latency_postprocess_ms: float
    latency_total_ms: float
    status: str
    error_message: str | None = None


class AnalyticsSummaryResponse(BaseModel):
    totals: TotalsResponse
    by_model: list[ModelStatsResponse]
    confidence_trend: list[TrendPointResponse]
    feedback: FeedbackStatsResponse
    recent_inferences: list[RecentInferenceResponse]
