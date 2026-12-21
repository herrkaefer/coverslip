"""SQLAlchemy 2.0 ORM schema for inference telemetry and human feedback.

Privacy/volume design:
- We store ONLY compact structured metadata/statistics (~0.5-1 KB per row): never upload
  images, base64 overlays, or model weights. 10k inferences stay in the ~15-25 MB range.
- UUID strings are used instead of native UUID columns so the exact same schema works on
  both SQLite (default demo) and PostgreSQL (production option) without dialect migrations.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base shared by all Coverslip DB tables."""


class InferenceLog(Base):
    """One prediction request (metadata + timings + summary stats only)."""

    __tablename__ = "inference_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, index=True, nullable=False
    )
    model_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    task_type: Mapped[str] = mapped_column(String(64), default="vision_segmentation")
    runtime: Mapped[str] = mapped_column(String(32), default="onnxruntime")

    image_width: Mapped[int] = mapped_column(Integer, default=0)
    image_height: Mapped[int] = mapped_column(Integer, default=0)
    image_sha256: Mapped[str] = mapped_column(String(64), default="")

    object_count: Mapped[int] = mapped_column(Integer, default=0)
    mean_area_px: Mapped[float] = mapped_column(Float, default=0.0)
    confidence_mean: Mapped[float] = mapped_column(Float, default=0.0)
    uncertainty_mean: Mapped[float] = mapped_column(Float, default=0.0)

    latency_preprocess_ms: Mapped[float] = mapped_column(Float, default=0.0)
    latency_inference_ms: Mapped[float] = mapped_column(Float, default=0.0)
    latency_postprocess_ms: Mapped[float] = mapped_column(Float, default=0.0)
    latency_total_ms: Mapped[float] = mapped_column(Float, default=0.0)

    options_json: Mapped[str] = mapped_column(Text, default="{}")
    status: Mapped[str] = mapped_column(String(16), default="ok")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)


class UserFeedback(Base):
    """Human-in-the-loop correction linked to an inference log row."""

    __tablename__ = "user_feedback"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, index=True, nullable=False
    )
    inference_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("inference_logs.id", ondelete="CASCADE"), index=True
    )
    corrected_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rating: Mapped[int | None] = mapped_column(Integer, nullable=True)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
