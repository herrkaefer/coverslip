"""Async DB persistence and raw SQL analytics tests (SQLite temp database)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import func, select

from coverslip.db.analytics import (
    fetch_analytics_summary,
    fetch_feedback_stats,
    fetch_latency_stats,
)
from coverslip.db.models import InferenceLog, UserFeedback
from coverslip.db.session import (
    create_engine_and_sessionmaker,
    init_db,
    normalize_database_url,
)


def test_normalize_database_url() -> None:
    assert normalize_database_url("postgres://user:pw@host/db").startswith(
        "postgresql+psycopg://"
    )
    assert normalize_database_url("postgresql://user@host/db").startswith(
        "postgresql+psycopg://"
    )
    assert normalize_database_url("sqlite:///tmp/a.db") == "sqlite+aiosqlite:///tmp/a.db"
    assert normalize_database_url("sqlite+aiosqlite:///tmp/a.db") == (
        "sqlite+aiosqlite:///tmp/a.db"
    )


async def test_async_insert_query_feedback_and_analytics(tmp_path: Path) -> None:
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'test.db'}"
    engine, sessionmaker = create_engine_and_sessionmaker(db_url)
    await init_db(engine)

    base_time = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    totals = [10.0, 20.0, 30.0, 40.0, 50.0]
    infers = [5.0, 10.0, 15.0, 20.0, 25.0]
    ids: list[str] = []

    async with sessionmaker() as session:
        for idx, (total_ms, infer_ms) in enumerate(zip(totals, infers, strict=True)):
            row_id = f"inf-{idx}"
            ids.append(row_id)
            session.add(
                InferenceLog(
                    id=row_id,
                    created_at=base_time + timedelta(minutes=idx),
                    model_id="model-a",
                    task_type="vision_segmentation",
                    runtime="onnxruntime",
                    image_width=256,
                    image_height=256,
                    image_sha256="abc",
                    object_count=10 + idx,
                    mean_area_px=120.0 + idx,
                    confidence_mean=0.8 + idx * 0.01,
                    uncertainty_mean=0.2 - idx * 0.01,
                    latency_preprocess_ms=1.0,
                    latency_inference_ms=infer_ms,
                    latency_postprocess_ms=2.0,
                    latency_total_ms=total_ms,
                    options_json=json.dumps({"mask_threshold": 0.5}),
                    status="ok",
                )
            )
        # One error row must count toward total requests but not pollute successful latencies.
        session.add(
            InferenceLog(
                id="inf-error",
                created_at=base_time + timedelta(minutes=6),
                model_id="model-a",
                runtime="onnxruntime",
                image_sha256="def",
                options_json="{}",
                status="error",
                error_message="boom",
            )
        )
        # Second model with a single successful request.
        session.add(
            InferenceLog(
                id="inf-b0",
                created_at=base_time + timedelta(minutes=7),
                model_id="model-b",
                runtime="onnxruntime",
                image_sha256="ghi",
                object_count=4,
                confidence_mean=0.6,
                uncertainty_mean=0.4,
                latency_inference_ms=7.0,
                latency_total_ms=14.0,
                options_json="{}",
                status="ok",
            )
        )
        await session.commit()

    async with sessionmaker() as session:
        count = await session.scalar(select(func.count()).select_from(InferenceLog))
        assert count == 7

        by_model = await fetch_latency_stats(session)
        assert [row["model_id"] for row in by_model] == ["model-a", "model-b"]
        model_a = by_model[0]
        assert model_a["total_requests"] == 6
        assert model_a["ok_requests"] == 5
        assert model_a["success_rate"] == pytest.approx(5 / 6)
        assert model_a["avg_total_ms"] == pytest.approx(30.0)
        # Nearest-rank p50/p95 over 5 sorted values: ranks 3 and 5 -> 30 and 50.
        assert model_a["p50_total_ms"] == pytest.approx(30.0)
        assert model_a["p95_total_ms"] == pytest.approx(50.0)
        assert model_a["p50_inference_ms"] == pytest.approx(15.0)
        assert model_a["p95_inference_ms"] == pytest.approx(25.0)
        assert model_a["avg_confidence"] == pytest.approx(0.82)
        model_b = by_model[1]
        assert model_b["total_requests"] == 1
        assert model_b["p50_total_ms"] == pytest.approx(14.0)

        # Feedback: absolute count errors |12-10|=2 and |15-11|=4 -> MAE = 3.0, ratings avg 4.
        session.add(
            UserFeedback(
                id="fb-0",
                inference_id="inf-0",
                corrected_count=12,
                rating=5,
                comment="ok",
            )
        )
        session.add(
            UserFeedback(
                id="fb-1",
                inference_id="inf-1",
                corrected_count=15,
                rating=3,
                comment=None,
            )
        )
        await session.commit()

        feedback = await fetch_feedback_stats(session)
        assert feedback["feedback_count"] == 2
        assert feedback["online_counting_mae"] == pytest.approx(3.0)
        assert feedback["mean_rating"] == pytest.approx(4.0)

        summary = await fetch_analytics_summary(session, recent_limit=3)
        assert summary["totals"]["total_requests"] == 7
        assert summary["totals"]["ok_requests"] == 6
        assert summary["feedback"]["online_counting_mae"] == pytest.approx(3.0)
        assert len(summary["confidence_trend"]) >= 1
        assert len(summary["recent_inferences"]) == 3

    await engine.dispose()


async def test_empty_database_analytics_is_safe(tmp_path: Path) -> None:
    engine, sessionmaker = create_engine_and_sessionmaker(
        f"sqlite+aiosqlite:///{tmp_path / 'empty.db'}"
    )
    await init_db(engine)
    async with sessionmaker() as session:
        assert await fetch_latency_stats(session) == []
        feedback = await fetch_feedback_stats(session)
        assert feedback == {
            "feedback_count": 0,
            "mean_rating": 0.0,
            "online_counting_mae": 0.0,
        }
        summary = await fetch_analytics_summary(session)
        assert summary["totals"]["total_requests"] == 0
        assert summary["totals"]["success_rate"] == 0.0
        assert summary["by_model"] == []
        assert summary["confidence_trend"] == []
        assert summary["recent_inferences"] == []
    await engine.dispose()
