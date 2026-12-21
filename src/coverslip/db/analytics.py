"""Raw SQL telemetry analytics for the SQL monitoring dashboard.

All aggregate queries use SQLAlchemy `text(...)` with explicit SQL so the logic is easy to
audit and maintain. SQLite uses window functions for percentile ranking;
PostgreSQL uses the equivalent `percentile_disc(...) WITHIN GROUP (...)`.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


def _dialect_name(session: AsyncSession) -> str:
    bind = session.get_bind()
    return bind.dialect.name if bind is not None else "sqlite"


async def fetch_latency_stats(
    session: AsyncSession, model_id: str | None = None
) -> list[dict[str, Any]]:
    """Return per-model request totals, success rate, avg and p50/p95 latencies."""
    dialect = _dialect_name(session)
    where_model = " AND model_id = :model_id" if model_id else ""
    params = {"model_id": model_id} if model_id else {}

    if dialect == "postgresql":
        sql = f"""
            SELECT
                model_id,
                COUNT(*) AS total_requests,
                SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_requests,
                AVG(CASE WHEN status = 'ok' THEN latency_total_ms END) AS avg_total_ms,
                AVG(CASE WHEN status = 'ok' THEN latency_inference_ms END)
                    AS avg_inference_ms,
                percentile_disc(0.5) WITHIN GROUP (ORDER BY latency_total_ms)
                    FILTER (WHERE status = 'ok') AS p50_total_ms,
                percentile_disc(0.95) WITHIN GROUP (ORDER BY latency_total_ms)
                    FILTER (WHERE status = 'ok') AS p95_total_ms,
                percentile_disc(0.5) WITHIN GROUP (ORDER BY latency_inference_ms)
                    FILTER (WHERE status = 'ok') AS p50_inference_ms,
                percentile_disc(0.95) WITHIN GROUP (ORDER BY latency_inference_ms)
                    FILTER (WHERE status = 'ok') AS p95_inference_ms,
                AVG(CASE WHEN status = 'ok' THEN confidence_mean END) AS avg_confidence,
                AVG(CASE WHEN status = 'ok' THEN uncertainty_mean END) AS avg_uncertainty
            FROM inference_logs
            WHERE 1 = 1{where_model}
            GROUP BY model_id
            ORDER BY model_id
        """
        result = await session.execute(text(sql), params)
        rows = [dict(r) for r in result.mappings().all()]
    else:
        # SQLite: rank each successful row within its model partition, then pick ceil(p*n).
        sql = f"""
            WITH ok_rows AS (
                SELECT
                    model_id,
                    latency_total_ms,
                    latency_inference_ms,
                    confidence_mean,
                    uncertainty_mean,
                    ROW_NUMBER() OVER (
                        PARTITION BY model_id ORDER BY latency_total_ms
                    ) AS rn_total,
                    ROW_NUMBER() OVER (
                        PARTITION BY model_id ORDER BY latency_inference_ms
                    ) AS rn_inference,
                    COUNT(*) OVER (PARTITION BY model_id) AS cnt
                FROM inference_logs
                WHERE status = 'ok'{where_model}
            ),
            all_counts AS (
                SELECT model_id, COUNT(*) AS total_requests,
                       SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_requests
                FROM inference_logs
                WHERE 1 = 1{where_model}
                GROUP BY model_id
            ),
            percentiles AS (
                SELECT
                    model_id,
                    MAX(cnt) AS ok_total,
                    AVG(latency_total_ms) AS avg_total_ms,
                    AVG(latency_inference_ms) AS avg_inference_ms,
                    AVG(confidence_mean) AS avg_confidence,
                    AVG(uncertainty_mean) AS avg_uncertainty,
                    MAX(CASE WHEN rn_total = MAX(1, (cnt * 50 + 99) / 100)
                        THEN latency_total_ms END) AS p50_total_ms,
                    MAX(CASE WHEN rn_total = MAX(1, (cnt * 95 + 99) / 100)
                        THEN latency_total_ms END) AS p95_total_ms,
                    MAX(CASE WHEN rn_inference = MAX(1, (cnt * 50 + 99) / 100)
                        THEN latency_inference_ms END) AS p50_inference_ms,
                    MAX(CASE WHEN rn_inference = MAX(1, (cnt * 95 + 99) / 100)
                        THEN latency_inference_ms END) AS p95_inference_ms
                FROM ok_rows
                GROUP BY model_id
            )
            SELECT
                c.model_id,
                c.total_requests,
                c.ok_requests,
                p.avg_total_ms,
                p.avg_inference_ms,
                p.p50_total_ms,
                p.p95_total_ms,
                p.p50_inference_ms,
                p.p95_inference_ms,
                p.avg_confidence,
                p.avg_uncertainty
            FROM all_counts c
            LEFT JOIN percentiles p ON p.model_id = c.model_id
            ORDER BY c.model_id
        """
        result = await session.execute(text(sql), params)
        rows = [dict(r) for r in result.mappings().all()]

    def _num(value: Any) -> float:
        return float(value) if value is not None else 0.0

    stats: list[dict[str, Any]] = []
    for row in rows:
        total = int(row["total_requests"] or 0)
        ok = int(row["ok_requests"] or 0)
        stats.append(
            {
                "model_id": row["model_id"],
                "total_requests": total,
                "ok_requests": ok,
                "success_rate": (ok / total) if total else 0.0,
                "avg_total_ms": _num(row["avg_total_ms"]),
                "avg_inference_ms": _num(row["avg_inference_ms"]),
                "p50_total_ms": _num(row["p50_total_ms"]),
                "p95_total_ms": _num(row["p95_total_ms"]),
                "p50_inference_ms": _num(row["p50_inference_ms"]),
                "p95_inference_ms": _num(row["p95_inference_ms"]),
                "avg_confidence": _num(row["avg_confidence"]),
                "avg_uncertainty": _num(row["avg_uncertainty"]),
            }
        )
    return stats


async def fetch_confidence_trend(
    session: AsyncSession, limit_buckets: int = 20
) -> list[dict[str, Any]]:
    """Aggregate confidence/uncertainty drift in minute-level time buckets."""
    dialect = _dialect_name(session)
    if dialect == "postgresql":
        bucket_expr = "to_char(date_trunc('minute', created_at), 'YYYY-MM-DD HH24:MI')"
    else:
        bucket_expr = "substr(created_at, 1, 16)"
    sql = f"""
        SELECT
            {bucket_expr} AS bucket,
            COUNT(*) AS request_count,
            AVG(confidence_mean) AS avg_confidence,
            AVG(uncertainty_mean) AS avg_uncertainty
        FROM inference_logs
        WHERE status = 'ok'
        GROUP BY {bucket_expr}
        ORDER BY bucket DESC
        LIMIT :limit_buckets
    """
    result = await session.execute(text(sql), {"limit_buckets": limit_buckets})
    rows = [dict(r) for r in result.mappings().all()]
    # Return chronological order for charting.
    rows.reverse()
    return [
        {
            "bucket": str(r["bucket"]),
            "request_count": int(r["request_count"] or 0),
            "avg_confidence": float(r["avg_confidence"] or 0.0),
            "avg_uncertainty": float(r["avg_uncertainty"] or 0.0),
        }
        for r in rows
    ]


async def fetch_feedback_stats(session: AsyncSession) -> dict[str, Any]:
    """Join feedback to inference logs to compute online Counting MAE and average rating."""
    sql = text(
        """
        SELECT
            COUNT(*) AS feedback_count,
            AVG(f.rating) AS mean_rating,
            AVG(ABS(f.corrected_count - i.object_count)) AS online_counting_mae
        FROM user_feedback f
        JOIN inference_logs i ON i.id = f.inference_id
        WHERE f.corrected_count IS NOT NULL
        """
    )
    result = await session.execute(sql)
    row = result.mappings().first()
    feedback_count = int(row["feedback_count"] or 0) if row else 0
    return {
        "feedback_count": feedback_count,
        "mean_rating": float(row["mean_rating"]) if row and row["mean_rating"] is not None else 0.0,
        "online_counting_mae": (
            float(row["online_counting_mae"])
            if row and row["online_counting_mae"] is not None
            else 0.0
        ),
    }


async def fetch_recent_inferences(
    session: AsyncSession, limit: int = 20
) -> list[dict[str, Any]]:
    """Return the latest inference rows for the dashboard activity table."""
    sql = text(
        """
        SELECT
            id, created_at, model_id, task_type, runtime,
            image_width, image_height, object_count, mean_area_px,
            confidence_mean, uncertainty_mean,
            latency_preprocess_ms, latency_inference_ms,
            latency_postprocess_ms, latency_total_ms,
            status, error_message
        FROM inference_logs
        ORDER BY created_at DESC, id DESC
        LIMIT :limit_rows
        """
    )
    result = await session.execute(sql, {"limit_rows": limit})
    rows: list[dict[str, Any]] = []
    for row in result.mappings().all():
        data = dict(row)
        created = data.get("created_at")
        data["created_at"] = created.isoformat() if hasattr(created, "isoformat") else str(created)
        for key in (
            "confidence_mean",
            "uncertainty_mean",
            "mean_area_px",
            "latency_preprocess_ms",
            "latency_inference_ms",
            "latency_postprocess_ms",
            "latency_total_ms",
        ):
            data[key] = float(data.get(key) or 0.0)
        data["object_count"] = int(data.get("object_count") or 0)
        rows.append(data)
    return rows


async def fetch_analytics_summary(
    session: AsyncSession, recent_limit: int = 20
) -> dict[str, Any]:
    """Aggregate all dashboard metrics into one JSON-serializable payload."""
    by_model = await fetch_latency_stats(session)
    total_requests = sum(item["total_requests"] for item in by_model)
    ok_requests = sum(item["ok_requests"] for item in by_model)
    return {
        "totals": {
            "total_requests": total_requests,
            "ok_requests": ok_requests,
            "success_rate": (ok_requests / total_requests) if total_requests else 0.0,
        },
        "by_model": by_model,
        "confidence_trend": await fetch_confidence_trend(session),
        "feedback": await fetch_feedback_stats(session),
        "recent_inferences": await fetch_recent_inferences(session, limit=recent_limit),
    }
