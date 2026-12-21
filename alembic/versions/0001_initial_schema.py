"""Initial inference_logs and user_feedback tables.

Revision ID: 0001_initial
Revises:
Create Date: 2026-01-01
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "inference_logs",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model_id", sa.String(length=128), nullable=False),
        sa.Column("task_type", sa.String(length=64), nullable=False),
        sa.Column("runtime", sa.String(length=32), nullable=False),
        sa.Column("image_width", sa.Integer(), nullable=False),
        sa.Column("image_height", sa.Integer(), nullable=False),
        sa.Column("image_sha256", sa.String(length=64), nullable=False),
        sa.Column("object_count", sa.Integer(), nullable=False),
        sa.Column("mean_area_px", sa.Float(), nullable=False),
        sa.Column("confidence_mean", sa.Float(), nullable=False),
        sa.Column("uncertainty_mean", sa.Float(), nullable=False),
        sa.Column("latency_preprocess_ms", sa.Float(), nullable=False),
        sa.Column("latency_inference_ms", sa.Float(), nullable=False),
        sa.Column("latency_postprocess_ms", sa.Float(), nullable=False),
        sa.Column("latency_total_ms", sa.Float(), nullable=False),
        sa.Column("options_json", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
    )
    op.create_index("ix_inference_logs_created_at", "inference_logs", ["created_at"])
    op.create_index("ix_inference_logs_model_id", "inference_logs", ["model_id"])

    op.create_table(
        "user_feedback",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "inference_id",
            sa.String(length=36),
            sa.ForeignKey("inference_logs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("corrected_count", sa.Integer(), nullable=True),
        sa.Column("rating", sa.Integer(), nullable=True),
        sa.Column("comment", sa.Text(), nullable=True),
    )
    op.create_index("ix_user_feedback_created_at", "user_feedback", ["created_at"])
    op.create_index("ix_user_feedback_inference_id", "user_feedback", ["inference_id"])


def downgrade() -> None:
    op.drop_index("ix_user_feedback_inference_id", table_name="user_feedback")
    op.drop_index("ix_user_feedback_created_at", table_name="user_feedback")
    op.drop_table("user_feedback")
    op.drop_index("ix_inference_logs_model_id", table_name="inference_logs")
    op.drop_index("ix_inference_logs_created_at", table_name="inference_logs")
    op.drop_table("inference_logs")
