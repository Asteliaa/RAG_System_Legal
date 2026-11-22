"""Initial schema: acts, versioned provisions, obligation registry (pgvector), policies,
gap analyses, assessments, review decisions, change events.

Revision ID: 0001
Revises:
Create Date: 2026-11-17
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

DIM = 1024


def _ts(name: str) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "acts",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("celex", sa.String(32), nullable=False, unique=True, index=True),
        sa.Column("short_name", sa.String(64), nullable=False),
        sa.Column("title", sa.Text, nullable=False),
        sa.Column("source_url", sa.Text, nullable=False),
        sa.Column("source_key", sa.Text),
        sa.Column("version", sa.Integer, nullable=False, server_default="1"),
        _ts("ingested_at"),
    )
    op.create_table(
        "provisions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "act_id", sa.String(36), sa.ForeignKey("acts.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("ref", sa.String(64), nullable=False),
        sa.Column("article", sa.String(16), nullable=False),
        sa.Column("paragraph", sa.String(16)),
        sa.Column("heading", sa.Text),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("version", sa.Integer, nullable=False, server_default="1"),
        sa.Column("is_current", sa.Boolean, nullable=False, server_default=sa.true()),
        sa.Column("embedding", Vector(DIM)),
        _ts("created_at"),
        sa.UniqueConstraint("act_id", "ref", "version", name="uq_provision_version"),
    )
    op.create_index("ix_provisions_current", "provisions", ["act_id", "is_current"])

    op.create_table(
        "obligations",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "provision_id",
            sa.String(36),
            sa.ForeignKey("provisions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("celex", sa.String(32), nullable=False, index=True),
        sa.Column("actor", sa.Text, nullable=False),
        sa.Column("action", sa.Text, nullable=False),
        sa.Column("deadline", sa.Text),
        sa.Column("category", sa.String(64)),
        sa.Column("embedding", Vector(DIM)),
        _ts("created_at"),
    )
    # HNSW index for cosine similarity search over the obligation registry.
    op.execute(
        "CREATE INDEX ix_obligations_embedding ON obligations "
        "USING hnsw (embedding vector_cosine_ops)"
    )

    op.create_table(
        "policies",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("tenant_id", sa.String(64), nullable=False, index=True),
        sa.Column("title", sa.Text, nullable=False),
        sa.Column("source_key", sa.Text),
        _ts("created_at"),
    )
    op.create_table(
        "policy_sections",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "policy_id",
            sa.String(36),
            sa.ForeignKey("policies.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("tenant_id", sa.String(64), nullable=False, index=True),
        sa.Column("heading", sa.Text, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("position", sa.Integer, nullable=False),
    )

    op.create_table(
        "gap_analyses",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("tenant_id", sa.String(64), nullable=False, index=True),
        sa.Column("celex", sa.String(32), nullable=False),
        sa.Column("articles", sa.JSON),
        sa.Column("status", sa.String(32), nullable=False, index=True),
        sa.Column("thread_id", sa.String(64), nullable=False),
        sa.Column("requested_by", sa.String(128), nullable=False),
        sa.Column("summary", sa.JSON),
        sa.Column("error", sa.Text),
        _ts("created_at"),
        _ts("updated_at"),
    )
    op.create_table(
        "assessments",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "gap_analysis_id",
            sa.String(36),
            sa.ForeignKey("gap_analyses.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column(
            "obligation_id", sa.String(36), sa.ForeignKey("obligations.id", ondelete="SET NULL")
        ),
        sa.Column("provision_ref", sa.String(64), nullable=False),
        sa.Column("obligation_text", sa.Text, nullable=False),
        sa.Column("coverage", sa.String(16), nullable=False),
        sa.Column("evidence", sa.JSON),
        sa.Column("rationale", sa.Text, nullable=False),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("verified", sa.Boolean, nullable=False, server_default=sa.false()),
    )
    op.create_table(
        "review_decisions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "gap_analysis_id",
            sa.String(36),
            sa.ForeignKey("gap_analyses.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("reviewer", sa.String(128), nullable=False),
        sa.Column("decision", sa.String(16), nullable=False),
        sa.Column("comment", sa.Text),
        sa.Column("overrides", sa.JSON),
        _ts("created_at"),
    )
    op.create_table(
        "change_events",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("celex", sa.String(32), nullable=False, index=True),
        sa.Column("ref", sa.String(64), nullable=False),
        sa.Column("change_type", sa.String(16), nullable=False),
        sa.Column("old_text", sa.Text),
        sa.Column("new_text", sa.Text),
        sa.Column("impact", sa.JSON),
        _ts("created_at"),
    )


def downgrade() -> None:
    for table in (
        "change_events",
        "review_decisions",
        "assessments",
        "gap_analyses",
        "policy_sections",
        "policies",
        "obligations",
        "provisions",
        "acts",
    ):
        op.drop_table(table)
