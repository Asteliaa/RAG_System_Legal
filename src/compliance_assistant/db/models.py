"""SQLAlchemy models: regulations, versioned provisions, obligation registry, policies,
gap analyses and analyst review decisions.

Embeddings are stored as pgvector `vector(1024)` on PostgreSQL. On other dialects (SQLite in
unit tests) they fall back to JSON, so the same models run everywhere.
"""

from __future__ import annotations

import enum
import uuid
from datetime import UTC, datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

EMBEDDING_DIM = 1024


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(UTC)


class Embedding(TypeDecorator):
    """`vector(N)` on PostgreSQL, JSON list elsewhere."""

    impl = JSON
    cache_ok = True

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect):  # type: ignore[no-untyped-def]
        if dialect.name == "postgresql":
            return dialect.type_descriptor(Vector(self.dim))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value, dialect):  # type: ignore[no-untyped-def]
        if value is None:
            return None
        return [float(x) for x in value]

    def process_result_value(self, value, dialect):  # type: ignore[no-untyped-def]
        if value is None:
            return None
        return [float(x) for x in value]


class Base(DeclarativeBase):
    pass


class GapStatus(enum.StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    RESUME_REQUESTED = "resume_requested"
    COMPLETED = "completed"
    REJECTED = "rejected"
    FAILED = "failed"


class Coverage(enum.StrEnum):
    COVERED = "covered"
    PARTIAL = "partial"
    MISSING = "missing"


class Act(Base):
    """A legal act (e.g. DORA, Regulation (EU) 2022/2554)."""

    __tablename__ = "acts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    celex: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    short_name: Mapped[str] = mapped_column(String(64))
    title: Mapped[str] = mapped_column(Text)
    source_url: Mapped[str] = mapped_column(Text)
    source_key: Mapped[str | None] = mapped_column(Text)  # object-store key of the raw file
    version: Mapped[int] = mapped_column(Integer, default=1)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    provisions: Mapped[list[Provision]] = relationship(back_populates="act")


class Provision(Base):
    """One paragraph of an article. Old versions are kept with `is_current=False`."""

    __tablename__ = "provisions"
    __table_args__ = (
        UniqueConstraint("act_id", "ref", "version", name="uq_provision_version"),
        Index("ix_provisions_current", "act_id", "is_current"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    act_id: Mapped[str] = mapped_column(ForeignKey("acts.id", ondelete="CASCADE"))
    ref: Mapped[str] = mapped_column(String(64))  # e.g. "art_19.1"
    article: Mapped[str] = mapped_column(String(16))  # e.g. "19"
    paragraph: Mapped[str | None] = mapped_column(String(16))
    heading: Mapped[str | None] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64))
    version: Mapped[int] = mapped_column(Integer, default=1)
    is_current: Mapped[bool] = mapped_column(Boolean, default=True)
    embedding: Mapped[list[float] | None] = mapped_column(Embedding(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    act: Mapped[Act] = relationship(back_populates="provisions")
    obligations: Mapped[list[Obligation]] = relationship(back_populates="provision")

    @property
    def citation(self) -> str:
        para = f"({self.paragraph})" if self.paragraph else ""
        return f"Art. {self.article}{para}"


class Obligation(Base):
    """An extracted, normalised obligation: who must do what, by when."""

    __tablename__ = "obligations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    provision_id: Mapped[str] = mapped_column(ForeignKey("provisions.id", ondelete="CASCADE"))
    celex: Mapped[str] = mapped_column(String(32), index=True)
    actor: Mapped[str] = mapped_column(Text)
    action: Mapped[str] = mapped_column(Text)
    deadline: Mapped[str | None] = mapped_column(Text)
    category: Mapped[str | None] = mapped_column(String(64))
    embedding: Mapped[list[float] | None] = mapped_column(Embedding(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    provision: Mapped[Provision] = relationship(back_populates="obligations")


class Policy(Base):
    """A client's internal policy document. Always tenant-scoped."""

    __tablename__ = "policies"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    title: Mapped[str] = mapped_column(Text)
    source_key: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    sections: Mapped[list[PolicySection]] = relationship(
        back_populates="policy", cascade="all, delete-orphan", order_by="PolicySection.position"
    )


class PolicySection(Base):
    __tablename__ = "policy_sections"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    policy_id: Mapped[str] = mapped_column(ForeignKey("policies.id", ondelete="CASCADE"))
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    heading: Mapped[str] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text)
    position: Mapped[int] = mapped_column(Integer)

    policy: Mapped[Policy] = relationship(back_populates="sections")


class GapAnalysis(Base):
    """A gap-analysis job: one policy set checked against one act's obligations."""

    __tablename__ = "gap_analyses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    celex: Mapped[str] = mapped_column(String(32))
    articles: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    status: Mapped[GapStatus] = mapped_column(
        Enum(GapStatus, native_enum=False, length=32), default=GapStatus.PENDING, index=True
    )
    thread_id: Mapped[str] = mapped_column(String(64), default=_uuid)
    requested_by: Mapped[str] = mapped_column(String(128))
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )

    assessments: Mapped[list[Assessment]] = relationship(
        back_populates="gap_analysis", cascade="all, delete-orphan"
    )
    decisions: Mapped[list[ReviewDecision]] = relationship(
        back_populates="gap_analysis", cascade="all, delete-orphan"
    )


class Assessment(Base):
    """Coverage verdict for one obligation within a gap analysis."""

    __tablename__ = "assessments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    gap_analysis_id: Mapped[str] = mapped_column(
        ForeignKey("gap_analyses.id", ondelete="CASCADE"), index=True
    )
    obligation_id: Mapped[str | None] = mapped_column(
        ForeignKey("obligations.id", ondelete="SET NULL"), nullable=True
    )
    provision_ref: Mapped[str] = mapped_column(String(64))
    obligation_text: Mapped[str] = mapped_column(Text)
    coverage: Mapped[Coverage] = mapped_column(Enum(Coverage, native_enum=False, length=16))
    evidence: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    rationale: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    verified: Mapped[bool] = mapped_column(Boolean, default=False)

    gap_analysis: Mapped[GapAnalysis] = relationship(back_populates="assessments")


class ReviewDecision(Base):
    """Analyst decision recorded at the human-review interrupt."""

    __tablename__ = "review_decisions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    gap_analysis_id: Mapped[str] = mapped_column(
        ForeignKey("gap_analyses.id", ondelete="CASCADE"), index=True
    )
    reviewer: Mapped[str] = mapped_column(String(128))
    decision: Mapped[str] = mapped_column(String(16))  # approve | reject
    comment: Mapped[str | None] = mapped_column(Text)
    overrides: Mapped[dict[str, str] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    gap_analysis: Mapped[GapAnalysis] = relationship(back_populates="decisions")


class ChangeEvent(Base):
    """Produced by the change detector when a provision's text changes between versions."""

    __tablename__ = "change_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    celex: Mapped[str] = mapped_column(String(32), index=True)
    ref: Mapped[str] = mapped_column(String(64))
    change_type: Mapped[str] = mapped_column(String(16))  # added | modified | removed
    old_text: Mapped[str | None] = mapped_column(Text)
    new_text: Mapped[str | None] = mapped_column(Text)
    impact: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
