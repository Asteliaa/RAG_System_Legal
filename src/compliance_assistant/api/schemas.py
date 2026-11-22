from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class TokenRequest(BaseModel):
    user: str = Field(examples=["alice@acme-bank.example"])
    tenant_id: str = Field(examples=["acme-bank"])
    role: Literal["analyst", "viewer"] = "analyst"


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    celex: str | None = Field(default=None, description="Restrict retrieval to one act")


class Citation(BaseModel):
    citation: str
    celex: str | None
    ref: str | None
    heading: str | None
    quote: str


class AnswerResponse(BaseModel):
    route: str | None
    answer: str | None
    citations: list[Citation] = []
    status: str | None
    cached: bool = False
    obligations: list[dict[str, Any]] | None = None
    impact: dict[str, Any] | None = None


class ObligationRequest(BaseModel):
    celex: str = Field(examples=["32022R2554"])
    articles: list[str] = Field(min_length=1, max_length=20, examples=[["19"]])


class GapAnalysisRequest(BaseModel):
    celex: str = Field(examples=["32022R2554"])
    articles: list[str] | None = Field(
        default=None, max_length=30, description="Defaults to the core DORA articles"
    )


class AssessmentOut(BaseModel):
    obligation_id: str | None
    provision_ref: str
    obligation_text: str
    coverage: str
    evidence: list[dict[str, Any]] | None
    rationale: str
    confidence: float
    verified: bool


class GapAnalysisOut(BaseModel):
    id: str
    status: str
    celex: str
    articles: list[str] | None
    summary: dict[str, Any] | None
    error: str | None
    created_at: datetime
    updated_at: datetime
    assessments: list[AssessmentOut] = []


class ReviewDecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    comment: str | None = None
    overrides: dict[str, Literal["covered", "partial", "missing"]] | None = Field(
        default=None, description="obligation_id -> corrected coverage"
    )
