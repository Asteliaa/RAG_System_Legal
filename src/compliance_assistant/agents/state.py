from __future__ import annotations

from typing import Any, Literal, TypedDict

Route = Literal["qa", "obligations", "gap_analysis", "change_impact"]


class Request(TypedDict, total=False):
    tenant_id: str
    user: str
    question: str
    task: Route | None  # explicit task skips LLM routing
    celex: str | None
    articles: list[str] | None


class Verification(TypedDict, total=False):
    passed: bool
    issues: list[str]
    feedback: str
    issues_ids: list[str]


class AgentState(TypedDict, total=False):
    request: Request
    route: Route
    route_reason: str
    attempts: int
    feedback: str | None
    verification: Verification
    # Q&A
    sources: list[dict[str, Any]]
    draft: str
    answer: str
    citations: list[dict[str, Any]]
    # obligations
    obligations: list[dict[str, Any]]
    # gap analysis
    assessments: list[dict[str, Any]]
    excluded: list[dict[str, Any]]  # duties of authorities, kept out of the verdicts
    review: dict[str, Any]
    # change impact
    impact: dict[str, Any]
    status: str
