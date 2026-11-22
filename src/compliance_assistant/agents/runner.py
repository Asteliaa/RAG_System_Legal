"""Entry points that run the graph for the API, the worker and the ingestion pipeline."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from langgraph.types import Command

from compliance_assistant.db import repository as repo
from compliance_assistant.db.models import Assessment, Coverage, GapAnalysis, GapStatus
from compliance_assistant.storage.cache import cache_key

if TYPE_CHECKING:
    from compliance_assistant.container import Container

log = logging.getLogger(__name__)


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}


def _qa_result(state: dict[str, Any]) -> dict[str, Any]:
    if state.get("route") != "qa":
        return {
            "route": state.get("route"),
            "status": state.get("status"),
            "obligations": state.get("obligations"),
            "impact": state.get("impact"),
            "answer": state.get("draft") or None,
        }
    return {
        "route": "qa",
        "answer": state["answer"],
        "citations": state.get("citations", []),
        "status": state.get("status"),
        "attempts": state.get("attempts"),
    }


# ---------------------------------------------------------------------- Q&A


def ask(
    c: Container,
    *,
    tenant_id: str,
    user: str,
    question: str,
    celex: str | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """`use_cache=False` (evaluation) neither reads nor writes the answer cache, so each
    configuration is measured on fresh answers."""
    key = cache_key(tenant_id, question, celex or "")
    if use_cache and (cached := c.cache.get(key)):
        return {**cached, "cached": True}
    state = c.graph.invoke(
        {"request": {"tenant_id": tenant_id, "user": user, "question": question, "celex": celex}},
        _config(f"qa-{uuid.uuid4()}"),
    )
    result = _qa_result(state)
    if use_cache and result.get("status") == "verified":
        c.cache.set(key, result)
    return {**result, "cached": False}


def ask_stream(
    c: Container, *, tenant_id: str, user: str, question: str, celex: str | None = None
) -> Iterator[dict[str, Any]]:
    """Yields events: route, sources, token, retry, verification, final."""
    key = cache_key(tenant_id, question, celex or "")
    if cached := c.cache.get(key):
        yield {"type": "final", **cached, "cached": True}
        return
    config = _config(f"qa-{uuid.uuid4()}")
    request = {"tenant_id": tenant_id, "user": user, "question": question, "celex": celex}
    for mode, chunk in c.graph.stream(
        {"request": request}, config, stream_mode=["custom", "updates"]
    ):
        if mode == "custom":
            yield chunk
    state = c.graph.get_state(config).values
    result = _qa_result(state)
    if result.get("status") == "verified":
        c.cache.set(key, result)
    yield {"type": "final", **result, "cached": False}


# ---------------------------------------------------------------- obligations


def extract_obligations(
    c: Container, *, tenant_id: str, user: str, celex: str, articles: list[str]
) -> dict[str, Any]:
    state = c.graph.invoke(
        {
            "request": {
                "tenant_id": tenant_id,
                "user": user,
                "task": "obligations",
                "celex": celex,
                "articles": articles,
            }
        },
        _config(f"ob-{uuid.uuid4()}"),
    )
    return {
        "obligations": state.get("obligations", []),
        "status": state.get("status"),
        "issues": state.get("verification", {}).get("issues", []),
    }


# --------------------------------------------------------------- gap analysis


def run_gap_job(c: Container, job_id: str, resuming: bool | None = None) -> GapStatus:
    """Advance a gap-analysis job: run until the human-review interrupt, or resume after the
    analyst's decision and finish."""
    with c.sessions.begin() as s:
        job = s.get(GapAnalysis, job_id)
        assert job is not None
        if resuming is None:
            resuming = job.status == GapStatus.RESUME_REQUESTED
        decision = None
        if resuming:
            last = sorted(job.decisions, key=lambda d: d.created_at)[-1]
            decision = {
                "decision": last.decision,
                "reviewer": last.reviewer,
                "comment": last.comment,
                "overrides": last.overrides or {},
            }
        job.status = GapStatus.RUNNING
        thread_id, tenant_id = job.thread_id, job.tenant_id
        celex, articles, user = job.celex, job.articles, job.requested_by

    config = _config(thread_id)
    try:
        if resuming:
            c.graph.invoke(Command(resume=decision), config)
        else:
            c.graph.invoke(
                {
                    "request": {
                        "tenant_id": tenant_id,
                        "user": user,
                        "task": "gap_analysis",
                        "celex": celex,
                        "articles": articles,
                    }
                },
                config,
            )
        snapshot = c.graph.get_state(config)
    except Exception as err:  # noqa: BLE001
        log.exception("Gap analysis %s failed", job_id)
        with c.sessions.begin() as s:
            job = s.get(GapAnalysis, job_id)
            job.status, job.error = GapStatus.FAILED, str(err)
        return GapStatus.FAILED

    values = snapshot.values
    waiting = bool(snapshot.next)
    with c.sessions.begin() as s:
        job = s.get(GapAnalysis, job_id)
        repo.save_assessments(
            s, job, [_to_assessment(a, values) for a in values.get("assessments", [])]
        )
        counts = {k.value: 0 for k in Coverage}
        for a in values.get("assessments", []):
            counts[a["coverage"]] = counts.get(a["coverage"], 0) + 1
        job.summary = {
            **counts,
            "total": len(values.get("assessments", [])),
            "authority_duties_excluded": len(values.get("excluded", [])),
            "verification_issues": values.get("verification", {}).get("issues", []),
        }
        if waiting:
            job.status = GapStatus.AWAITING_REVIEW
        else:
            job.status = (
                GapStatus.COMPLETED if values.get("status") == "approved" else GapStatus.REJECTED
            )
        return job.status


def _to_assessment(a: dict[str, Any], state: dict[str, Any]) -> Assessment:
    issues = " ".join(state.get("verification", {}).get("issues", []))
    coverage = a["coverage"] if a["coverage"] in Coverage._value2member_map_ else "missing"
    return Assessment(
        obligation_id=a["obligation_id"],
        provision_ref=a["ref"],
        obligation_text=a["obligation_text"],
        coverage=Coverage(coverage),
        evidence=a["evidence"],
        rationale=a["rationale"],
        confidence=a["confidence"],
        verified=a["citation"] not in issues,
    )


# -------------------------------------------------------------- change impact


def run_change_impact(c: Container, *, tenant_id: str, celex: str) -> dict[str, Any]:
    state = c.graph.invoke(
        {
            "request": {
                "tenant_id": tenant_id,
                "user": "change-detector",
                "task": "change_impact",
                "celex": celex,
            }
        },
        _config(f"ci-{uuid.uuid4()}"),
    )
    return state.get("impact", {})
