"""FastAPI service: auth, cited Q&A (JSON + SSE streaming), obligations, policies,
gap-analysis jobs and analyst review decisions."""

from __future__ import annotations

import base64
import json
import logging
import os
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, UploadFile, status
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from compliance_assistant.agents import runner
from compliance_assistant.api.schemas import (
    AnswerResponse,
    AssessmentOut,
    GapAnalysisOut,
    GapAnalysisRequest,
    ObligationRequest,
    QuestionRequest,
    ReviewDecisionRequest,
    TokenRequest,
    TokenResponse,
)
from compliance_assistant.container import Container, get_container
from compliance_assistant.db import repository as repo
from compliance_assistant.db.models import GapAnalysis, GapStatus
from compliance_assistant.ingestion.pipeline import run_pipeline
from compliance_assistant.security import Principal, current_principal, issue_token, require_analyst

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):  # type: ignore[no-untyped-def]
    c = get_container()
    if c.settings.demo_seed:
        from compliance_assistant.ingestion.pipeline import seed

        if c.settings.database_url.startswith("sqlite"):
            c.create_schema()
        with c.sessions() as s:
            empty = not repo.list_acts(s)
        if empty:
            log.info("Seeding demo data: %s", seed(c))
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Regulatory Compliance Assistant",
    version="0.1.0",
    description="Multi-agent RAG over EU financial regulation (DORA, MiCA). "
    "Answers cite provisions; gap analyses stop for analyst review. Not legal advice.",
)


def container() -> Container:
    return get_container()


# ------------------------------------------------------------------- system


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/auth/token", response_model=TokenResponse, tags=["auth"])
def dev_token(body: TokenRequest, c: Container = Depends(container)) -> TokenResponse:
    """Issue a JWT for local development (stands in for an identity provider)."""
    if not c.settings.enable_dev_token_endpoint:
        raise HTTPException(status.HTTP_404_NOT_FOUND)
    return TokenResponse(
        access_token=issue_token(
            c.settings, user=body.user, tenant_id=body.tenant_id, role=body.role
        )
    )


# -------------------------------------------------------------- regulations


@app.get("/acts", tags=["regulations"])
def list_acts(_: Principal = Depends(current_principal), c: Container = Depends(container)):
    return c.tools.list_acts()


@app.get("/acts/{celex}/provisions/{ref}", tags=["regulations"])
def get_provision(
    celex: str,
    ref: str,
    _: Principal = Depends(current_principal),
    c: Container = Depends(container),
) -> dict[str, Any]:
    p = c.tools.get_provision(celex, ref)
    if p is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Provision not found")
    return p


@app.get("/search", tags=["regulations"])
def search(
    q: str,
    celex: str | None = None,
    top_k: int = 6,
    p: Principal = Depends(current_principal),
    c: Container = Depends(container),
):
    return c.tools.search_regulations(q, tenant_id=p.tenant_id, celex=celex, top_k=top_k)


@app.get("/changes", tags=["regulations"])
def list_changes(
    celex: str | None = None,
    p: Principal = Depends(current_principal),
    c: Container = Depends(container),
):
    with c.sessions() as s:
        return [
            {
                "id": e.id,
                "celex": e.celex,
                "ref": e.ref,
                "change_type": e.change_type,
                "created_at": e.created_at,
                "impact": (e.impact or {}).get(p.tenant_id),
            }
            for e in repo.list_change_events(s, celex)
        ]


# ---------------------------------------------------------------------- Q&A


@app.post("/qa", response_model=AnswerResponse, tags=["qa"])
def ask(
    body: QuestionRequest,
    p: Principal = Depends(current_principal),
    c: Container = Depends(container),
):
    return runner.ask(
        c, tenant_id=p.tenant_id, user=p.user, question=body.question, celex=body.celex
    )


@app.post("/qa/stream", tags=["qa"])
def ask_stream(
    body: QuestionRequest,
    p: Principal = Depends(current_principal),
    c: Container = Depends(container),
):
    """Server-Sent Events: `route`, `sources`, `token`, `retry`, `verification`, `final`."""

    def events() -> Iterator[str]:
        try:
            for ev in runner.ask_stream(
                c, tenant_id=p.tenant_id, user=p.user, question=body.question, celex=body.celex
            ):
                yield f"event: {ev['type']}\ndata: {json.dumps(ev, default=str)}\n\n"
        except Exception as err:  # noqa: BLE001
            log.exception("stream failed")
            yield f"event: error\ndata: {json.dumps({'error': str(err)})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# -------------------------------------------------------------- obligations


@app.get("/obligations", tags=["obligations"])
def list_obligations(
    celex: str,
    articles: str | None = None,
    _: Principal = Depends(current_principal),
    c: Container = Depends(container),
):
    arts = [a.strip() for a in articles.split(",")] if articles else None
    return c.tools.list_obligations(celex, arts)


@app.post("/obligations/extract", tags=["obligations"])
def extract_obligations(
    body: ObligationRequest,
    p: Principal = Depends(require_analyst),
    c: Container = Depends(container),
):
    return runner.extract_obligations(
        c, tenant_id=p.tenant_id, user=p.user, celex=body.celex, articles=body.articles
    )


# ----------------------------------------------------------------- policies


@app.get("/policies", tags=["policies"])
def list_policies(p: Principal = Depends(current_principal), c: Container = Depends(container)):
    with c.sessions() as s:
        return [
            {
                "id": pol.id,
                "title": pol.title,
                "sections": len(pol.sections),
                "created_at": pol.created_at,
            }
            for pol in repo.list_policies(s, p.tenant_id)
        ]


@app.post("/policies", status_code=status.HTTP_201_CREATED, tags=["policies"])
async def upload_policy(
    file: UploadFile, p: Principal = Depends(require_analyst), c: Container = Depends(container)
):
    """Upload a Markdown / text / PDF policy for the caller's tenant and index it."""
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Max 10 MB")
    event = run_pipeline(
        {
            "kind": "policy",
            "filename": file.filename or "policy.md",
            "tenant_id": p.tenant_id,
            "content_b64": base64.b64encode(data).decode(),
        },
        c,
        detect_changes=False,
    )
    return {"policy_id": event["policy_id"], "sections": event["section_count"]}


# ------------------------------------------------------------- gap analyses


def _job_out(job: GapAnalysis) -> GapAnalysisOut:
    return GapAnalysisOut(
        id=job.id,
        status=job.status.value,
        celex=job.celex,
        articles=job.articles,
        summary=job.summary,
        error=job.error,
        created_at=job.created_at,
        updated_at=job.updated_at,
        assessments=[
            AssessmentOut(
                obligation_id=a.obligation_id,
                provision_ref=a.provision_ref,
                obligation_text=a.obligation_text,
                coverage=a.coverage.value,
                evidence=a.evidence,
                rationale=a.rationale,
                confidence=a.confidence,
                verified=a.verified,
            )
            for a in job.assessments
        ],
    )


@app.post(
    "/gap-analyses",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=GapAnalysisOut,
    tags=["gap-analysis"],
)
def create_gap_analysis(
    body: GapAnalysisRequest,
    background: BackgroundTasks,
    p: Principal = Depends(require_analyst),
    c: Container = Depends(container),
):
    with c.sessions.begin() as s:
        if repo.get_act(s, body.celex) is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown act {body.celex}")
        job = repo.create_gap_analysis(
            s, tenant_id=p.tenant_id, celex=body.celex, articles=body.articles, requested_by=p.user
        )
        out = _job_out(job)
    if c.settings.inline_jobs:
        background.add_task(runner.run_gap_job, c, out.id)
    return out


@app.get("/gap-analyses", response_model=list[GapAnalysisOut], tags=["gap-analysis"])
def list_gap_analyses(
    limit: int = 20, p: Principal = Depends(current_principal), c: Container = Depends(container)
):
    with c.sessions() as s:
        return [_job_out(j) for j in repo.list_gap_analyses(s, p.tenant_id, limit)]


@app.get("/gap-analyses/{job_id}", response_model=GapAnalysisOut, tags=["gap-analysis"])
def get_gap_analysis(
    job_id: str, p: Principal = Depends(current_principal), c: Container = Depends(container)
):
    with c.sessions() as s:
        job = repo.get_gap_analysis(s, job_id, p.tenant_id)
        if job is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Gap analysis not found")
        return _job_out(job)


@app.post(
    "/gap-analyses/{job_id}/decision",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=GapAnalysisOut,
    tags=["gap-analysis"],
)
def decide(
    job_id: str,
    body: ReviewDecisionRequest,
    background: BackgroundTasks,
    p: Principal = Depends(require_analyst),
    c: Container = Depends(container),
):
    """Record the analyst's decision; the worker resumes the paused graph from its checkpoint."""
    with c.sessions.begin() as s:
        job = repo.get_gap_analysis(s, job_id, p.tenant_id)
        if job is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Gap analysis not found")
        if job.status != GapStatus.AWAITING_REVIEW:
            raise HTTPException(status.HTTP_409_CONFLICT, f"Job is {job.status.value}")
        repo.add_review_decision(
            s,
            job,
            reviewer=p.user,
            decision=body.decision,
            comment=body.comment,
            overrides=body.overrides,
        )
        job.status = GapStatus.RESUME_REQUESTED
        out = _job_out(job)
    if c.settings.inline_jobs:
        background.add_task(runner.run_gap_job, c, job_id)
    return out


# ----------------------------------------------------------------- frontend

_WEB_DIR = Path(os.environ.get("WEB_DIR", Path(__file__).resolve().parents[3] / "web"))
if _WEB_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=_WEB_DIR, html=True), name="ui")

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/ui/")
