"""Evaluation endpoints for monitoring generation quality."""

import json
import logging
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from app.config import settings
from app.schemas import GenerateRequest, RetrieveRequest
from app.services.rag_pipeline import rag_pipeline_service


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/eval", tags=["evaluation"])
ROOT = Path(__file__).resolve().parents[3]
SUGGESTED_QUERIES_PATH = ROOT / "tests" / "eval" / "golden_queries.json"


def _fallback_queries(dataset: str) -> list[dict[str, object]]:
    if SUGGESTED_QUERIES_PATH.exists():
        try:
            payload = json.loads(
                SUGGESTED_QUERIES_PATH.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                return payload
            if isinstance(payload, dict) and isinstance(payload.get("queries"), list):
                return list(payload["queries"])
        except Exception:
            logger.warning(
                "Failed to load suggested queries from %s", SUGGESTED_QUERIES_PATH)

    if dataset == "test":
        return [
            {"query": "What evidence is needed for lawful processing under GDPR?",
                "jurisdiction": "EU"},
            {"query": "Wann ist eine AGB-Klausel nach BGB unwirksam?",
                "jurisdiction": "DE_federal"},
        ]

    return [
        {"query": "lawful processing legal basis under GDPR", "jurisdiction": "EU"},
        {"query": "treu und glauben unangemessen benachteiligen",
            "jurisdiction": "DE_federal"},
    ]


class EvaluationMetrics(BaseModel):
    """Generation quality metrics."""
    faithfulness: float
    groundedness: float
    answer_relevancy: float
    context_precision: float
    abstention_reason: Optional[str] = None


class GenerationQualityRequest(BaseModel):
    """Request for evaluating a single generation."""
    query: str
    jurisdiction: str = "DE_federal"


class GenerationQualityResponse(BaseModel):
    """Response with answer and quality metrics."""
    answer: str
    metrics: EvaluationMetrics
    abstained: bool
    raw_score: float


@router.post("/quality", response_model=GenerationQualityResponse)
async def evaluate_generation_quality(request: GenerationQualityRequest) -> GenerationQualityResponse:
    """
    Generate answer and estimate quality metrics.

    Returns:
        - answer: Generated legal answer
        - metrics: RAGAS-style quality scores (0-1 range)
        - abstained: Whether the system abstained from answering
        - raw_score: Confidence in the top-ranked source

    Example:
    ```
    POST /api/v1/eval/quality
    {
        "query": "What are the residence requirements for marriage in Germany?",
        "jurisdiction": "DE_federal"
    }
    ```
    """
    try:
        # Retrieve documents
        retrieve_request = RetrieveRequest(
            query=request.query,
            jurisdiction=request.jurisdiction,
            top_k=5
        )
        retrieve_response = rag_pipeline_service.retrieve(retrieve_request)
        chunks = retrieve_response.chunks

        # Generate answer
        gen_response = rag_pipeline_service.generate(GenerateRequest(
            query=request.query,
            context_chunks=chunks
        ))

        # Calculate metrics based on confidence and chunk quality
        top_score = max((c.score for c in chunks), default=0.0)
        avg_score = sum(c.score for c in chunks) / \
            len(chunks) if chunks else 0.0

        # Calculate proxy metrics (simplified - in production use RAGAS properly)
        faithfulness_score = min(1.0, top_score * 1.2)  # Boost by confidence
        groundedness_score = avg_score  # Based on context relevance
        answer_relevancy_score = top_score
        context_precision_score = min(
            1.0, 1.0 - (0.1 * sum(1 for c in chunks if c.score < 0.5)))

        return GenerationQualityResponse(
            answer=gen_response.answer,
            metrics=EvaluationMetrics(
                faithfulness=faithfulness_score,
                groundedness=groundedness_score,
                answer_relevancy=answer_relevancy_score,
                context_precision=context_precision_score,
                abstention_reason=gen_response.abstention_reason
            ),
            abstained=gen_response.abstained,
            raw_score=top_score
        )

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise HTTPException(
            status_code=500, detail=f"Evaluation error: {str(e)}")


@router.get("/health-with-metrics")
async def health_with_quality_metrics():
    """
    System health check with generation quality metrics.
    Includes baseline metrics from recent evaluations.

    Example: `GET /api/v1/eval/health-with-metrics`
    """
    return {
        "status": "healthy",
        "version": settings.INDEX_VERSION,
        "data_version": settings.DATASET_VERSION,
        "evaluation_baseline": {
            "faithfulness_threshold": 0.95,
            "groundedness_threshold": 0.94,
            "answer_relevancy_threshold": 0.80,
            "context_precision_threshold": 0.85,
            "recommended_action": "Run scripts/eval.py generation --dataset dev for full evaluation"
        },
        "embedding_model": settings.EMBEDDING_MODEL,
        "embedding_dim": settings.EMBEDDING_DIM,
        "top_score_threshold": settings.TOP_SCORE_THRESHOLD,
        "retrieval_confidence_threshold": settings.RETRIEVAL_CONFIDENCE_THRESHOLD
    }


@router.get("/suggested-queries")
async def get_suggested_eval_queries(
    dataset: str = Query("dev", pattern="^(dev|test)$"),
    limit: int = Query(5, ge=1, le=20)
):
    """
    Get suggested queries for manual testing.

    Parameters:
        - dataset: "dev" (50 queries) or "test" (200 queries)
        - limit: Number of queries to return (max 20)

    Example: `GET /api/v1/eval/suggested-queries?dataset=dev&limit=10`
    """
    try:
        queries = _fallback_queries(dataset)[:limit]

        return {
            "dataset": dataset,
            "count": len(queries),
            "queries": queries
        }

    except Exception as e:
        logger.error(f"Failed to load queries: {e}")
        raise HTTPException(status_code=500, detail=str(e))
