from fastapi import APIRouter

from app.config import settings
from app.models.schemas import MetricsResponse, VersionResponse
from app.services.rag_pipeline import rag_pipeline_service

router = APIRouter(tags=["system"])


@router.get("/version", response_model=VersionResponse)
def version() -> VersionResponse:
    return VersionResponse(
        service=settings.APP_NAME,
        version="0.1.0",
        environment=settings.APP_ENV,
        dataset_version=settings.DATASET_VERSION,
        index_version=settings.INDEX_VERSION,
    )


@router.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    current = rag_pipeline_service.metrics
    return MetricsResponse(
        requests_total=current.requests_total,
        retrieve_calls=current.retrieve_calls,
        rerank_calls=current.rerank_calls,
        generate_calls=current.generate_calls,
        ask_calls=current.ask_calls,
        abstentions_total=current.abstentions_total,
    )
