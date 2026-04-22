from fastapi import APIRouter

from app.models.schemas import (
    AskRequest,
    AskResponse,
    GenerateRequest,
    GenerateResponse,
    RerankRequest,
    RerankResponse,
    RetrieveRequest,
    RetrieveResponse,
)
from app.services.rag_pipeline import rag_pipeline_service

router = APIRouter(tags=["rag"])


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve(request: RetrieveRequest) -> RetrieveResponse:
    return rag_pipeline_service.retrieve(request)


@router.post("/rerank", response_model=RerankResponse)
def rerank(request: RerankRequest) -> RerankResponse:
    return rag_pipeline_service.rerank(request)


@router.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest) -> GenerateResponse:
    return rag_pipeline_service.generate(request)


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    return rag_pipeline_service.ask(request)
