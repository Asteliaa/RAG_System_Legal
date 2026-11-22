"""Embedding + reranking inference service (local stand-in for a SageMaker endpoint).

    uvicorn compliance_assistant.model_server:app --port 8080

Models are loaded once at start-up: BAAI/bge-m3 (1024-d dense) and BAAI/bge-reranker-v2-m3.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from compliance_assistant.config import get_settings

_models: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):  # type: ignore[no-untyped-def]
    from compliance_assistant.retrieval.models import (
        CrossEncoderReranker,
        SentenceTransformerEmbedder,
    )

    s = get_settings()
    _models["embedder"] = SentenceTransformerEmbedder(s.embedding_model, s.embedding_dim)
    _models["reranker"] = CrossEncoderReranker(s.reranker_model)
    yield
    _models.clear()


app = FastAPI(title="Model server", lifespan=lifespan)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(max_length=64)
    is_query: bool = False


class RerankRequest(BaseModel):
    query: str
    documents: list[str] = Field(max_length=100)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "loaded": sorted(_models)}


@app.post("/embed")
def embed(body: EmbedRequest) -> dict[str, Any]:
    return {"embeddings": _models["embedder"].embed_documents(body.texts)}


@app.post("/rerank")
def rerank(body: RerankRequest) -> dict[str, Any]:
    return {"scores": _models["reranker"].score(body.query, body.documents)}
