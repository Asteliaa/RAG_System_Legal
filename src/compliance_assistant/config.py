"""Application settings, loaded from environment variables (and `.env`)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    env: Literal["local", "test", "ci", "prod"] = "local"

    # --- Auth -------------------------------------------------------------
    jwt_secret: str = "change-me-in-production-please-32b"
    jwt_algorithm: str = "HS256"
    jwt_ttl_minutes: int = 60 * 8
    # Dev-only endpoint that issues tokens (stands in for Cognito / an IdP).
    enable_dev_token_endpoint: bool = True

    # --- PostgreSQL + pgvector -------------------------------------------
    database_url: str = "postgresql+psycopg://compliance:compliance@localhost:5432/compliance"

    # --- OpenSearch -------------------------------------------------------
    # "memory" keeps an in-process BM25 + kNN index (tests, quick demos).
    search_backend: Literal["opensearch", "memory"] = "opensearch"
    opensearch_url: str = "http://localhost:9200"
    opensearch_alias: str = "compliance-docs"

    # --- Object storage (S3; SeaweedFS locally) --------------------------
    storage_backend: Literal["s3", "memory"] = "s3"
    s3_endpoint_url: str | None = "http://localhost:8333"
    s3_bucket: str = "compliance-documents"
    aws_access_key_id: str = "localdev"
    aws_secret_access_key: str = "localdev"
    aws_region: str = "eu-central-1"

    # --- DynamoDB (checkpoints + answer cache) ---------------------------
    kv_backend: Literal["dynamodb", "memory"] = "dynamodb"
    dynamodb_endpoint_url: str | None = "http://localhost:8001"
    checkpoint_table: str = "agent-checkpoints"
    cache_table: str = "answer-cache"
    cache_ttl_seconds: int = 60 * 60 * 24

    # --- LLM (OpenAI-compatible endpoint) --------------------------------
    # huggingface: Hugging Face Inference Providers router.
    # openai_compatible: Ollama / LM Studio / vLLM / llama.cpp / TGI.
    # fake: deterministic offline model for tests and demos without a key.
    llm_provider: Literal["huggingface", "openai_compatible", "fake"] = "huggingface"
    llm_base_url: str = "https://router.huggingface.co/v1"
    # HF_TOKEN is accepted too, so one .env works for docker compose and `uv run`.
    llm_api_key: str = Field(default="", validation_alias=AliasChoices("LLM_API_KEY", "HF_TOKEN"))
    llm_model: str = "Qwen/Qwen3-8B"  # Q&A, obligations, gap analysis, verification
    llm_small_model: str = "Qwen/Qwen3-4B-Instruct-2507"  # supervisor, change impact
    llm_temperature: float = 0.1
    llm_timeout_seconds: float = 120.0
    # Qwen3 reasoning (<think>) is slow on small hardware; off unless set to true.
    llm_thinking: bool = False

    # --- Embeddings + reranker -------------------------------------------
    # remote: the model-server container (stands in for a SageMaker endpoint).
    # local: load sentence-transformers in-process.
    # hashing: dependency-free lexical embedding for tests / CI.
    embedding_provider: Literal["remote", "local", "hashing"] = "remote"
    model_server_url: str = "http://localhost:8080"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    reranker_provider: Literal["remote", "local", "lexical", "none"] = "remote"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # --- Retrieval / agent behaviour -------------------------------------
    retrieval_candidates: int = Field(default=30, ge=1)
    retrieval_top_k: int = Field(default=4, ge=1)  # 4 beat 6 on RAGAS faithfulness, see README
    # Only the best fused candidates go to the cross-encoder: its cost is linear in this.
    rerank_candidates: int = Field(default=12, ge=1)
    retrieval_cache_size: int = Field(default=256, ge=0)  # 0 turns the cache off
    retrieval_cache_ttl_seconds: int = Field(default=600, ge=1)
    max_verification_retries: int = 2
    # Run gap-analysis jobs inside the API process (single-container demo) instead of the
    # separate agent worker.
    inline_jobs: bool = False
    # On API start-up, create tables (SQLite only) and ingest data/ if the DB is empty.
    # Used for the zero-infrastructure demo (`make demo`).
    demo_seed: bool = False
    worker_poll_seconds: float = 2.0

    # --- Evaluation -------------------------------------------------------
    mlflow_tracking_uri: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
