from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "legal-rag-service"
    APP_ENV: str = "dev"
    APP_HOST: str = "127.0.0.1"
    APP_PORT: int = 8000
    API_PREFIX: str = "/api"

    DATA_DIR: str = "data"
    INDEX_VERSION: str = "v2_hgb"
    DATASET_VERSION: str = "v2_hgb"

    DENSE_PROVIDER: str = "chroma"
    EMBEDDING_PROVIDER: str = "hash"
    CHROMA_HOST: str = "127.0.0.1"
    CHROMA_PORT: int = 8001
    CHROMA_COLLECTION: str = "legal_chunks"
    EMBEDDING_MODEL: str = "nlpaueb/legal-bert-base-uncased"
    CHROMA_ENABLED: bool = False
    EMBEDDING_DIM: int = 768

    BM25_K1: float = 1.5
    BM25_B: float = 0.75
    DEFAULT_TOP_K: int = 10
    RERANK_TOP_N: int = 20
    RRF_K: int = 60
    RRF_ALPHA: float = 0.72
    JURISDICTION_MATCH_FULL: float = 1.0
    JURISDICTION_MATCH_PARTIAL: float = 0.7
    JURISDICTION_MISMATCH: float = 0.5

    LLM_PROVIDER: str = "api"
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_API_BASE: str = ""
    LLM_API_KEY: str = ""
    TOP_SCORE_THRESHOLD: float = 0.0
    LLM_TIMEOUT_SECONDS: float = 20.0
    RETRIEVAL_CONFIDENCE_THRESHOLD: float = 0.35
    MIN_CONTEXT_CHUNKS: int = 2

    MLFLOW_ENABLED: bool = False
    MLFLOW_TRACKING_URI: str = "http://127.0.0.1:5000"
    MLFLOW_EXPERIMENT_NAME: str = "legal-rag-v1"
    MLFLOW_RUN_NAME_PREFIX: str = "legal-rag"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()