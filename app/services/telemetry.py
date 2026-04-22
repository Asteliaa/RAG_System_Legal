from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from app.config import settings
from app.models.schemas import AskRequest, AskResponse


def _is_mlflow_reachable(uri: str) -> bool:
    parsed = urlparse(uri)
    if parsed.scheme not in {"http", "https"}:
        # File-based and other local URIs are treated as reachable.
        return True

    probe_url = f"{parsed.scheme}://{parsed.netloc}"
    request = urllib.request.Request(probe_url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=1.5):
            return True
    except urllib.error.URLError:
        return False


def log_ask_event(request: AskRequest, response: AskResponse) -> None:
    """Best-effort MLflow logging for ask calls. Never raises to caller."""
    if not settings.MLFLOW_ENABLED:
        return

    if not _is_mlflow_reachable(settings.MLFLOW_TRACKING_URI):
        return

    try:
        import mlflow
    except Exception:
        return

    try:
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_name = f"{settings.MLFLOW_RUN_NAME_PREFIX}-ask-{stamp}"

        with mlflow.start_run(run_name=run_name, nested=True):
            mlflow.log_param("query", request.query[:200])
            mlflow.log_param("jurisdiction", request.jurisdiction or "none")
            mlflow.log_param("top_k", request.top_k)
            mlflow.log_param("index_version", settings.INDEX_VERSION)
            mlflow.log_param("dataset_version", settings.DATASET_VERSION)
            mlflow.log_param("embedding_model", settings.EMBEDDING_MODEL)
            mlflow.log_param("llm_model", settings.LLM_MODEL)
            mlflow.log_param("retrieval_confidence_threshold", settings.RETRIEVAL_CONFIDENCE_THRESHOLD)
            mlflow.log_param("min_context_chunks", settings.MIN_CONTEXT_CHUNKS)

            if response.detected_intent is not None:
                mlflow.set_tag("query_type", response.detected_intent.query_type)
                mlflow.set_tag("language", response.detected_intent.language)
                mlflow.set_tag("jurisdiction_hint", response.detected_intent.jurisdiction_hint or "none")

            commit_sha = os.environ.get("GIT_COMMIT_SHA", "")
            if commit_sha:
                mlflow.set_tag("commit_sha", commit_sha)
            mlflow.set_tag("run_kind", "runtime_ask")

            chunks = response.retrieval.chunks if response.retrieval is not None else []
            top_score = max((chunk.score for chunk in chunks), default=0.0)
            avg_score = sum(chunk.score for chunk in chunks) / len(chunks) if chunks else 0.0
            mlflow.log_metric("retrieved_chunks", len(chunks))
            mlflow.log_metric("top_retrieval_score", float(top_score))
            mlflow.log_metric("avg_retrieval_score", float(avg_score))
            mlflow.log_metric("abstained", 1.0 if response.abstained else 0.0)
            mlflow.log_metric("latency_ms", float(response.latency_ms))

            artifact_payload = {
                "query": request.query,
                "jurisdiction": request.jurisdiction,
                "top_k": request.top_k,
                "abstained": response.abstained,
                "abstention_reason": response.abstention_reason,
                "confidence": response.confidence,
                "detected_intent": response.detected_intent.model_dump() if response.detected_intent else None,
                "retrieval": response.retrieval.model_dump() if response.retrieval else None,
                "citations": [citation.model_dump() for citation in response.citations],
            }

            artifact_dir = Path("output") / "mlflow"
            artifact_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = artifact_dir / f"ask_event_{stamp}.json"
            artifact_path.write_text(json.dumps(artifact_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(artifact_path), artifact_path="runtime")
    except Exception:
        # Keep pipeline behavior stable if tracking is unavailable.
        return
