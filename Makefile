.PHONY: install test lint demo up down eval-ci eval

install:            ## dev environment (add `--extra ml --extra eval` for local models / RAGAS)
	uv sync

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

demo:               ## zero-infrastructure demo on http://localhost:8000 (fake LLM, in-memory)
	set -a && . ./.env.demo && set +a && uv run uvicorn compliance_assistant.api.app:app --port 8000

up:                 ## full stack: Postgres, OpenSearch, SeaweedFS (S3), DynamoDB Local, MLflow, models
	docker compose up --build

down:
	docker compose down

eval-ci:            ## the CI retrieval gate, offline
	DATABASE_URL=sqlite:///:memory: SEARCH_BACKEND=memory STORAGE_BACKEND=memory KV_BACKEND=memory \
	LLM_PROVIDER=fake EMBEDDING_PROVIDER=hashing RERANKER_PROVIDER=lexical \
	uv run compliance-eval retrieval --seed --min-hit5 0.85

eval:               ## against the running compose stack (bge-m3 + reranker), logged to MLflow
	MLFLOW_TRACKING_URI=http://localhost:5000 uv run compliance-eval retrieval && \
	MLFLOW_TRACKING_URI=http://localhost:5000 uv run compliance-eval generation
