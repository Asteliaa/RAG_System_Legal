# syntax=docker/dockerfile:1.7
# One Dockerfile, two images:
#   --target app           API, agent worker, MCP server, ingestion jobs (no torch)
#   --target model-server  embedding + reranker inference (sentence-transformers, CPU torch)

FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.8.22 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./

# ---------------------------------------------------------------- app
FROM base AS app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY migrations ./migrations
COPY alembic.ini ./
COPY data ./data
COPY web ./web
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev
RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
CMD ["uvicorn", "compliance_assistant.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

# ------------------------------------------------------- model-server
FROM base AS model-server
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra ml --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra ml
RUN useradd --create-home app && mkdir -p /models && chown -R app /app /models
USER app
ENV HF_HOME=/models
EXPOSE 8080
CMD ["uvicorn", "compliance_assistant.model_server:app", "--host", "0.0.0.0", "--port", "8080"]
