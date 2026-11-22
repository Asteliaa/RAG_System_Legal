# Architecture

## Overview

```mermaid
flowchart LR
    subgraph Clients
        UI[Web UI<br/>Margin Notes]
        MCPC[MCP client<br/>Claude Desktop, IDE]
    end

    subgraph Services
        API[FastAPI api<br/>JWT, SSE, jobs]
        W[agent worker]
        MCP[MCP server]
        MS[model-server<br/>bge-m3, bge-reranker]
    end

    subgraph Agents[LangGraph]
        SUP[Supervisor] --> QA[Q&A]
        SUP --> OB[Obligation]
        SUP --> GAP[Policy gap]
        SUP --> CI[Change impact]
        QA & OB & GAP & CI --> VER[Verification]
        VER -- "fail, retries left" --> QA & OB & GAP & CI
        VER --> HR[Human review<br/>interrupt] --> FIN[Finalize]
        VER --> FIN
    end

    subgraph Data
        PG[(PostgreSQL + pgvector<br/>acts, provisions, obligations,<br/>policies, gap analyses)]
        OS[(OpenSearch<br/>BM25 + kNN, alias)]
        S3[(SeaweedFS / S3<br/>raw documents)]
        DDB[(DynamoDB<br/>checkpoints, answer cache)]
        MLF[(MLflow)]
    end

    subgraph Ingestion[Lambda-style handlers]
        U[doc-upload] --> P[doc-parse] --> I[doc-index] --> CD[change-detector]
    end

    UI --> API
    MCPC --> MCP
    API --> Agents
    W --> Agents
    Agents --> PG & OS & DDB
    Agents --> LLM[(OpenAI-compatible LLM<br/>HF Inference / Ollama / vLLM)]
    API & MCP & Agents --> MS
    Ingestion --> S3 & PG & OS
    CD --> CI
```

## Components

| Component | Code | Role |
|---|---|---|
| API | `src/compliance_assistant/api/app.py` | JWT auth (`tenant_id`, `role` claims), Q&A as JSON or SSE stream, obligation extraction, policy upload, gap-analysis jobs, analyst decisions. Serves the web UI at `/`. |
| Agent worker | `worker.py` | Polls Postgres for `pending` / `resume_requested` gap analyses (`SELECT ... FOR UPDATE SKIP LOCKED`), runs or resumes the graph. Stateless: graph state lives in DynamoDB, so any replica can resume any job. |
| Graph | `agents/graph.py`, `agents/nodes.py` | Supervisor routes to one of four agents; Verification checks the output and sends it back (max 2 retries) with feedback; gap analysis stops at a `human_review` interrupt. |
| Tools | `tools.py` | `search_regulations`, `get_provision`, `list_obligations`, `search_client_policies`, `extract_obligations`. Shared by agents, REST and MCP. |
| MCP server | `mcp_server/server.py` | Exposes the four read tools over stdio or streamable HTTP. Tenant comes from a JWT. |
| Retrieval | `retrieval/` | OpenSearch BM25 + HNSW kNN (Lucene engine, filtered during search), fused with Reciprocal Rank Fusion, then cross-encoder reranking. |
| Model server | `model_server.py` | `/embed` (bge-m3, 1024-d) and `/rerank` (bge-reranker-v2-m3). Local stand-in for a SageMaker endpoint. |
| Ingestion | `ingestion/handlers.py` | Four `handler(event, context)` functions; locally chained by `pipeline.py`. |
| Storage | `storage/` | S3 object store (SeaweedFS locally), DynamoDB LangGraph checkpointer (custom `BaseCheckpointSaver`), DynamoDB answer cache with TTL. |
| Evaluation | `eval/` | Golden set, hit@k / MRR, citation accuracy, abstention, optional RAGAS faithfulness, MLflow logging, CI gate. |

## The agent workflow

| Node | Model | What it does | How it is verified |
|---|---|---|---|
| Supervisor | small (`Qwen3-4B-Instruct`) | Routes free text to `qa`, `obligations`, `change_impact` (gap analysis only via its job endpoint). | Unknown routes fall back to `qa`. |
| Q&A | large (`Qwen3-8B`) | Hybrid retrieval, then a streamed answer that must cite `[S#]` sources. | Deterministic: every citation exists, at least one citation. Then an LLM judge checks that claims are supported. On final failure the user gets an explicit "could not verify" with the closest provisions, never an unverified answer. |
| Obligation | large | Extracts actor / action / deadline / category per paragraph into the registry (Postgres + pgvector embeddings). | Each action must share at least 40 % of its content words with the source paragraph. |
| Policy gap | large | For each obligation, retrieves the tenant's policy sections and classifies covered / partial / missing with evidence. | Evidence ids must be among the retrieved sections; coverage other than `missing` needs evidence. Only failing obligations are re-assessed on retry. |
| Change impact | small | Summarises changed provisions (from the change detector) and maps them to affected policy sections. | Affected sections are filtered to the retrieved candidates. |
| Human review | – | `interrupt()` with a coverage summary. The analyst approves or rejects and may override individual verdicts; the graph resumes from the DynamoDB checkpoint. | – |

## Multi-tenancy

* Every request carries a JWT with `tenant_id` and `role` (`analyst` can start jobs, upload policies and decide; `viewer` can read).
* Regulations are indexed with `tenant_id = "public"`, policy sections with their tenant. Every search applies `tenant_id IN (caller, public)` inside OpenSearch (as a kNN pre-filter, not a post-filter).
* Gap analyses, policies and answer-cache keys are scoped by tenant; `search_client_policies` additionally drops any hit from another tenant (defence in depth). Tests cover cross-tenant access.

## Versioning and change detection

Provisions are stored per paragraph with a SHA-256 content hash. Re-ingesting an act creates `version + 1` rows only for changed paragraphs and marks the old rows `is_current = false`. Each difference is a `change_events` row (`added` / `modified` / `removed`); the change-detector handler runs the Change impact agent for every tenant and stores the result on the event.

## Index lifecycle

The application always queries the alias `compliance-docs`. `compliance-ingest reindex` builds `compliance-docs-v<N+1>` from Postgres, then swaps the alias in one atomic `_aliases` call and drops the old index: zero-downtime reindexing.

## Local substitutes for AWS

| AWS (target) | Local (this repo) | Swap |
|---|---|---|
| Amazon Bedrock | Any OpenAI-compatible endpoint (HF Inference Providers by default) | `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL` |
| SageMaker endpoint | `model-server` container | `MODEL_SERVER_URL` |
| Lambda + Step Functions | `ingestion/handlers.py` run by `pipeline.py` | handlers already take `(event, context)` |
| Textract | pdfplumber | `ingestion/parsers.py` |
| S3 | SeaweedFS (S3 API) | `S3_ENDPOINT_URL` unset in AWS |
| DynamoDB | DynamoDB Local | `DYNAMODB_ENDPOINT_URL` unset in AWS |
| RDS PostgreSQL | `pgvector/pgvector:pg16` | `DATABASE_URL` |
| Amazon OpenSearch | OpenSearch 2.19 single node | `OPENSEARCH_URL` |
| EKS | docker compose; `deploy/helm` chart (not deployed) | – |

## Fine-tuning (out of scope for the MVP)

`training/build_training_pairs.py` builds (query, positive, hard negative) triples from the obligation registry, using BM25 neighbours within the same act as hard negatives. The intended next step is a SageMaker training job fine-tuning bge-m3 with `MultipleNegativesRankingLoss`, gated by the same retrieval eval. GPU training, Glue and SageMaker Pipelines are not part of this repository.

## Known limitations

* Golden set: 32 answerable + 2 out-of-scope questions, written by the author from the act texts, so lexical overlap with the source is higher than in real user questions. Treat the numbers as a regression baseline, not a benchmark.
* Only English versions of DORA, MiCA and GDPR are indexed; no consolidated versions or delegated acts (RTS/ITS).
* The answer cache is keyed on the normalised question text, not on semantics.
* The fake LLM exists only to run the full pipeline offline (tests, CI, demo). Generation metrics measured with it say nothing about model quality.
* Checkpoints over 400 KB (DynamoDB item limit) are not split; fine for the gap-analysis sizes used here (≤ 40 obligations).
