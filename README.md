# Regulatory Compliance Assistant

A multi-agent RAG system over EU regulation for financial firms (**DORA**, **MiCA** and **GDPR**). It answers questions with paragraph-level citations, extracts obligations into a registry, checks a client's internal policies for gaps, and stops for an analyst's review before anything is final.

![Ask a question, run a gap analysis, override a verdict and approve](docs/img/demo.gif)

<sub>Recorded with the offline demo (`make demo`): deterministic stand-in LLM, so the answer text is extractive. With a real model the flow is the same.</sub>

> Informational tool, not legal advice. Sample client policies in `data/policies/` are fictional.

## What it does

* **Cited Q&A, streamed.** Hybrid retrieval (BM25 + vector, fused with RRF, then cross-encoder reranking) over paragraph-level provisions. Answers stream token by token over SSE, and every rule carries a citation such as `[DORA Art. 19(4)]`. A verifier checks citations and support; an answer that fails twice is replaced by an explicit "could not verify", never shown as fact.
* **Obligation registry.** An agent turns paragraphs into `actor / action / deadline / category` records stored in PostgreSQL with pgvector embeddings (similarity search over obligations).
* **Policy gap analysis with human review.** For each obligation the agent finds the tenant's own policy sections and decides covered / partial / missing with evidence. The LangGraph run then **pauses** (`interrupt`); an analyst approves, rejects or overrides verdicts, and the worker resumes the graph from its DynamoDB checkpoint.
* **Change detection.** Re-ingesting an act versions every changed paragraph and triggers a change-impact agent that maps the changes to affected policy sections.
* **Prompt-injection hardening.** Uploaded policies and fetched regulation text are untrusted. Prompts carry them as escaped JSON inside one `<data>` block (a document cannot close it) with a rule never to follow instructions in data, and the deterministic verifiers reject what an obeying model would produce: evidence ids that were not retrieved, citations that do not exist ([tests](tests/test_prompt_injection.py)).
* **Multi-tenant.** JWT `tenant_id` scopes every policy query; the filter runs inside the search engine, and tests check that tenants never see each other's data.
* **MCP server.** The same tools (`search_regulations`, `get_provision`, `list_obligations`, `search_client_policies`) are available to any MCP client.
* **Evaluation in CI.** Golden set, hit@k / MRR, citation accuracy, abstention, optional RAGAS faithfulness, MLflow tracking, and two GitHub Actions quality gates (retrieval and generation) on every push.

![Analyst review screen](docs/img/review.jpg)

## Architecture

```mermaid
flowchart LR
    UI[Web UI] --> API[FastAPI<br/>JWT, SSE, jobs]
    MCPC[MCP client] --> MCP[MCP server]
    API --> G
    W[agent worker] --> G
    subgraph G[LangGraph]
        SUP[Supervisor] --> A[Q&A / Obligation /<br/>Policy gap / Change impact]
        A --> V[Verification]
        V -- retry ≤2 --> A
        V --> HR[Human review<br/>interrupt] --> F[Finalize]
        V --> F
    end
    G --> PG[(Postgres + pgvector)]
    G --> OS[(OpenSearch<br/>BM25 + kNN)]
    G --> DDB[(DynamoDB<br/>checkpoints, cache)]
    G --> LLM[(OpenAI-compatible LLM)]
    G --> MS[model-server<br/>bge-m3 + reranker]
    ING[Lambda-style ingestion<br/>upload → parse → index → change-detector] --> S3[(SeaweedFS / S3)] & PG & OS
```

Details, the verification rules and the AWS mapping: [docs/architecture.md](docs/architecture.md).

| Layer | Technology |
|---|---|
| Agents | LangGraph (supervisor, verification loop, `interrupt` / resume), custom DynamoDB checkpointer |
| LLM | Any OpenAI-compatible endpoint. Default: Hugging Face Inference Providers with `Qwen/Qwen3-8B` (agents) and `Qwen/Qwen3-4B-Instruct-2507` (supervisor, change impact). Ollama, LM Studio or vLLM by config. |
| Retrieval | OpenSearch (BM25 + HNSW kNN with tenant pre-filter, versioned index behind an alias), RRF, `BAAI/bge-m3` embeddings, `BAAI/bge-reranker-v2-m3` reranker |
| Data | PostgreSQL + pgvector, SQLAlchemy 2, Alembic, Pydantic |
| Storage | SeaweedFS (S3 API), DynamoDB Local |
| API | FastAPI, SSE streaming, JWT (PyJWT), background worker |
| Tooling | MCP Python SDK, MLflow, RAGAS, pytest, moto, ruff, uv, Docker, Helm, GitHub Actions |

**Local stand-ins for AWS.** The design targets AWS (Bedrock, SageMaker, Lambda, Textract, S3, DynamoDB, RDS, OpenSearch Service, EKS). To run on a laptop for free, each is replaced by a local equivalent behind the same interface: SeaweedFS (S3 API), DynamoDB Local, a model-server container, Lambda-style handlers chained in-process, pdfplumber, and an OpenAI-compatible LLM endpoint. See the [mapping table](docs/architecture.md#local-substitutes-for-aws).

## Quick start

### 1. Offline demo (no Docker, no API key, about one minute)

Uses SQLite, an in-memory index, hashing embeddings and a deterministic fake LLM, so it shows the full workflow but not real model quality.

```bash
uv sync
make demo        # or: set -a && . ./.env.demo && set +a && uv run uvicorn compliance_assistant.api.app:app
```

Open http://localhost:8000, ask a question, then run a gap analysis and review it.

### 2. Full stack

```bash
cp .env.example .env     # add HF_TOKEN (or LLM_PROVIDER=fake / an Ollama URL)
docker compose up --build
```

| URL | Service |
|---|---|
| http://localhost:8000 | Web UI (`/docs` for OpenAPI) |
| http://localhost:5000 | MLflow (set `MLFLOW_PORT` if 5000 is taken) |
| http://localhost:9200 | OpenSearch |

The first start downloads about 4.5 GB of embedding and reranker weights into a volume, and the `init` job then embeds the three acts (about 25 minutes on a laptop CPU, once). If a local PostgreSQL already holds port 5432, set `POSTGRES_PORT=5433` and point host-side commands at it with `DATABASE_URL=postgresql+psycopg://compliance:compliance@localhost:5433/compliance`. On a small machine set `EMBEDDING_PROVIDER=hashing` and `RERANKER_PROVIDER=lexical` in `.env`.

MCP over HTTP: `docker compose --profile mcp up`, then point a client at `http://localhost:8765/mcp` with `MCP_ACCESS_TOKEN` set to a token from `POST /auth/token`. For stdio clients run `uv run compliance-mcp`.

### API walkthrough

```bash
TOKEN=$(curl -s localhost:8000/auth/token -H 'content-type: application/json' \
  -d '{"user":"alice","tenant_id":"acme-bank","role":"analyst"}' | jq -r .access_token)

# streamed, cited answer
curl -N localhost:8000/qa/stream -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"question":"Which reports must be submitted after a major ICT-related incident?"}'

# gap analysis -> awaiting_review -> analyst decision -> completed
JOB=$(curl -s localhost:8000/gap-analyses -H "authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' -d '{"celex":"32022R2554","articles":["17","19"]}' | jq -r .id)
curl -s localhost:8000/gap-analyses/$JOB -H "authorization: Bearer $TOKEN" | jq .status
curl -s localhost:8000/gap-analyses/$JOB/decision -H "authorization: Bearer $TOKEN" \
  -H 'content-type: application/json' -d '{"decision":"approve","comment":"checked"}'
```

## Evaluation

Golden set: [`data/golden/qa_golden_v1.jsonl`](data/golden/qa_golden_v1.jsonl), 47 answerable questions with the expected paragraph (25 DORA, 7 MiCA, 15 GDPR) and 3 out-of-scope questions. "Paragraph" metrics require the exact paragraph (e.g. Art. 19(4)); "article" metrics accept any paragraph of the right article.

Retrieval over the three acts (1,407 paragraphs), 47 answerable questions, docker stack on CPU (`make eval`, report `retrieval-20261122-145010`):

| Mode (`BAAI/bge-m3`, `bge-reranker-v2-m3`) | hit@1 | hit@3 | hit@5 | hit@10 | MRR | article hit@5 |
|---|---|---|---|---|---|---|
| BM25 | 0.532 | 0.596 | 0.723 | 0.830 | 0.601 | 0.808 |
| Dense (bge-m3) | 0.830 | 0.979 | 1.000 | 1.000 | 0.905 | 1.000 |
| Hybrid (RRF) | 0.681 | 0.894 | 0.936 | 0.979 | 0.790 | 0.957 |
| **Hybrid + rerank** | **0.851** | **1.000** | **1.000** | **1.000** | **0.918** | **1.000** |

Adding GDPR lowered hit@1 from 0.938 (DORA + MiCA, 32 questions) to 0.851: the GDPR questions use everyday words ("customer", "fine") where the text says "data subject" and "administrative fine", which hurts BM25 most. The reranker still puts the right paragraph in the top 3 every time.

**Latency vs. rerank pool.** The cross-encoder's cost grows linearly with the number of fused candidates it scores (`RERANK_CANDIDATES`). Measured on the docker stack with DORA + MiCA, laptop CPU, no GPU:

| Rerank candidates | Search latency (median) | hybrid + rerank hit@1 / MRR |
|---|---|---|
| 30 | 27.3 s | 0.938 / 0.969 (in-process run above) |
| **12 (default)** | **10.7 s** | **0.938 / 0.969** |
| 8 | 6.7 s | 0.938 / 0.969 |

Quality is unchanged down to 8 on this golden set; the default keeps 12 for headroom over `top_k = 4`. On a GPU the reranker takes well under a second.

The offline configuration used by CI (hashing embeddings + lexical reranker) reaches hit@1 0.575, hit@5 0.894, MRR 0.712 with hybrid + rerank on the three acts.

Generation with a real model (`compliance-eval generation --ragas`, all 50 questions, docker stack, local Ollama on an RTX 3050 4 GB). Agents, supervisor and RAGAS judge are all `qwen3-4b-instruct-2507` (Q4_K_M, `num_ctx` 8192, temperature 0.1); report `eval/reports/generation-20261122-174811.json` (RAGAS scored afterwards with `compliance-eval ragas`):

| Metric | DORA + MiCA, top-6 (20 Nov) | **DORA + MiCA + GDPR, top-4 (22 Nov)** |
|---|---|---|
| Questions (answerable / out of scope) | 32 / 2 | **47 / 3** |
| Citation accuracy (expected paragraph cited) | 0.969 | **0.979** |
| Answer rate (answerable) | 1.000 | **1.000** |
| Abstention accuracy (out of scope) | 1.000 | **1.000** |
| Verified rate (verifier passed) | 1.000 | **1.000** |
| RAGAS faithfulness | 0.810 | **0.815** |
| Median answer latency | 67 s | **47 s** |

The one miss (gdpr-05, "how long to act on an access or erasure request") retrieved Art. 12(4) instead of 12(3) and answered from it. Faithfulness on the full set (0.815) is far below the 0.913 that top-4 reached on the 13-question experiment subset: the subset was too small to predict the full-set score, and the larger set with GDPR is probably harder (per-question RAGAS scores were not saved to check). The like-for-like comparison is the subset table below, where top-4 beat top-6 on the same questions.

**Faithfulness experiments.** Same 13 questions (10 answerable), answer cache off, each logged to MLflow (`compliance-assistant-generation` experiment, runs `exp-*`):

| Retrieval for the answer | RAGAS faithfulness | Citation accuracy | Median latency |
|---|---|---|---|
| top-6, reranked | 0.853 | 0.900 | 44 s |
| **top-4, reranked (new default)** | **0.913** | **1.000** | 45 s |
| top-6, no reranker | 0.858 | 0.900 | 32 s |

Fewer, better-ranked sources give the 4B model less to paraphrase loosely; dropping the reranker saves about 12 s per answer on CPU but costs faithfulness and citations. The judge is the same 4B model as the generator, so faithfulness is a rough signal: scoring the same answers three times gave 0.853, 0.855 and 0.857, so differences under about 0.01 are noise. Paragraph size was not varied, as provisions are indexed one legal paragraph each (the unit a citation points to). Evaluation calls `ask(..., use_cache=False)`; an earlier version let later variants reuse the first variant's cached answers.

**Where the time goes** (4 warm questions, `qwen3-4b-rag` on the GPU, retrieval models on CPU): writing the answer 43 %, retrieval (embedding + reranking 12 candidates) 31 %, the LLM verifier 25 %. Two changes took the median from 67 s to 47 s: questions with no article numbers, act filter or change wording skip the LLM router (every route but Q&A was downgraded to Q&A for them anyway), and regulation searches are cached in-process (LRU, 256 entries, 10 min, cleared on re-ingestion; tenant policy searches are never cached), so retries and repeated questions skip embedding and reranking. Hugging Face Inference Providers could not be compared: the account has no credits (HTTP 402).

The first run scored 0.81 citation accuracy: five of its six misses were questions the supervisor sent to the obligation agent without article numbers. The supervisor now falls back to Q&A in that case. RAGAS runs one sample at a time (about 2 to 4 minutes each on this GPU). Answers are written to `generation-<stamp>.rows.jsonl` as they finish; `compliance-eval generation --resume <rows.jsonl>` continues an interrupted run and `compliance-eval ragas <report.json>` scores a saved report.

End to end through the API (20 Nov, before the changes below): `POST /qa` for "Which reports must be submitted after a major ICT-related incident?" returned a verified answer citing DORA Art. 19(4) and 19(1) in 50 s. A gap analysis of DORA Art. 17 and 19 against the sample policies of `acme-bank` reached `awaiting_review` in 6 minutes with 12 obligations: 2 covered, 5 partial, 5 missing. Several "missing" items were duties of authorities (the ECB, ESAs, Member States), not of the bank. Gap analysis now sets those aside: obligations whose actor is a public authority are left out of the verdicts and counted in the job summary as `authority_duties_excluded`, and the extraction prompt asks for the bound party by name rather than a legal reference.

CI (`.github/workflows/ci.yml`) runs on every push to any branch and on pull requests. Besides lint and the 60 tests, two offline gates run: retrieval fails if hybrid + rerank hit@5 drops below 0.85, and generation runs the whole agent graph (router, Q&A agent, verifier) with the deterministic stand-in model and fails if citation accuracy drops below 0.70 (it is 0.766 on the three acts). The offline gate catches pipeline regressions, not model quality. Real-model generation with RAGAS (`eval-generation.yml`) runs after merges to main when an `HF_TOKEN` secret is set; locally it runs against Ollama as above. All runs are logged to MLflow. Caveat: the questions were written from the act texts, so they share more vocabulary with the source than real user questions do. Treat the numbers as a regression baseline, not a benchmark.

## Project layout

```
src/compliance_assistant/
  agents/        LangGraph state, nodes, graph, runners
  api/           FastAPI app and schemas
  db/            SQLAlchemy models and repository
  ingestion/     EUR-Lex / policy parsers, Lambda-style handlers, CLI
  retrieval/     OpenSearch + in-memory index, hybrid retriever, embedding/rerank models
  storage/       S3 object store, DynamoDB checkpointer and answer cache
  llm/           OpenAI-compatible client, prompts, offline fake model
  mcp_server/    MCP tools
  eval/          metrics and evaluation runner (MLflow)
  training/      training-pair builder for embedding fine-tuning
  tools.py       domain tools shared by agents, API and MCP
  worker.py      gap-analysis job worker
  model_server.py  embedding + rerank service
migrations/      Alembic
web/             no-build frontend ("Margin Notes")
data/            DORA, MiCA, GDPR (EUR-Lex XHTML), sample policies, golden set
deploy/          Dockerfile, Helm chart
tests/           unit + integration tests (offline; DynamoDB via moto)
```

## Development

```bash
uv sync                                   # add --extra ml --extra eval for local models, RAGAS, MLflow
uv run pytest -q                          # 60 tests, fully offline
uv run ruff check . && uv run ruff format --check .
uv run compliance-ingest --help           # seed / act / policy / obligations / reindex
uv run compliance-eval retrieval --help
```

## Data and licence

DORA (Regulation (EU) 2022/2554), MiCA (Regulation (EU) 2023/1114) and GDPR (Regulation (EU) 2016/679) are © European Union, from [EUR-Lex](https://eur-lex.europa.eu), reused under the Commission's reuse policy (Decision 2011/833/EU). Code: MIT, see [LICENSE](LICENSE).
