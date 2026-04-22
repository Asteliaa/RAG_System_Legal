# Legal RAG Service · German & EU Law

FastAPI‑сервис для retrieval‑augmented генерации по праву Германии и ЕС с Vue 3 фронтендом для семантического анализа юридических текстов.

---

## Обзор архитектуры

**Основные компоненты:**

- **Backend (FastAPI, `app/`)**
  - Retrieval API (BM25 + dense/hash + RRF)
  - Generation API (LLM + citation‑aware логика)
  - Reranking (heuristic / cross‑encoder placeholder)
  - Abstention (контролируемый отказ)
  - Telemetry + MLflow logging

- **Data & Evaluation (`scripts/`)**
  - `scripts/data.py` — полный pipeline подготовки корпуса (parse → ingest → chunk → manifest → splits)
  - `scripts/eval.py` — оценки retrieval и generation на golden‑запросах

- **Frontend (Vue 3 + TypeScript, `frontend/`)**
  - Дашборд для семантического анализа
  - Панель ответа с привязкой к legal‑passages и их score
  - Visa Legal Intelligence UI с шпаргалкой по визовым сценариям

---

## Конфигурация и LLM

### Базовые настройки

Всё лежит в `.env` и `app/config.py`.

- Offline‑дефолты (без скачивания моделей):
  - `EMBEDDING_PROVIDER=hash`
  - `CHROMA_ENABLED=false`
- Основной каталог артефактов: `data/processed/`

### Подключение LLM (для реальной генерации)

По умолчанию без настроенного `LLM_API_BASE` сервис использует детерминированный шаблон (удобно для тестов). Для настоящей генерации нужен OpenAI‑совместимый endpoint, например Ollama:

```bash
# на хосте
ollama serve
ollama pull qwen2.5:1.5b
```

В `.env`:

```bash
LLM_PROVIDER=api
LLM_MODEL=qwen2.5:1.5b
LLM_API_BASE=http://127.0.0.1:11434
LLM_API_KEY=
```

В Docker‑режиме backend может обращаться к сервису `ollama` по `http://ollama:11434`.

---