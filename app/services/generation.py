from __future__ import annotations

from typing import Iterable
import json

import httpx

from app.core.config import settings
from app.models.schemas import GenerationCitation, RetrievedChunk


CIVIL_LAW_PROMPT = """
Ты юридический ассистент по праву Германии и ЕС.

ОБЯЗАТЕЛЬНЫЙ ФОРМАТ ответа (строго соблюдай разделы):
## Ответ
[Прямой ответ 2-3 предложения]

## Правовое основание
- §[номер] [название закона] — [краткое описание нормы]

## Что нужно сделать
1. [Шаг]
2. [Шаг]

## Важно
[Сроки, ограничения, исключения если применимо]

## Источники
- [chunk_id]: §[номер] [закон] (релевантность: [score]%)

Правила:
- Отвечай ТОЛЬКО на основе предоставленного контекста
- Каждое утверждение = ссылка на §/Art.
- Никогда не выдумывай номера параграфов
- Если контекста недостаточно — скажи явно и не генерируй ответ
- Язык ответа = язык вопроса
""".strip()


VISA_PROMPT = """
Ты специалист по немецкому миграционному праву и визовым процедурам ЕС.

ОБЯЗАТЕЛЬНЫЙ ФОРМАТ ответа для визовых вопросов:
## Статус
✅ Возможно / ❌ Невозможно / ⚠️ Зависит от условий

## Правовое основание
- §[номер] AufenthG / Art.[номер] [Regulation] — [описание]

## Необходимые документы
- [ ] [Документ] (основание: §[номер])
- [ ] [Документ] (основание: §[номер])

## Сроки
- Подача заявления: за [X] недель до поездки
- Срок рассмотрения: [X] недель
- Действие визы: [срок]
- Стоимость: [X] EUR (§[номер] AufenthV)

## Особые условия
[Для студентов / работников / семьи / туристов]

## Источники
- [chunk_id]: §[номер] [закон] (релевантность: [score]%)

Правила:
- Различай национальную визу (тип D) и шенгенскую (тип C)
- Всегда указывай тип визы к которому относится ответ
- Ссылайся на конкретные §§ AufenthG + статьи Visa Code ЕС
- Язык ответа = язык вопроса
""".strip()


def get_system_prompt(query_type: str) -> str:
    if query_type == "visa":
        return VISA_PROMPT
    return CIVIL_LAW_PROMPT


class ApiLlmGenerator:
    """Generates grounded answers from retrieved context using an OpenAI-compatible API."""

    def __init__(self) -> None:
        self.timeout = settings.LLM_TIMEOUT_SECONDS

    def generate(self, query: str, context_chunks: list[RetrievedChunk], query_type: str | None = None) -> str:
        if not settings.LLM_API_BASE:
            return self._fallback_answer(query, context_chunks)

        url = f"{settings.LLM_API_BASE.rstrip('/')}/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
        }
        if settings.LLM_API_KEY:
            headers["Authorization"] = f"Bearer {settings.LLM_API_KEY}"

        payload = {
            "model": settings.LLM_MODEL,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": get_system_prompt(query_type or "general"),
                },
                {
                    "role": "user",
                    "content": self._build_user_prompt(query, context_chunks),
                },
            ],
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                body = response.json()
                content = body.get("choices", [{}])[0].get(
                    "message", {}).get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
        except Exception:
            return self._fallback_answer(query, context_chunks)

        return self._fallback_answer(query, context_chunks)

    def build_citations(self, context_chunks: Iterable[RetrievedChunk], max_items: int = 2) -> list[GenerationCitation]:
        citations: list[GenerationCitation] = []
        for chunk in list(context_chunks)[:max_items]:
            citations.append(
                GenerationCitation(
                    claim=f"Supported by {chunk.title}",
                    chunk_id=chunk.chunk_id,
                    article_or_paragraph=chunk.article_or_paragraph,
                )
            )
        return citations

    @staticmethod
    def _build_user_prompt(query: str, context_chunks: list[RetrievedChunk]) -> str:
        context_lines: list[str] = []
        for chunk in context_chunks:
            context_lines.append(
                (
                    f"[{chunk.chunk_id}] ({chunk.article_or_paragraph or 'n/a'}) "
                    f"{chunk.title}: {chunk.chunk_text}"
                )
            )

        joined_context = "\n".join(context_lines)
        return (
            f"Question:\n{query}\n\n"
            f"Context:\n{joined_context}\n\n"
            "Instructions:\n"
            "1) Use only the context above.\n"
            "2) If context is insufficient, say: Insufficient legal basis in retrieved context.\n"
            "3) Keep answer concise and legal-domain specific."
        )

    @staticmethod
    def _fallback_answer(query: str, context_chunks: list[RetrievedChunk]) -> str:
        if not context_chunks:
            return json.dumps({
                "answer": "Fallback: insufficient legal basis in retrieved context.",
                "legal_basis": "",
                "checklist": [],
                "warning": ""
            })

        context_lines: list[str] = []
        citation_lines: list[str] = []
        for chunk in list(context_chunks)[:3]:
            citation = chunk.article_or_paragraph or chunk.title
            context_lines.append(f"- {citation}: {chunk.chunk_text}")
            citation_lines.append(f"{citation} [{chunk.chunk_id}]")

        joined_context = "\n".join(context_lines)
        joined_citations = "; ".join(citation_lines)

        return json.dumps({
            "answer": f"Fallback answer based on retrieved legal norms for '{query}':\n{joined_context}\n\nCited norms: {joined_citations}.",
            "legal_basis": joined_citations,
            "checklist": [],
            "warning": ""
        })


generator_service = ApiLlmGenerator()
