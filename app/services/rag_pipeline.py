from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from app.config import settings
from app.schemas import (
    AskRequest,
    AskResponse,
    Citation,
    DetectedIntent,
    GenerateRequest,
    GenerateResponse,
    RerankRequest,
    RerankResponse,
    RetrieveRequest,
    RetrieveResponse,
    RetrievedChunk,
)
from app.services.generation import generator_service
from app.services.reranker import reranker_service
from app.services.retrieval import CorpusStore, HybridRetriever
from app.services.telemetry import log_ask_event


@dataclass
class PipelineMetrics:
    requests_total: int = 0
    retrieve_calls: int = 0
    rerank_calls: int = 0
    generate_calls: int = 0
    ask_calls: int = 0
    abstentions_total: int = 0


def detect_query_type(query: str) -> str:
    return detect_query_intent(query)["query_type"]


VISA_KEYWORDS = [
    "visum",
    "visa",
    "aufenthaltserlaubnis",
    "niederlassungserlaubnis",
    "aufenthaltstitel",
    "einreise",
    "ausländerbehörde",
    "blue card",
    "aufenthaltsgesetz",
    "студент",
    "работа",
    "виза",
    "визы",
    "виз",
    "разрешение",
    "aufenthalt",
    "zulassung",
    "immatrikulation",
    "студенческая",
    "воссоединение",
    "семья",
    "tourist",
    "schengen",
    "residence",
]


def detect_query_intent(query: str) -> dict:
    query_lower = query.lower()

    language = "other"
    if any("а" <= char <= "я" or "А" <= char <= "Я" for char in query):
        language = "ru"
    elif any(token in query_lower for token in ["der", "die", "das", "und", "für", "wie", "welche", "visum", "aufenthalt"]):
        language = "de"
    elif any(token in query_lower for token in ["what", "how", "visa", "residence", "contract", "law"]):
        language = "en"

    query_type = "general"
    if any(keyword in query_lower for keyword in VISA_KEYWORDS):
        query_type = "visa"
    elif "§" in query or "bgb" in query_lower:
        query_type = "civil_law"
    elif "contract" in query_lower or "vertrag" in query_lower:
        query_type = "contract"

    visa_subtype = None
    if query_type == "visa":
        if any(token in query_lower for token in ["student", "stud", "студ"]):
            visa_subtype = "student"
        elif any(token in query_lower for token in ["work", "arbeit", "работ"]):
            visa_subtype = "work"
        elif any(token in query_lower for token in ["family", "famil", "семь", "воссоедин"]):
            visa_subtype = "family"
        elif any(token in query_lower for token in ["tourist", "schengen", "турист"]):
            visa_subtype = "tourist"
        elif "blue card" in query_lower or "blaue karte" in query_lower:
            visa_subtype = "blue_card"

    jurisdiction_hint = None
    if query_type == "visa":
        if "schengen" in query_lower or "visa code" in query_lower:
            jurisdiction_hint = "EU_visa"
        else:
            jurisdiction_hint = "DE_migration"
    elif query_type in {"civil_law", "contract"}:
        jurisdiction_hint = "DE_federal"
    elif "eu" in query_lower:
        jurisdiction_hint = "EU_general"

    return {
        "query_type": query_type,
        "visa_subtype": visa_subtype,
        "jurisdiction_hint": jurisdiction_hint,
        "language": language,
    }


def is_out_of_jurisdiction_query(query: str) -> bool:
    query_lower = query.lower()
    foreign_markers = ["french law", "france",
                       "code civil", "italian law", "spanish law"]
    local_markers = ["germany", "deutsch", "bgb",
                     "aufenth", "eu", "european union", "visa code"]
    return any(marker in query_lower for marker in foreign_markers) and not any(
        marker in query_lower for marker in local_markers
    )


class RagPipelineService:
    """V1 pipeline orchestration with replaceable retrieval/rerank/generation stages."""

    def __init__(self) -> None:
        self.metrics = PipelineMetrics()
        self._corpus: CorpusStore | None = None
        self._hybrid_retriever: HybridRetriever | None = None

    def _ensure_retrieval_stack(self) -> tuple[CorpusStore, HybridRetriever]:
        if self._corpus is None:
            self._corpus = CorpusStore()
        if self._hybrid_retriever is None:
            self._hybrid_retriever = HybridRetriever(self._corpus)
        return self._corpus, self._hybrid_retriever

    @staticmethod
    def _top_confidence(chunks: list[RetrievedChunk]) -> float:
        if not chunks:
            return 0.0
        return max(chunk.score for chunk in chunks)

    def retrieve(self, request: RetrieveRequest) -> RetrieveResponse:
        self.metrics.requests_total += 1
        self.metrics.retrieve_calls += 1

        _, hybrid_retriever = self._ensure_retrieval_stack()
        top_k = request.top_k or settings.DEFAULT_TOP_K
        candidates = hybrid_retriever.search(
            query=request.query,
            top_k=top_k,
            jurisdiction=request.jurisdiction,
        )

        return RetrieveResponse(
            query=request.query,
            strategy="hybrid_rrf",
            top_k=top_k,
            chunks=candidates,
        )

    def rerank(self, request: RerankRequest) -> RerankResponse:
        self.metrics.requests_total += 1
        self.metrics.rerank_calls += 1
        reranked = reranker_service.rerank(
            request.query, request.candidates, request.top_k)

        return RerankResponse(
            query=request.query,
            model="cross-encoder-placeholder",
            top_k=request.top_k,
            chunks=reranked,
        )

    def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.metrics.requests_total += 1
        self.metrics.generate_calls += 1

        if len(request.context_chunks) < settings.MIN_CONTEXT_CHUNKS:
            self.metrics.abstentions_total += 1
            return GenerateResponse(
                query=request.query,
                answer="Insufficient legal basis in retrieved context.",
                citations=[],
                grounded=False,
                confidence=0.0,
                abstained=True,
                abstention_reason="insufficient_context",
            )

        top_score = self._top_confidence(request.context_chunks)

        if top_score < settings.TOP_SCORE_THRESHOLD:
            self.metrics.abstentions_total += 1
            return GenerateResponse(
                query=request.query,
                answer="Insufficient confidence in top-ranked legal source.",
                citations=[],
                grounded=False,
                confidence=top_score,
                abstained=True,
                abstention_reason="low_top_confidence",
            )

        if top_score < settings.RETRIEVAL_CONFIDENCE_THRESHOLD:
            self.metrics.abstentions_total += 1
            return GenerateResponse(
                query=request.query,
                answer="Insufficient legal basis in retrieved context.",
                citations=[],
                grounded=False,
                confidence=top_score,
                abstained=True,
                abstention_reason="low_confidence_context",
            )

        citations = generator_service.build_citations(request.context_chunks)
        answer = generator_service.generate(
            query=request.query,
            context_chunks=request.context_chunks,
            query_type=request.query_type,
        )

        return GenerateResponse(
            query=request.query,
            answer=answer,
            citations=citations,
            grounded=True,
            confidence=top_score,
        )

    def ask(self, request: AskRequest) -> AskResponse:
        started = perf_counter()
        self.metrics.requests_total += 1
        self.metrics.ask_calls += 1

        intent = detect_query_intent(request.query)
        query_type = intent["query_type"]

        if is_out_of_jurisdiction_query(request.query):
            self.metrics.abstentions_total += 1
            response = AskResponse(
                query=request.query,
                answer="Insufficient legal basis in retrieved context.",
                citations=[],
                checklist=[],
                abstained=True,
                abstention_reason="out_of_jurisdiction",
                detected_intent=DetectedIntent(**intent),
                confidence=0.0,
                latency_ms=int((perf_counter() - started) * 1000),
            )
            log_ask_event(request, response)
            return response

        _, hybrid_retriever = self._ensure_retrieval_stack()
        top_k = request.top_k or settings.DEFAULT_TOP_K
        retrieval_chunks = hybrid_retriever.search(
            query=request.query,
            top_k=top_k,
            jurisdiction=request.jurisdiction,
            jurisdiction_hint=intent.get("jurisdiction_hint"),
        )

        retrieval_response = RetrieveResponse(
            query=request.query,
            strategy="hybrid_rrf",
            top_k=top_k,
            chunks=retrieval_chunks,
        )

        rerank_response = self.rerank(
            RerankRequest(
                query=request.query,
                candidates=retrieval_response.chunks,
                top_k=min(settings.RERANK_TOP_N, request.top_k),
            )
        )

        generation_response = self.generate(
            GenerateRequest(
                query=request.query,
                context_chunks=rerank_response.chunks[: request.top_k],
                query_type=query_type,
            )
        )

        response = AskResponse(
            query=request.query,
            answer=generation_response.answer,
            citations=self._build_citations(
                rerank_response.chunks[: request.top_k]),
            retrieval=RetrieveResponse(
                query=retrieval_response.query,
                strategy=retrieval_response.strategy,
                top_k=request.top_k,
                chunks=rerank_response.chunks[: request.top_k],
            ),
            abstained=generation_response.abstained,
            abstention_reason=generation_response.abstention_reason,
            detected_intent=DetectedIntent(**intent),
            confidence=generation_response.confidence or 0.0,
            latency_ms=int((perf_counter() - started) * 1000),
        )

        log_ask_event(request, response)
        return response

    @staticmethod
    def _build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
        citations: list[Citation] = []
        for chunk in chunks:
            citations.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    article=chunk.article_or_paragraph or "n/a",
                    source=chunk.source,
                    jurisdiction=chunk.jurisdiction,
                    score=chunk.score,
                    text_preview=chunk.chunk_text[:200],
                    url=None,
                    visa_type=chunk.visa_type,
                )
            )
        return citations


rag_pipeline_service = RagPipelineService()
