from __future__ import annotations

import re

from app.schemas import RetrievedChunk

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_\-]+")


def _token_set(text: str) -> set[str]:
    return set(TOKEN_PATTERN.findall(text.lower()))


class HeuristicReranker:
    def score(self, query: str, chunk: RetrievedChunk) -> float:
        query_terms = _token_set(query)
        chunk_terms = _token_set(chunk.chunk_text)
        lexical_overlap = len(query_terms.intersection(chunk_terms)) / max(1, len(query_terms))
        return 0.7 * chunk.score + 0.3 * lexical_overlap

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        sorted_chunks = sorted(candidates, key=lambda chunk: self.score(query, chunk), reverse=True)
        reranked = sorted_chunks[:top_k]

        for chunk in reranked:
            chunk.retrieval_source = "rerank"
            chunk.score = self.score(query, chunk)

        return reranked


reranker_service = HeuristicReranker()