"""Hybrid retrieval: BM25 + kNN fused with Reciprocal Rank Fusion, then cross-encoder rerank."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from compliance_assistant.retrieval.index import Hit, SearchDoc, SearchIndex
from compliance_assistant.retrieval.models import Embedder, Reranker

Mode = Literal["bm25", "dense", "hybrid"]


@dataclass
class RetrievedDoc:
    doc: SearchDoc
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


def rrf(rankings: Sequence[Sequence[Hit]], k: int = 60) -> list[tuple[SearchDoc, float]]:
    scores: dict[str, float] = {}
    docs: dict[str, SearchDoc] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.doc.id] = scores.get(hit.doc.id, 0.0) + 1.0 / (k + rank)
            docs[hit.doc.id] = hit.doc
    return sorted(((docs[i], s) for i, s in scores.items()), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    def __init__(
        self,
        index: SearchIndex,
        embedder: Embedder,
        reranker: Reranker | None = None,
        *,
        candidates: int = 30,
        rerank_candidates: int = 12,
        cache_size: int = 0,
        cache_ttl_seconds: float = 600.0,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.rerank_candidates = rerank_candidates
        # LRU of regulation searches. Embedding + cross-encoder reranking is the slow part of
        # retrieval on CPU, and the same questions repeat (retries, users, eval reruns).
        # Tenant policies are never cached: an upload must be visible at once.
        self.cache_size = cache_size
        self.cache_ttl = cache_ttl_seconds
        self._cache: OrderedDict[tuple, tuple[float, list[RetrievedDoc]]] = OrderedDict()
        self._lock = threading.Lock()
        self.cache_hits = 0

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def search(
        self,
        query: str,
        *,
        tenant_id: str,
        doc_type: str | None = None,
        celex: str | None = None,
        top_k: int = 6,
        mode: Mode = "hybrid",
        rerank: bool = True,
    ) -> list[RetrievedDoc]:
        cacheable = self.cache_size > 0 and doc_type == "provision"
        key = (" ".join(query.lower().split()), tenant_id, doc_type, celex, top_k, mode, rerank)
        if cacheable:
            with self._lock:
                entry = self._cache.get(key)
                if entry and entry[0] > time.monotonic():
                    self._cache.move_to_end(key)
                    self.cache_hits += 1
                    return list(entry[1])
        results = self._search(query, tenant_id, doc_type, celex, top_k, mode, rerank)
        if cacheable:
            with self._lock:
                self._cache[key] = (time.monotonic() + self.cache_ttl, list(results))
                self._cache.move_to_end(key)
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        return results

    def _search(
        self,
        query: str,
        tenant_id: str,
        doc_type: str | None,
        celex: str | None,
        top_k: int,
        mode: Mode,
        rerank: bool,
    ) -> list[RetrievedDoc]:
        n = max(self.candidates, top_k)
        bm25: list[Hit] = []
        dense: list[Hit] = []
        if mode in ("bm25", "hybrid"):
            bm25 = self.index.bm25(query, tenant_id=tenant_id, doc_type=doc_type, celex=celex, k=n)
        if mode in ("dense", "hybrid"):
            vec = self.embedder.embed_query(query)
            dense = self.index.knn(vec, tenant_id=tenant_id, doc_type=doc_type, celex=celex, k=n)

        bm25_rank = {h.doc.id: r for r, h in enumerate(bm25, 1)}
        dense_rank = {h.doc.id: r for r, h in enumerate(dense, 1)}
        fused = rrf([r for r in (bm25, dense) if r])
        results = [RetrievedDoc(d, s, bm25_rank.get(d.id), dense_rank.get(d.id)) for d, s in fused]

        if rerank and self.reranker is not None and results:
            pool = results[: max(self.rerank_candidates, top_k)]
            scores = self.reranker.score(query, [f"{r.doc.heading}\n{r.doc.text}" for r in pool])
            for r, s in zip(pool, scores, strict=True):
                r.score = s
            results = sorted(pool, key=lambda r: r.score, reverse=True)
        return results[:top_k]
