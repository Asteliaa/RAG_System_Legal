"""Embedding and reranking models.

* `remote`  - HTTP calls to the model-server container (a SageMaker-endpoint stand-in)
* `local`   - sentence-transformers in-process (BAAI/bge-m3, BAAI/bge-reranker-v2-m3)
* `hashing` / `lexical` - dependency-free fallbacks for tests and CI
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Protocol

import httpx

from compliance_assistant.config import Settings
from compliance_assistant.text import content_tokens


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def score(self, query: str, documents: Sequence[str]) -> list[float]: ...


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


class HashingEmbedder:
    """Feature-hashed bag of stemmed unigrams + bigrams. Lexical, but stable and fast."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = content_tokens(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return _normalize(vec)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class LexicalReranker:
    """Query-term coverage. A cheap baseline for the cross-encoder."""

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        q = set(content_tokens(query))
        if not q:
            return [0.0] * len(documents)
        return [len(q & set(content_tokens(d))) / len(q) for d in documents]


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, dim: int) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        # Chunks are <= ~1500 chars; capping the sequence length keeps CPU inference fast.
        self.model.max_seq_length = 512
        self.dim = dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vecs = self.model.encode(list(texts), batch_size=16, normalize_embeddings=True)
        return [v.tolist() for v in vecs]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, max_length=512)

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        return [float(s) for s in self.model.predict([(query, d) for d in documents])]


class RemoteEmbedder:
    def __init__(self, base_url: str, dim: int, timeout: float = 120.0) -> None:
        self.client = httpx.Client(base_url=base_url, timeout=timeout)
        self.dim = dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        batch = list(texts)
        for i in range(0, len(batch), 32):
            resp = self.client.post("/embed", json={"texts": batch[i : i + 32]})
            resp.raise_for_status()
            out.extend(resp.json()["embeddings"])
        return out

    def embed_query(self, text: str) -> list[float]:
        resp = self.client.post("/embed", json={"texts": [text], "is_query": True})
        resp.raise_for_status()
        return resp.json()["embeddings"][0]


class RemoteReranker:
    def __init__(self, base_url: str, timeout: float = 120.0) -> None:
        self.client = httpx.Client(base_url=base_url, timeout=timeout)

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        resp = self.client.post("/rerank", json={"query": query, "documents": list(documents)})
        resp.raise_for_status()
        return resp.json()["scores"]


def build_embedder(settings: Settings) -> Embedder:
    match settings.embedding_provider:
        case "remote":
            return RemoteEmbedder(settings.model_server_url, settings.embedding_dim)
        case "local":
            return SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_dim)
        case _:
            return HashingEmbedder(settings.embedding_dim)


def build_reranker(settings: Settings) -> Reranker | None:
    match settings.reranker_provider:
        case "remote":
            return RemoteReranker(settings.model_server_url)
        case "local":
            return CrossEncoderReranker(settings.reranker_model)
        case "lexical":
            return LexicalReranker()
        case _:
            return None
