from __future__ import annotations

import contextlib
import io
import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.models.schemas import RetrievedChunk

try:
    from rank_bm25 import BM25Okapi
except Exception:  # pragma: no cover
    BM25Okapi = None

try:
    import chromadb
except Exception:  # pragma: no cover
    chromadb = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None

try:
    import torch
    from transformers import AutoModel, AutoTokenizer
except Exception:  # pragma: no cover
    torch = None
    AutoModel = None
    AutoTokenizer = None

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_\-]+")


@contextlib.contextmanager
def _suppress_model_load_noise():
    """Suppress verbose third-party model-loading output in normal runtime paths."""
    logger_names = ("transformers", "sentence_transformers", "huggingface_hub")
    previous_levels: dict[str, int] = {}
    for name in logger_names:
        logger = logging.getLogger(name)
        previous_levels[name] = logger.level
        logger.setLevel(logging.ERROR)

    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            yield
    finally:
        for name in logger_names:
            logging.getLogger(name).setLevel(previous_levels[name])


@dataclass
class ChunkRecord:
    chunk_id: str
    parent_doc_id: str
    jurisdiction: str
    source: str
    title: str
    article_or_paragraph: str | None
    chunk_text: str

    @property
    def searchable_text(self) -> str:
        parts = [self.title]
        if self.article_or_paragraph:
            parts.append(self.article_or_paragraph)
        parts.append(self.chunk_text)
        return " ".join(part for part in parts if part)


def _tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def _hash_embedding(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    tokens = _tokenize(text)
    if not tokens:
        return vec

    for token in tokens:
        index = hash(token) % dim
        vec[index] += 1.0

    norm = math.sqrt(sum(value * value for value in vec))
    if norm == 0:
        return vec
    return [value / norm for value in vec]


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


class TextEmbedder:
    def __init__(self) -> None:
        self.provider = settings.EMBEDDING_PROVIDER.lower().strip()
        self.model_name = settings.EMBEDDING_MODEL
        self._encoder = None
        self._transformers_tokenizer = None
        self._transformers_model = None
        self.using_hash_fallback = False

        if self.provider in {"auto", "sbert"}:
            self._encoder = self._try_init_encoder()

        if self._encoder is None and self.provider in {"auto", "transformers"}:
            self._try_init_transformers_encoder()

        if self.provider == "hash" or (self._encoder is None and self._transformers_model is None):
            self.using_hash_fallback = True

    def _try_init_encoder(self):
        if SentenceTransformer is None:
            return None
        try:
            with _suppress_model_load_noise():
                encoder = SentenceTransformer(
                    self.model_name,
                    device="cpu",
                    local_files_only=True,
                )
            encoder.to("cpu")
            return encoder
        except Exception:
            return None
        return None

    def _try_init_transformers_encoder(self) -> None:
        if AutoTokenizer is None or AutoModel is None or torch is None:
            return
        try:
            with _suppress_model_load_noise():
                self._transformers_tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    local_files_only=True,
                )
                self._transformers_model = AutoModel.from_pretrained(
                    self.model_name,
                    local_files_only=True,
                )
            self._transformers_model.to("cpu")
            self._transformers_model.eval()
            return
        except Exception:
            self._transformers_tokenizer = None
            self._transformers_model = None

    @staticmethod
    def _l2_normalize(vector: list[float]) -> list[float]:
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]

    def _embed_transformers(self, text: str) -> list[float] | None:
        if self._transformers_model is None or self._transformers_tokenizer is None or torch is None:
            return None

        encoded = self._transformers_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        with torch.no_grad():
            outputs = self._transformers_model(**encoded)
            token_embeddings = outputs.last_hidden_state
            attention_mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            masked = token_embeddings * attention_mask
            summed = masked.sum(dim=1)
            counts = attention_mask.sum(dim=1).clamp(min=1e-9)
            sentence_embedding = (summed / counts)[0]

        vector = [float(value) for value in sentence_embedding.tolist()]
        return self._l2_normalize(vector)

    def embed(self, text: str) -> list[float]:
        if self.using_hash_fallback:
            return _hash_embedding(text, settings.EMBEDDING_DIM)

        if self._encoder is not None:
            vector = self._encoder.encode(text, normalize_embeddings=True, device="cpu")
            return [float(value) for value in vector.tolist()]

        vector = self._embed_transformers(text)
        if vector is not None:
            return vector

        return _hash_embedding(text, settings.EMBEDDING_DIM)

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        if self.using_hash_fallback:
            return [_hash_embedding(text, settings.EMBEDDING_DIM) for text in texts]

        if self._encoder is not None:
            matrix = self._encoder.encode(texts, normalize_embeddings=True, device="cpu")
            return [[float(value) for value in row.tolist()] for row in matrix]

        vectors = [self._embed_transformers(text) for text in texts]
        if all(vector is not None for vector in vectors):
            return [vector for vector in vectors if vector is not None]

        return [_hash_embedding(text, settings.EMBEDDING_DIM) for text in texts]


class CorpusStore:
    """Loads normalized legal chunks from disk, with an in-code seed fallback."""

    def __init__(self) -> None:
        self.chunks: list[ChunkRecord] = self._load_chunks()
        self.by_id = {chunk.chunk_id: chunk for chunk in self.chunks}

    def _load_chunks(self) -> list[ChunkRecord]:
        chunks_path = Path(settings.DATA_DIR) / "processed" / "chunks.jsonl"
        if not chunks_path.exists():
            return self._seed_chunks()

        loaded: list[ChunkRecord] = []
        for line in chunks_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            payload: dict[str, Any] = json.loads(line)
            loaded.append(
                ChunkRecord(
                    chunk_id=payload["chunk_id"],
                    parent_doc_id=payload["parent_doc_id"],
                    jurisdiction=payload.get("jurisdiction", "EU"),
                    source=payload.get("source", "unknown"),
                    title=payload.get("title", "Untitled"),
                    article_or_paragraph=payload.get("article_or_paragraph"),
                    chunk_text=payload["chunk_text"],
                )
            )

        return loaded or self._seed_chunks()

    @staticmethod
    def _seed_chunks() -> list[ChunkRecord]:
        return [
            ChunkRecord(
                chunk_id="bgb-307-1",
                parent_doc_id="bgb-307",
                jurisdiction="DE_federal",
                source="bgb",
                title="BGB § 307",
                article_or_paragraph="§ 307",
                chunk_text=(
                    "Bestimmungen in Allgemeinen Geschäftsbedingungen sind unwirksam, "
                    "wenn sie den Vertragspartner entgegen den Geboten von Treu und "
                    "Glauben unangemessen benachteiligen. Eine unangemessene Benachteiligung "
                    "kann sich auch daraus ergeben, dass die Bestimmung nicht klar und "
                    "verständlich ist."
                ),
            ),
            ChunkRecord(
                chunk_id="bgb-305c-1",
                parent_doc_id="bgb-305c",
                jurisdiction="DE_federal",
                source="bgb",
                title="BGB § 305c",
                article_or_paragraph="§ 305c",
                chunk_text=(
                    "Bestimmungen in Allgemeinen Geschäftsbedingungen, die nach den "
                    "Umständen, insbesondere nach dem äußeren Erscheinungsbild des "
                    "Vertrags, so ungewöhnlich sind, dass der Vertragspartner des "
                    "Verwenders mit ihnen nicht zu rechnen braucht, werden nicht "
                    "Vertragsbestandteil. Unklarheiten gehen zulasten des Verwenders."
                ),
            ),
            ChunkRecord(
                chunk_id="gdpr-6-1",
                parent_doc_id="gdpr-art-6",
                jurisdiction="EU",
                source="legislation.gov.uk",
                title="GDPR Article 6",
                article_or_paragraph="Art. 6",
                chunk_text=(
                    "Processing shall be lawful only if and to the extent that at "
                    "least one of the legal bases applies, including consent, contract, "
                    "legal obligation, vital interests, public task, or legitimate interests."
                ),
            ),
            ChunkRecord(
                chunk_id="gdpr-5-1",
                parent_doc_id="gdpr-art-5",
                jurisdiction="EU",
                source="legislation.gov.uk",
                title="GDPR Article 5",
                article_or_paragraph="Art. 5",
                chunk_text=(
                    "Personal data shall be processed lawfully, fairly and in a transparent "
                    "manner in relation to the data subject and be limited to what is necessary."
                ),
            ),
        ]


class BM25Retriever:
    def __init__(self, corpus: CorpusStore) -> None:
        self.corpus = corpus
        self.tokenized_corpus = [_tokenize(chunk.searchable_text) for chunk in corpus.chunks]
        self._bm25 = BM25Okapi(self.tokenized_corpus, k1=settings.BM25_K1, b=settings.BM25_B) if BM25Okapi else None

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        if self._bm25 is not None:
            scores = self._bm25.get_scores(query_tokens)
        else:
            # Fallback lexical scoring if rank_bm25 is unavailable.
            scores = []
            query_set = set(query_tokens)
            for doc_tokens in self.tokenized_corpus:
                overlap = len(query_set.intersection(set(doc_tokens)))
                scores.append(float(overlap))

        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return [
            (self.corpus.chunks[index].chunk_id, float(score))
            for index, score in ranked[:top_k]
            if score > 0
        ]


class DenseRetriever:
    def __init__(self, corpus: CorpusStore) -> None:
        self.corpus = corpus
        self.embedder = TextEmbedder()
        chunk_texts = [chunk.searchable_text for chunk in corpus.chunks]
        embedded = self.embedder.embed_many(chunk_texts)
        self.local_embeddings = {
            chunk.chunk_id: vector
            for chunk, vector in zip(corpus.chunks, embedded)
        }
        self.embedding_dim = len(embedded[0]) if embedded else settings.EMBEDDING_DIM
        self._chroma_collection = self._init_chroma_collection()

    def _init_chroma_collection(self):
        if not settings.CHROMA_ENABLED or chromadb is None:
            return None

        try:
            client = chromadb.HttpClient(host=settings.CHROMA_HOST, port=settings.CHROMA_PORT)
            collection = client.get_or_create_collection(name=settings.CHROMA_COLLECTION)

            ids = [chunk.chunk_id for chunk in self.corpus.chunks]
            existing_ids = set(collection.get(ids=ids, include=[]).get("ids", []))
            missing_chunks = [chunk for chunk in self.corpus.chunks if chunk.chunk_id not in existing_ids]

            if missing_chunks:
                collection.add(
                    ids=[chunk.chunk_id for chunk in missing_chunks],
                    documents=[chunk.chunk_text for chunk in missing_chunks],
                    embeddings=[self.local_embeddings[chunk.chunk_id] for chunk in missing_chunks],
                    metadatas=[
                        {
                            "parent_doc_id": chunk.parent_doc_id,
                            "jurisdiction": chunk.jurisdiction,
                            "source": chunk.source,
                            "title": chunk.title,
                            "article_or_paragraph": chunk.article_or_paragraph or "",
                        }
                        for chunk in missing_chunks
                    ],
                )

            return collection
        except Exception:
            return None

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        query_embedding = self.embedder.embed(query)

        if self._chroma_collection is not None:
            try:
                response = self._chroma_collection.query(query_embeddings=[query_embedding], n_results=top_k)
                ids = (response.get("ids") or [[]])[0]
                distances = (response.get("distances") or [[]])[0]
                results: list[tuple[str, float]] = []
                for chunk_id, distance in zip(ids, distances):
                    # Convert distance to similarity-like score.
                    score = 1.0 / (1.0 + float(distance))
                    results.append((chunk_id, score))
                return results
            except Exception:
                pass

        # Local fallback dense scoring.
        scored: list[tuple[str, float]] = []
        for chunk in self.corpus.chunks:
            score = _cosine_similarity(query_embedding, self.local_embeddings[chunk.chunk_id])
            scored.append((chunk.chunk_id, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [item for item in scored[:top_k] if item[1] > 0]


class HybridRetriever:
    def __init__(self, corpus: CorpusStore) -> None:
        self.corpus = corpus
        self.bm25 = BM25Retriever(corpus)
        self.dense = DenseRetriever(corpus)

    def search(
        self,
        query: str,
        top_k: int,
        jurisdiction: str | None = None,
        jurisdiction_hint: str | None = None,
    ) -> list[RetrievedChunk]:
        bm25_results = self.bm25.search(query=query, top_k=top_k * 3)
        dense_results = self.dense.search(query=query, top_k=top_k * 3)

        fused = self._rrf_fuse(
            bm25_results,
            dense_results,
            settings.RRF_K,
            settings.RRF_ALPHA,
        )

        adjusted_scores: list[tuple[str, float]] = []
        for chunk_id, score in fused:
            chunk = self.corpus.by_id[chunk_id]
            adjusted_score = score
            
            if jurisdiction:
                if chunk.jurisdiction == jurisdiction:
                    adjusted_score *= settings.JURISDICTION_MATCH_FULL
                elif jurisdiction.split("_")[0] == chunk.jurisdiction.split("_")[0]:
                    adjusted_score *= settings.JURISDICTION_MATCH_PARTIAL
                else:
                    adjusted_score *= settings.JURISDICTION_MISMATCH

            if jurisdiction_hint and chunk.jurisdiction == jurisdiction_hint:
                adjusted_score *= 1.15
            
            adjusted_scores.append((chunk_id, adjusted_score))

        ranked_ids = [chunk_id for chunk_id, _ in sorted(adjusted_scores, key=lambda item: item[1], reverse=True)]
        score_map = dict(adjusted_scores)

        chunks: list[RetrievedChunk] = []
        for chunk_id in ranked_ids:
            chunk = self.corpus.by_id[chunk_id]
            score = score_map.get(chunk_id, 0.0)
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    parent_doc_id=chunk.parent_doc_id,
                    jurisdiction=chunk.jurisdiction,
                    source=chunk.source,
                    title=chunk.title,
                    article_or_paragraph=chunk.article_or_paragraph,
                    chunk_text=chunk.chunk_text,
                    score=score,
                    retrieval_source="hybrid",
                    visa_type=[],
                )
            )
            if len(chunks) >= top_k:
                break

        return chunks

    @staticmethod
    def _rrf_fuse(
        bm25_results: list[tuple[str, float]],
        dense_results: list[tuple[str, float]],
        rrf_k: int,
        alpha: float,
    ) -> list[tuple[str, float]]:
        fused_scores: dict[str, float] = {}

        alpha = min(1.0, max(0.0, alpha))
        sparse_weight = alpha
        dense_weight = 1.0 - alpha

        for rank, (chunk_id, _) in enumerate(bm25_results, start=1):
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + sparse_weight / (rrf_k + rank)

        for rank, (chunk_id, _) in enumerate(dense_results, start=1):
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + dense_weight / (rrf_k + rank)

        sorted_items = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
        if not sorted_items:
            return []

        # Normalize top score to 1.0 so thresholds are stable across query lengths.
        max_score = sorted_items[0][1]
        return [(chunk_id, score / max_score) for chunk_id, score in sorted_items]
