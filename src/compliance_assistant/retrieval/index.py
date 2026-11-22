"""Search index for regulation provisions and tenant policy sections.

`OpenSearchIndex` uses a versioned physical index (`<alias>-v<N>`) behind an alias, so a full
reindex can be built next to the live one and switched atomically. `MemoryIndex` implements
the same interface in-process (BM25 + brute-force cosine) for tests.

Tenant isolation: provisions are stored with `tenant_id="public"`, policy sections with the
owning tenant. Every query MUST pass `tenant_id`; the filter `tenant_id IN (tenant, public)`
is applied inside the index, not after retrieval.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from compliance_assistant.text import content_tokens

PUBLIC_TENANT = "public"


@dataclass
class SearchDoc:
    id: str
    doc_type: str  # "provision" | "policy"
    tenant_id: str
    text: str
    heading: str = ""
    celex: str | None = None
    ref: str | None = None
    citation: str | None = None
    act_name: str | None = None
    policy_id: str | None = None
    policy_title: str | None = None
    embedding: list[float] = field(default_factory=list, repr=False)

    def source(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("embedding")
        return data


@dataclass
class Hit:
    doc: SearchDoc
    score: float


class SearchIndex(Protocol):
    def ensure(self) -> None: ...
    def upsert(self, docs: Sequence[SearchDoc]) -> None: ...
    def delete(self, ids: Sequence[str]) -> None: ...
    def bm25(
        self, query: str, *, tenant_id: str, doc_type: str | None, celex: str | None, k: int
    ) -> list[Hit]: ...
    def knn(
        self,
        vector: Sequence[float],
        *,
        tenant_id: str,
        doc_type: str | None,
        celex: str | None,
        k: int,
    ) -> list[Hit]: ...
    def get(self, doc_id: str) -> SearchDoc | None: ...


def _allowed(doc: SearchDoc, tenant_id: str, doc_type: str | None, celex: str | None) -> bool:
    if doc.tenant_id not in (tenant_id, PUBLIC_TENANT):
        return False
    if doc_type and doc.doc_type != doc_type:
        return False
    return not (celex and doc.celex != celex)


class MemoryIndex:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.docs: dict[str, SearchDoc] = {}
        self._tf: dict[str, Counter[str]] = {}
        self.k1, self.b = k1, b

    def ensure(self) -> None:
        return None

    def upsert(self, docs: Sequence[SearchDoc]) -> None:
        for d in docs:
            self.docs[d.id] = d
            self._tf[d.id] = Counter(content_tokens(f"{d.heading} {d.text}"))

    def delete(self, ids: Sequence[str]) -> None:
        for i in ids:
            self.docs.pop(i, None)
            self._tf.pop(i, None)

    def get(self, doc_id: str) -> SearchDoc | None:
        return self.docs.get(doc_id)

    def bm25(
        self, query: str, *, tenant_id: str, doc_type: str | None, celex: str | None, k: int
    ) -> list[Hit]:
        q = content_tokens(query)
        pool = [d for d in self.docs.values() if _allowed(d, tenant_id, doc_type, celex)]
        if not q or not pool:
            return []
        n = len(pool)
        avgdl = sum(sum(self._tf[d.id].values()) for d in pool) / n
        df = Counter(t for d in pool for t in set(self._tf[d.id]) if t in q)
        hits = []
        for d in pool:
            tf = self._tf[d.id]
            dl = sum(tf.values())
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += (
                    idf
                    * tf[t]
                    * (self.k1 + 1)
                    / (tf[t] + self.k1 * (1 - self.b + self.b * dl / avgdl))
                )
            if s > 0:
                hits.append(Hit(d, s))
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]

    def knn(
        self,
        vector: Sequence[float],
        *,
        tenant_id: str,
        doc_type: str | None,
        celex: str | None,
        k: int,
    ) -> list[Hit]:
        hits = []
        for d in self.docs.values():
            if not d.embedding or not _allowed(d, tenant_id, doc_type, celex):
                continue
            hits.append(Hit(d, sum(a * b for a, b in zip(vector, d.embedding, strict=False))))
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]


class OpenSearchIndex:
    def __init__(self, url: str, alias: str, dim: int) -> None:
        from opensearchpy import OpenSearch

        self.client = OpenSearch(hosts=[url], timeout=60)
        self.alias = alias
        self.dim = dim

    # --------------------------------------------------------------- lifecycle
    def mapping(self) -> dict[str, Any]:
        return {
            "settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0}},
            "mappings": {
                "properties": {
                    "doc_type": {"type": "keyword"},
                    "tenant_id": {"type": "keyword"},
                    "celex": {"type": "keyword"},
                    "ref": {"type": "keyword"},
                    "citation": {"type": "keyword"},
                    "act_name": {"type": "keyword"},
                    "policy_id": {"type": "keyword"},
                    "policy_title": {"type": "text"},
                    "heading": {"type": "text", "analyzer": "english"},
                    "text": {"type": "text", "analyzer": "english"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": self.dim,
                        "method": {
                            "name": "hnsw",
                            "engine": "lucene",
                            "space_type": "cosinesimil",
                            "parameters": {"m": 16, "ef_construction": 128},
                        },
                    },
                }
            },
        }

    def current_index(self) -> str | None:
        if not self.client.indices.exists_alias(name=self.alias):
            return None
        return next(iter(self.client.indices.get_alias(name=self.alias)))

    def ensure(self) -> None:
        if self.current_index() is None:
            name = f"{self.alias}-v1"
            if not self.client.indices.exists(index=name):
                self.client.indices.create(index=name, body=self.mapping())
            self.client.indices.put_alias(index=name, name=self.alias)

    def create_next_version(self) -> str:
        """Create `<alias>-v<N+1>` for a blue/green reindex; returns its name."""
        current = self.current_index()
        n = int(current.rsplit("-v", 1)[1]) + 1 if current else 1
        name = f"{self.alias}-v{n}"
        self.client.indices.create(index=name, body=self.mapping())
        return name

    def swap_alias(self, new_index: str, delete_old: bool = True) -> None:
        old = self.current_index()
        actions: list[dict[str, Any]] = [{"add": {"index": new_index, "alias": self.alias}}]
        if old:
            actions.insert(0, {"remove": {"index": old, "alias": self.alias}})
        self.client.indices.update_aliases(body={"actions": actions})
        if old and delete_old:
            self.client.indices.delete(index=old)

    # ------------------------------------------------------------------- writes
    def upsert(self, docs: Sequence[SearchDoc], index: str | None = None) -> None:
        from opensearchpy.helpers import bulk

        target = index or self.alias
        actions = [
            {
                "_op_type": "index",
                "_index": target,
                "_id": d.id,
                "_source": {**d.source(), "embedding": d.embedding},
            }
            for d in docs
        ]
        if actions:
            bulk(self.client, actions, refresh="wait_for")

    def delete(self, ids: Sequence[str]) -> None:
        for i in ids:
            self.client.delete(index=self.alias, id=i, ignore=[404])

    def get(self, doc_id: str) -> SearchDoc | None:
        resp = self.client.get(index=self.alias, id=doc_id, ignore=[404])
        if not resp.get("found"):
            return None
        return self._to_doc(resp["_id"], resp["_source"])

    # ------------------------------------------------------------------ queries
    @staticmethod
    def _filters(tenant_id: str, doc_type: str | None, celex: str | None) -> list[dict]:
        f: list[dict[str, Any]] = [{"terms": {"tenant_id": [tenant_id, PUBLIC_TENANT]}}]
        if doc_type:
            f.append({"term": {"doc_type": doc_type}})
        if celex:
            f.append({"term": {"celex": celex}})
        return f

    @staticmethod
    def _to_doc(doc_id: str, src: dict[str, Any]) -> SearchDoc:
        src = {k: v for k, v in src.items() if k != "embedding"}
        src.pop("id", None)
        return SearchDoc(id=doc_id, **src)

    def bm25(
        self, query: str, *, tenant_id: str, doc_type: str | None, celex: str | None, k: int
    ) -> list[Hit]:
        body = {
            "size": k,
            "_source": {"excludes": ["embedding"]},
            "query": {
                "bool": {
                    "must": {"multi_match": {"query": query, "fields": ["text", "heading^2"]}},
                    "filter": self._filters(tenant_id, doc_type, celex),
                }
            },
        }
        resp = self.client.search(index=self.alias, body=body)
        return [
            Hit(self._to_doc(h["_id"], h["_source"]), h["_score"]) for h in resp["hits"]["hits"]
        ]

    def knn(
        self,
        vector: Sequence[float],
        *,
        tenant_id: str,
        doc_type: str | None,
        celex: str | None,
        k: int,
    ) -> list[Hit]:
        body = {
            "size": k,
            "_source": {"excludes": ["embedding"]},
            "query": {
                "knn": {
                    "embedding": {
                        "vector": list(vector),
                        "k": k,
                        # Lucene engine applies the filter during HNSW search (efficient
                        # filtering), so tenant isolation does not reduce recall.
                        "filter": {"bool": {"filter": self._filters(tenant_id, doc_type, celex)}},
                    }
                }
            },
        }
        resp = self.client.search(index=self.alias, body=body)
        return [
            Hit(self._to_doc(h["_id"], h["_source"]), h["_score"]) for h in resp["hits"]["hits"]
        ]


def build_index(settings: Any) -> SearchIndex:
    if settings.search_backend == "memory":
        return MemoryIndex()
    return OpenSearchIndex(
        settings.opensearch_url, settings.opensearch_alias, settings.embedding_dim
    )
