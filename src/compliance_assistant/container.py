"""Dependency container. Built once per process (like a Lambda cold start) and shared by the
API, the worker, the MCP server and the ingestion handlers. Tests build it with in-memory
backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from compliance_assistant.config import Settings, get_settings
from compliance_assistant.db.models import Base
from compliance_assistant.db.session import make_engine


@dataclass
class Container:
    settings: Settings
    overrides: dict[str, Any] = field(default_factory=dict)

    def _get(self, name: str, factory):  # type: ignore[no-untyped-def]
        if name in self.overrides:
            return self.overrides[name]
        value = factory()
        self.overrides[name] = value
        return value

    @cached_property
    def engine(self):  # type: ignore[no-untyped-def]
        return self._get("engine", lambda: make_engine(self.settings.database_url))

    @cached_property
    def sessions(self) -> sessionmaker[Session]:
        return self._get("sessions", lambda: sessionmaker(bind=self.engine, expire_on_commit=False))

    @cached_property
    def object_store(self):  # type: ignore[no-untyped-def]
        from compliance_assistant.storage.object_store import build_object_store

        return self._get("object_store", lambda: build_object_store(self.settings))

    @cached_property
    def index(self):  # type: ignore[no-untyped-def]
        from compliance_assistant.retrieval.index import build_index

        def make():  # type: ignore[no-untyped-def]
            idx = build_index(self.settings)
            idx.ensure()
            return idx

        return self._get("index", make)

    @cached_property
    def embedder(self):  # type: ignore[no-untyped-def]
        from compliance_assistant.retrieval.models import build_embedder

        return self._get("embedder", lambda: build_embedder(self.settings))

    @cached_property
    def reranker(self):  # type: ignore[no-untyped-def]
        from compliance_assistant.retrieval.models import build_reranker

        return self._get("reranker", lambda: build_reranker(self.settings))

    @cached_property
    def retriever(self):  # type: ignore[no-untyped-def]
        from compliance_assistant.retrieval.hybrid import HybridRetriever

        return self._get(
            "retriever",
            lambda: HybridRetriever(
                self.index,
                self.embedder,
                self.reranker,
                candidates=self.settings.retrieval_candidates,
                rerank_candidates=self.settings.rerank_candidates,
                cache_size=self.settings.retrieval_cache_size,
                cache_ttl_seconds=self.settings.retrieval_cache_ttl_seconds,
            ),
        )

    @cached_property
    def llm(self):  # type: ignore[no-untyped-def]
        from compliance_assistant.llm.client import build_llm

        return self._get("llm", lambda: build_llm(self.settings))

    @cached_property
    def cache(self):  # type: ignore[no-untyped-def]
        from compliance_assistant.storage.cache import build_answer_cache

        return self._get("cache", lambda: build_answer_cache(self.settings))

    @cached_property
    def checkpointer(self):  # type: ignore[no-untyped-def]
        from compliance_assistant.storage.checkpointer import build_checkpointer

        return self._get("checkpointer", lambda: build_checkpointer(self.settings))

    @cached_property
    def tools(self):  # type: ignore[no-untyped-def]
        from compliance_assistant.tools import ComplianceTools

        return self._get("tools", lambda: ComplianceTools(self))

    @cached_property
    def graph(self):  # type: ignore[no-untyped-def]
        from compliance_assistant.agents.graph import build_graph

        return self._get("graph", lambda: build_graph(self, checkpointer=self.checkpointer))

    def create_schema(self) -> None:
        """Create tables directly (SQLite tests). PostgreSQL uses Alembic migrations."""
        Base.metadata.create_all(self.engine)


_container: Container | None = None


def get_container() -> Container:
    global _container
    if _container is None:
        _container = Container(get_settings())
    return _container


def set_container(container: Container | None) -> None:
    global _container
    _container = container
