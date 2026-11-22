from __future__ import annotations

import pytest

from compliance_assistant.config import Settings
from compliance_assistant.container import Container, set_container
from compliance_assistant.ingestion.pipeline import seed


def make_settings(**overrides) -> Settings:
    base = dict(
        env="test",
        database_url="sqlite:///:memory:",
        search_backend="memory",
        storage_backend="memory",
        kv_backend="memory",
        llm_provider="fake",
        embedding_provider="hashing",
        reranker_provider="lexical",
        jwt_secret="test-secret-test-secret-test-secret",
    )
    base.update(overrides)
    return Settings(_env_file=None, **base)


def make_container(**overrides) -> Container:
    c = Container(make_settings(**overrides))
    c.create_schema()
    return c


@pytest.fixture(scope="session")
def seeded() -> Container:
    """DORA + sample policies, ingested once for the whole test session."""
    c = make_container()
    seed(c, acts=["DORA"])
    set_container(c)
    yield c
    set_container(None)


@pytest.fixture
def container() -> Container:
    c = make_container()
    set_container(c)
    yield c
    set_container(None)
