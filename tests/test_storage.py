"""DynamoDB-backed checkpointer and cache, exercised against moto's DynamoDB."""

import boto3
import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from moto import mock_aws
from typing_extensions import TypedDict

from compliance_assistant.storage.cache import DynamoAnswerCache, cache_key
from compliance_assistant.storage.checkpointer import DynamoDBSaver
from compliance_assistant.storage.dynamo import ensure_table


@pytest.fixture
def dynamo():
    with mock_aws():
        yield boto3.resource("dynamodb", region_name="eu-central-1")


class S(TypedDict, total=False):
    value: int
    approved: bool


def _graph(saver):
    g = StateGraph(S)
    g.add_node("work", lambda s: {"value": s["value"] * 2})
    g.add_node("review", lambda s: {"approved": interrupt({"value": s["value"]})})
    g.add_edge(START, "work")
    g.add_edge("work", "review")
    g.add_edge("review", END)
    return g.compile(checkpointer=saver)


def test_interrupt_and_resume_survive_a_new_saver_instance(dynamo):
    table = ensure_table(dynamo, "cp")
    cfg = {"configurable": {"thread_id": "job-1"}}
    out = _graph(DynamoDBSaver(table)).invoke({"value": 21}, cfg)
    assert out["__interrupt__"][0].value == {"value": 42}

    # a different process / replica resumes from DynamoDB
    graph2 = _graph(DynamoDBSaver(table))
    assert graph2.get_state(cfg).next == ("review",)
    final = graph2.invoke(Command(resume=True), cfg)
    assert final == {"value": 42, "approved": True}
    history = list(DynamoDBSaver(table).list(cfg))
    assert len(history) >= 3
    assert (
        history[0].config["configurable"]["checkpoint_id"]
        > history[-1].config["configurable"]["checkpoint_id"]
    )


def test_delete_thread(dynamo):
    table = ensure_table(dynamo, "cp")
    saver = DynamoDBSaver(table)
    cfg = {"configurable": {"thread_id": "t"}}
    _graph(saver).invoke({"value": 1}, cfg)
    saver.delete_thread("t")
    assert saver.get_tuple(cfg) is None


def test_dynamo_cache_roundtrip_and_expiry(dynamo):
    table = ensure_table(dynamo, "cache", ttl_attribute="expires_at")
    cache = DynamoAnswerCache(table, ttl_seconds=60)
    key = cache_key("acme", "  What is DORA? ")
    assert key == cache_key("acme", "what is dora?")
    assert key != cache_key("other", "what is dora?")
    cache.set(key, {"answer": "x"})
    assert cache.get(key) == {"answer": "x"}
    expired = DynamoAnswerCache(table, ttl_seconds=-1)
    expired.set(key, {"answer": "y"})
    assert cache.get(key) is None
