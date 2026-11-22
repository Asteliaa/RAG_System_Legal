"""Answer cache with TTL, keyed by tenant + normalised question."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Protocol

from compliance_assistant.config import Settings


def cache_key(tenant_id: str, question: str, scope: str = "") -> str:
    norm = " ".join(question.lower().split())
    return hashlib.sha256(f"{tenant_id}|{scope}|{norm}".encode()).hexdigest()


class AnswerCache(Protocol):
    def get(self, key: str) -> dict[str, Any] | None: ...
    def set(self, key: str, value: dict[str, Any]) -> None: ...


class MemoryAnswerCache:
    def __init__(self, ttl_seconds: int) -> None:
        self.ttl = ttl_seconds
        self._data: dict[str, tuple[float, dict[str, Any]]] = {}

    def get(self, key: str) -> dict[str, Any] | None:
        item = self._data.get(key)
        if item is None or item[0] < time.time():
            self._data.pop(key, None)
            return None
        return item[1]

    def set(self, key: str, value: dict[str, Any]) -> None:
        self._data[key] = (time.time() + self.ttl, value)


class DynamoAnswerCache:
    """Items expire through DynamoDB TTL; expired-but-not-yet-deleted items are filtered."""

    def __init__(self, table: Any, ttl_seconds: int) -> None:
        self.table = table
        self.ttl = ttl_seconds

    def get(self, key: str) -> dict[str, Any] | None:
        item = self.table.get_item(Key={"pk": key, "sk": "answer"}).get("Item")
        if not item or int(item["expires_at"]) < time.time():
            return None
        return json.loads(item["payload"])

    def set(self, key: str, value: dict[str, Any]) -> None:
        self.table.put_item(
            Item={
                "pk": key,
                "sk": "answer",
                "payload": json.dumps(value),
                "expires_at": int(time.time()) + self.ttl,
            }
        )


def build_answer_cache(settings: Settings) -> AnswerCache:
    if settings.kv_backend == "memory":
        return MemoryAnswerCache(settings.cache_ttl_seconds)
    from compliance_assistant.storage.dynamo import dynamodb_resource, ensure_table

    table = ensure_table(
        dynamodb_resource(settings), settings.cache_table, ttl_attribute="expires_at"
    )
    return DynamoAnswerCache(table, settings.cache_ttl_seconds)
