"""LangGraph checkpoint saver backed by DynamoDB.

Layout in a single `pk`/`sk` table:

* checkpoint item: pk = "<thread_id>#<ns>", sk = "cp#<checkpoint_id>"
* pending write:   pk = "<thread_id>#<ns>", sk = "wr#<checkpoint_id>#<task_id>#<idx>"

Checkpoint ids are monotonic (uuid6-based), so a descending range query on the "cp#" prefix
returns the latest checkpoint first. Values are serialised with the graph's serde and stored
as binary attributes. Large checkpoints (>400 KB) are out of scope for this MVP.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from boto3.dynamodb.conditions import Key
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)


def _pk(thread_id: str, ns: str) -> str:
    return f"{thread_id}#{ns}"


def _bytes(value: Any) -> bytes:
    # boto3 returns Binary wrappers for B attributes
    return bytes(value.value) if hasattr(value, "value") else bytes(value)


class DynamoDBSaver(BaseCheckpointSaver):
    def __init__(self, table: Any) -> None:
        super().__init__()
        self.table = table

    # ------------------------------------------------------------------ helpers
    def _query(self, pk: str, prefix: str, descending: bool = False) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        condition = Key("pk").eq(pk)
        if prefix:
            condition = condition & Key("sk").begins_with(prefix)
        kwargs: dict[str, Any] = {
            "KeyConditionExpression": condition,
            "ScanIndexForward": not descending,
        }
        while True:
            resp = self.table.query(**kwargs)
            items.extend(resp.get("Items", []))
            if "LastEvaluatedKey" not in resp:
                return items
            kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]

    def _to_tuple(self, thread_id: str, ns: str, item: dict[str, Any]) -> CheckpointTuple:
        checkpoint_id = item["sk"][3:]
        pk = _pk(thread_id, ns)
        writes = self._query(pk, f"wr#{checkpoint_id}#")
        parent_id = item.get("parent_id")
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": ns,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint=self.serde.loads_typed((item["type"], _bytes(item["checkpoint"]))),
            metadata=self.serde.loads_typed((item["meta_type"], _bytes(item["metadata"]))),
            parent_config=(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": ns,
                        "checkpoint_id": parent_id,
                    }
                }
                if parent_id
                else None
            ),
            pending_writes=[
                (
                    w["task_id"],
                    w["channel"],
                    self.serde.loads_typed((w["type"], _bytes(w["value"]))),
                )
                for w in writes
            ],
        )

    # ------------------------------------------------------------------ sync API
    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = config["configurable"]["thread_id"]
        ns = config["configurable"].get("checkpoint_ns", "")
        pk = _pk(thread_id, ns)
        if checkpoint_id := get_checkpoint_id(config):
            item = self.table.get_item(Key={"pk": pk, "sk": f"cp#{checkpoint_id}"}).get("Item")
        else:
            resp = self.table.query(
                KeyConditionExpression=Key("pk").eq(pk) & Key("sk").begins_with("cp#"),
                ScanIndexForward=False,
                Limit=1,
            )
            item = (resp.get("Items") or [None])[0]
        return self._to_tuple(thread_id, ns, item) if item else None

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        if config is None:
            raise ValueError("DynamoDBSaver.list requires a config with a thread_id")
        thread_id = config["configurable"]["thread_id"]
        ns = config["configurable"].get("checkpoint_ns", "")
        before_id = get_checkpoint_id(before) if before else None
        only_id = get_checkpoint_id(config)
        count = 0
        for item in self._query(_pk(thread_id, ns), "cp#", descending=True):
            cp_id = item["sk"][3:]
            if only_id and cp_id != only_id:
                continue
            if before_id and cp_id >= before_id:
                continue
            tup = self._to_tuple(thread_id, ns, item)
            if filter and not all(tup.metadata.get(k) == v for k, v in filter.items()):
                continue
            if limit is not None and count >= limit:
                return
            count += 1
            yield tup

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        thread_id = config["configurable"]["thread_id"]
        ns = config["configurable"].get("checkpoint_ns", "")
        cp_type, cp_bytes = self.serde.dumps_typed(checkpoint)
        md_type, md_bytes = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))
        item: dict[str, Any] = {
            "pk": _pk(thread_id, ns),
            "sk": f"cp#{checkpoint['id']}",
            "type": cp_type,
            "checkpoint": cp_bytes,
            "meta_type": md_type,
            "metadata": md_bytes,
        }
        if parent := config["configurable"].get("checkpoint_id"):
            item["parent_id"] = parent
        self.table.put_item(Item=item)
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = config["configurable"]["thread_id"]
        ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]
        with self.table.batch_writer(overwrite_by_pkeys=["pk", "sk"]) as batch:
            for idx, (channel, value) in enumerate(writes):
                widx = WRITES_IDX_MAP.get(channel, idx)
                type_, data = self.serde.dumps_typed(value)
                batch.put_item(
                    Item={
                        "pk": _pk(thread_id, ns),
                        "sk": f"wr#{checkpoint_id}#{task_id}#{widx:06d}",
                        "task_id": task_id,
                        "channel": channel,
                        "type": type_,
                        "value": data,
                    }
                )

    def delete_thread(self, thread_id: str) -> None:
        # Only the default namespace is used by this application.
        pk = _pk(thread_id, "")
        with self.table.batch_writer() as batch:
            for item in self._query(pk, ""):
                batch.delete_item(Key={"pk": item["pk"], "sk": item["sk"]})

    # ----------------------------------------------------------------- async API
    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)


def build_checkpointer(settings: Any) -> BaseCheckpointSaver:
    if settings.kv_backend == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()
    from compliance_assistant.storage.dynamo import dynamodb_resource, ensure_table

    return DynamoDBSaver(ensure_table(dynamodb_resource(settings), settings.checkpoint_table))
