"""DynamoDB helpers (DynamoDB Local in docker compose, DynamoDB in AWS)."""

from __future__ import annotations

from typing import Any

from compliance_assistant.config import Settings


def dynamodb_resource(settings: Settings) -> Any:
    import boto3

    return boto3.resource(
        "dynamodb",
        endpoint_url=settings.dynamodb_endpoint_url,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
        region_name=settings.aws_region,
    )


def ensure_table(resource: Any, name: str, *, ttl_attribute: str | None = None) -> Any:
    """Create a `pk` (hash) + `sk` (range) table if it does not exist yet."""
    client = resource.meta.client
    if name not in client.list_tables()["TableNames"]:
        client.create_table(
            TableName=name,
            KeySchema=[
                {"AttributeName": "pk", "KeyType": "HASH"},
                {"AttributeName": "sk", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "pk", "AttributeType": "S"},
                {"AttributeName": "sk", "AttributeType": "S"},
            ],
            BillingMode="PAY_PER_REQUEST",
        )
        client.get_waiter("table_exists").wait(TableName=name)
        if ttl_attribute:
            try:
                client.update_time_to_live(
                    TableName=name,
                    TimeToLiveSpecification={"Enabled": True, "AttributeName": ttl_attribute},
                )
            except Exception:  # noqa: BLE001 - DynamoDB Local may not support TTL updates
                pass
    return resource.Table(name)
