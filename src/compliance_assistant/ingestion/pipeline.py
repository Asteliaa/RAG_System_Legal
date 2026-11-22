"""Local orchestration of the Lambda-style handlers (Step Functions stand-in)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from compliance_assistant.container import Container
from compliance_assistant.ingestion import handlers

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[3] / "data"


def run_pipeline(event: dict[str, Any], container: Container, *, detect_changes: bool = True):
    event = handlers.doc_upload(event, container)
    event = handlers.doc_parse(event, container)
    event = handlers.doc_index(event, container)
    if detect_changes:
        event = handlers.change_detector(event, container)
    return event


def ingest_act(container: Container, path: Path, celex: str, short_name: str, source_url: str):
    return run_pipeline(
        {
            "kind": "act",
            "filename": path.name,
            "local_path": str(path),
            "celex": celex,
            "short_name": short_name,
            "source_url": source_url,
        },
        container,
    )


def ingest_policy(container: Container, path: Path, tenant_id: str):
    return run_pipeline(
        {"kind": "policy", "filename": path.name, "local_path": str(path), "tenant_id": tenant_id},
        container,
        detect_changes=False,
    )


def seed(container: Container, data_dir: Path = DATA_DIR, acts: list[str] | None = None) -> dict:
    """Ingest the acts in data/acts/manifest.json and every policy in data/policies/<tenant>/."""
    manifest = json.loads((data_dir / "acts" / "manifest.json").read_text(encoding="utf-8"))
    summary: dict[str, Any] = {"acts": [], "policies": []}
    for entry in manifest:
        if acts and entry["short_name"] not in acts and entry["celex"] not in acts:
            continue
        ev = ingest_act(
            container,
            data_dir / "acts" / entry["file"],
            entry["celex"],
            entry["short_name"],
            entry["source_url"],
        )
        summary["acts"].append({k: ev[k] for k in ("celex", "provision_count", "indexed")})
        log.info("Ingested %s (%s provisions)", entry["short_name"], ev["provision_count"])
    for tenant_dir in sorted((data_dir / "policies").iterdir()):
        if not tenant_dir.is_dir():
            continue
        for f in sorted(tenant_dir.iterdir()):
            if f.suffix.lower() in (".md", ".txt", ".pdf"):
                ev = ingest_policy(container, f, tenant_dir.name)
                summary["policies"].append(
                    {"tenant": tenant_dir.name, "file": f.name, "sections": ev["section_count"]}
                )
    return summary
