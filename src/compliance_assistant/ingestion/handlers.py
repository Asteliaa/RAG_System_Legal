"""Ingestion steps written as AWS Lambda handlers: `handler(event, context) -> event`.

In AWS these would be four functions wired by S3 events / Step Functions:

    doc_upload -> doc_parse -> doc_index -> change_detector

Locally `pipeline.run_pipeline` chains them in-process. Each handler only takes JSON-able
events, so the same code can be deployed as Lambdas without changes.
"""

from __future__ import annotations

import base64
import logging
import re
from pathlib import Path
from typing import Any

from compliance_assistant.container import Container, get_container
from compliance_assistant.db import repository as repo
from compliance_assistant.db.models import Act, Policy, PolicySection
from compliance_assistant.ingestion.parsers import parse_eurlex_xhtml, parse_policy
from compliance_assistant.retrieval.index import PUBLIC_TENANT, SearchDoc

log = logging.getLogger(__name__)

Event = dict[str, Any]
MAX_CHUNK_CHARS = 1500


def _container(context: Any) -> Container:
    return context if isinstance(context, Container) else get_container()


# ---------------------------------------------------------------- 1. doc-upload


def doc_upload(event: Event, context: Any = None) -> Event:
    """Store the raw file in object storage.

    event: {"kind": "act"|"policy", "filename", "content_b64" | "local_path",
            act: "celex", "short_name", "source_url" | policy: "tenant_id"}
    """
    c = _container(context)
    if "local_path" in event:
        data = Path(event["local_path"]).read_bytes()
    else:
        data = base64.b64decode(event["content_b64"])
    filename = event["filename"]
    if event["kind"] == "act":
        key = f"acts/{event['celex']}/{filename}"
    else:
        key = f"policies/{event['tenant_id']}/{filename}"
    c.object_store.put(key, data)
    out = {k: v for k, v in event.items() if k not in ("content_b64", "local_path")}
    return {**out, "object_key": key}


# ----------------------------------------------------------------- 2. doc-parse


def doc_parse(event: Event, context: Any = None) -> Event:
    """Parse the stored file and persist structured rows (with version/change tracking)."""
    c = _container(context)
    data = c.object_store.get(event["object_key"])
    with c.sessions.begin() as session:
        if event["kind"] == "act":
            parsed = parse_eurlex_xhtml(data)
            act, changes = repo.upsert_act_version(
                session,
                celex=event["celex"],
                short_name=event.get("short_name", event["celex"]),
                title=parsed.title,
                source_url=event.get("source_url", ""),
                source_key=event["object_key"],
                provisions=parsed.provisions,
            )
            log.info(
                "Parsed %s v%s: %d provisions, %d changes",
                act.celex,
                act.version,
                len(parsed.provisions),
                len(changes),
            )
            return {
                **event,
                "act_version": act.version,
                "provision_count": len(parsed.provisions),
                "changes": [{"ref": ch.ref, "change_type": ch.change_type} for ch in changes],
            }
        policy_doc = parse_policy(event["filename"], data)
        existing = repo.get_policy_by_title(session, event["tenant_id"], policy_doc.title)
        replaced_ids: list[str] = []
        if existing is not None:
            replaced_ids = [f"policy:{s.id}" for s in existing.sections]
            session.delete(existing)
            session.flush()
        policy = repo.create_policy(
            session,
            tenant_id=event["tenant_id"],
            title=policy_doc.title,
            source_key=event["object_key"],
            sections=policy_doc.sections,
        )
        return {
            **event,
            "policy_id": policy.id,
            "replaced_section_ids": replaced_ids,
            "section_count": len(policy_doc.sections),
        }


# ----------------------------------------------------------------- 3. doc-index


def split_long(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split long provisions (e.g. definition lists) at point boundaries "(a)", "(12)"."""
    if len(text) <= limit:
        return [text]
    pieces = re.split(r"\s(?=\(\d{1,3}\)\s|\([a-z]{1,4}\)\s)", text)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > limit:
            chunks.append(current.strip())
            current = ""
        current += " " + piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def doc_index(event: Event, context: Any = None) -> Event:
    """Embed new/changed rows, store vectors in Postgres and upsert the search index."""
    c = _container(context)
    docs: list[SearchDoc] = []
    stale_ids: list[str] = []
    with c.sessions.begin() as session:
        if event["kind"] == "act":
            act = repo.get_act(session, event["celex"])
            assert act is not None
            todo = [p for p in repo.current_provisions(session, act.id) if p.embedding is None]
            changed = {ch["ref"] for ch in event.get("changes", [])}
            # a provision may have been indexed as several chunks: "<ref>#<k>"
            stale_ids = [
                f"{act.celex}:{ref}{suffix}"
                for ref in changed
                for suffix in ["", *(f"#{k}" for k in range(30))]
            ]
            if todo:
                docs.extend(_provision_docs(c, act, todo))
        else:
            policy = session.get(Policy, event["policy_id"])
            assert policy is not None
            sections: list[PolicySection] = list(policy.sections)
            vectors = c.embedder.embed_documents([f"{s.heading}\n{s.text}" for s in sections])
            for s, v in zip(sections, vectors, strict=True):
                docs.append(
                    SearchDoc(
                        id=f"policy:{s.id}",
                        doc_type="policy",
                        tenant_id=policy.tenant_id,
                        text=s.text,
                        heading=s.heading,
                        policy_id=policy.id,
                        policy_title=policy.title,
                        embedding=v,
                    )
                )
            stale_ids = event.get("replaced_section_ids", [])
    if stale_ids:
        c.index.delete(stale_ids)
    for i in range(0, len(docs), 200):
        c.index.upsert(docs[i : i + 200])
    if docs and "retriever" in c.overrides:  # drop cached searches over the old text
        c.retriever.clear_cache()
    return {**event, "indexed": len(docs)}


def _provision_docs(
    c: Container, act: Act, provisions: list, vectors: list | None = None
) -> list[SearchDoc]:
    """Chunk provisions, embed all chunks in one batch, and set each provision's own vector
    (stored in pgvector) to the normalised mean of its chunk vectors.

    `vectors` (stored provision embeddings) is reused for single-chunk provisions, so a
    reindex does not recompute them."""
    chunked = [(p, split_long(p.text)) for p in provisions]
    texts: list[str] = []
    reuse: dict[int, list[float]] = {}
    for i, (p, chunks) in enumerate(chunked):
        if vectors is not None and len(chunks) == 1 and vectors[i] is not None:
            reuse[len(texts)] = vectors[i]
        texts.extend(f"{p.heading or ''}\n{ch}" for ch in chunks)
    to_embed = [t for j, t in enumerate(texts) if j not in reuse]
    fresh = iter(c.embedder.embed_documents(to_embed) if to_embed else [])
    all_vecs = [reuse[j] if j in reuse else next(fresh) for j in range(len(texts))]

    docs: list[SearchDoc] = []
    pos = 0
    for p, chunks in chunked:
        chunk_vecs = all_vecs[pos : pos + len(chunks)]
        pos += len(chunks)
        if p.embedding is None:
            p.embedding = _mean(chunk_vecs)
        for k, (chunk, cv) in enumerate(zip(chunks, chunk_vecs, strict=True)):
            docs.append(
                SearchDoc(
                    id=f"{act.celex}:{p.ref}" + (f"#{k}" if len(chunks) > 1 else ""),
                    doc_type="provision",
                    tenant_id=PUBLIC_TENANT,
                    text=chunk,
                    heading=p.heading or "",
                    celex=act.celex,
                    ref=p.ref,
                    citation=f"{act.short_name} {p.citation}",
                    act_name=act.short_name,
                    embedding=cv,
                )
            )
    return docs


def _mean(vectors: list[list[float]]) -> list[float]:
    if len(vectors) == 1:
        return vectors[0]
    mean = [sum(col) / len(vectors) for col in zip(*vectors, strict=True)]
    norm = sum(x * x for x in mean) ** 0.5 or 1.0
    return [x / norm for x in mean]


# ----------------------------------------------------------- 4. change-detector


def change_detector(event: Event, context: Any = None) -> Event:
    """When an act version changed provisions, run the change-impact agent per tenant."""
    c = _container(context)
    if event.get("kind") != "act" or not event.get("changes"):
        return {**event, "impact_runs": 0}
    from compliance_assistant.agents.runner import run_change_impact

    with c.sessions() as session:
        tenants = sorted({p.tenant_id for p in session.query(Policy).all()})
    for tenant in tenants:
        run_change_impact(c, tenant_id=tenant, celex=event["celex"])
    return {**event, "impact_runs": len(tenants)}
