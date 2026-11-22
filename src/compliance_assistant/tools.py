"""Domain tools shared by the LangGraph agents, the REST API and the MCP server.

All policy access is tenant-scoped; regulation access is public."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from compliance_assistant.db import repository as repo
from compliance_assistant.db.models import Obligation, Provision
from compliance_assistant.llm.client import complete_json
from compliance_assistant.llm.prompts import extract_obligations_prompt

if TYPE_CHECKING:
    from compliance_assistant.container import Container

log = logging.getLogger(__name__)


class ExtractedObligation(BaseModel):
    actor: str
    action: str
    deadline: str | None = None
    category: str | None = "other"


class ExtractedObligations(BaseModel):
    obligations: list[ExtractedObligation] = Field(default_factory=list)


def provision_dict(p: Provision, act_name: str | None = None) -> dict[str, Any]:
    name = act_name or (p.act.short_name if p.act else "")
    return {
        "celex": p.act.celex if p.act else None,
        "ref": p.ref,
        "citation": f"{name} {p.citation}".strip(),
        "heading": p.heading,
        "text": p.text,
        "version": p.version,
    }


def obligation_dict(o: Obligation) -> dict[str, Any]:
    return {
        "id": o.id,
        "celex": o.celex,
        "ref": o.provision.ref,
        "citation": f"{o.provision.act.short_name} {o.provision.citation}",
        "actor": o.actor,
        "action": o.action,
        "deadline": o.deadline,
        "category": o.category,
    }


class ComplianceTools:
    def __init__(self, container: Container) -> None:
        self.c = container

    # ------------------------------------------------------------- regulations
    def search_regulations(
        self, query: str, *, tenant_id: str, celex: str | None = None, top_k: int | None = None
    ) -> list[dict[str, Any]]:
        hits = self.c.retriever.search(
            query,
            tenant_id=tenant_id,
            doc_type="provision",
            celex=celex,
            top_k=top_k or self.c.settings.retrieval_top_k,
        )
        return [
            {
                "id": h.doc.id,
                "celex": h.doc.celex,
                "ref": h.doc.ref,
                "citation": h.doc.citation,
                "heading": h.doc.heading,
                "text": h.doc.text,
                "score": round(h.score, 4),
            }
            for h in hits
        ]

    def get_provision(self, celex: str, ref: str) -> dict[str, Any] | None:
        """`ref` is a paragraph ("art_19.4") or a whole article ("art_19" / "19")."""
        with self.c.sessions() as s:
            if "." in ref:
                p = repo.get_provision(s, celex, ref)
                return provision_dict(p) if p else None
            article = ref.removeprefix("art_")
            paras = repo.get_article(s, celex, article)
            if not paras:
                return None
            ordered = sorted(paras, key=lambda p: int(p.paragraph or 0))
            return {
                "celex": celex,
                "ref": f"art_{article}",
                "citation": f"{ordered[0].act.short_name} Art. {article}",
                "heading": ordered[0].heading,
                "text": "\n".join(p.text for p in ordered),
                "paragraphs": [p.ref for p in ordered],
            }

    def list_acts(self) -> list[dict[str, Any]]:
        with self.c.sessions() as s:
            return [
                {
                    "celex": a.celex,
                    "short_name": a.short_name,
                    "title": a.title,
                    "version": a.version,
                    "source_url": a.source_url,
                }
                for a in repo.list_acts(s)
            ]

    # ------------------------------------------------------------- obligations
    def list_obligations(
        self, celex: str, articles: list[str] | None = None
    ) -> list[dict[str, Any]]:
        with self.c.sessions() as s:
            return [obligation_dict(o) for o in repo.list_obligations(s, celex, articles)]

    def extract_obligations(
        self, celex: str, articles: list[str], *, force: bool = False
    ) -> list[dict[str, Any]]:
        """Extract obligations for the given articles with the LLM and store them in the
        obligation registry (with embeddings for similarity search)."""
        with self.c.sessions.begin() as s:
            act = repo.get_act(s, celex)
            if act is None:
                raise ValueError(f"Unknown act {celex}")
            provisions = repo.current_provisions(s, act.id, articles)
            for p in provisions:
                if p.obligations and not force:
                    continue
                result = complete_json(
                    self.c.llm,
                    extract_obligations_prompt(provision_dict(p, act.short_name)),
                    ExtractedObligations,
                )
                obs = [
                    Obligation(
                        celex=celex,
                        actor=o.actor,
                        action=o.action,
                        deadline=o.deadline,
                        category=o.category,
                    )
                    for o in result.obligations
                ]
                if obs:
                    vectors = self.c.embedder.embed_documents([o.action for o in obs])
                    for o, v in zip(obs, vectors, strict=True):
                        o.embedding = v
                repo.replace_obligations(s, p, obs)
        return self.list_obligations(celex, articles)

    def similar_obligations(
        self, text: str, celex: str | None = None, limit: int = 5
    ) -> list[dict[str, Any]]:
        vec = self.c.embedder.embed_query(text)
        with self.c.sessions() as s:
            return [
                {**obligation_dict(o), "similarity": round(score, 4)}
                for o, score in repo.similar_obligations(s, vec, celex, limit)
            ]

    # ---------------------------------------------------------------- policies
    def search_client_policies(
        self, query: str, *, tenant_id: str, top_k: int = 4
    ) -> list[dict[str, Any]]:
        hits = self.c.retriever.search(query, tenant_id=tenant_id, doc_type="policy", top_k=top_k)
        return [
            {
                "id": h.doc.id,
                "policy": h.doc.policy_title,
                "heading": h.doc.heading,
                "text": h.doc.text,
                "score": round(h.score, 4),
            }
            for h in hits
            # defence in depth: never return another tenant's policy
            if h.doc.tenant_id == tenant_id
        ]
