"""Data-access functions. Every policy-related query takes an explicit `tenant_id`."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from compliance_assistant.db.models import (
    Act,
    Assessment,
    ChangeEvent,
    GapAnalysis,
    GapStatus,
    Obligation,
    Policy,
    PolicySection,
    Provision,
    ReviewDecision,
)


@dataclass(frozen=True)
class ParsedProvision:
    ref: str
    article: str
    paragraph: str | None
    heading: str | None
    text: str
    content_hash: str


@dataclass(frozen=True)
class ProvisionChange:
    ref: str
    change_type: str  # added | modified | removed
    old_text: str | None
    new_text: str | None


# --------------------------------------------------------------------------- acts


def get_act(session: Session, celex: str) -> Act | None:
    return session.scalar(select(Act).where(Act.celex == celex))


def list_acts(session: Session) -> Sequence[Act]:
    return session.scalars(select(Act).order_by(Act.celex)).all()


def upsert_act_version(
    session: Session,
    *,
    celex: str,
    short_name: str,
    title: str,
    source_url: str,
    source_key: str | None,
    provisions: Iterable[ParsedProvision],
) -> tuple[Act, list[ProvisionChange]]:
    """Store a (new version of an) act. Unchanged provisions are kept as they are; changed
    ones get a new row with `version+1` and the old row is marked `is_current=False`.

    Returns the act and the list of changes relative to the previous version (empty on the
    first ingest).
    """
    act = get_act(session, celex)
    first_ingest = act is None
    if act is None:
        act = Act(celex=celex, short_name=short_name, title=title, source_url=source_url)
        session.add(act)
        session.flush()
    else:
        act.version += 1
    act.title, act.source_url, act.source_key = title, source_url, source_key

    current = {p.ref: p for p in current_provisions(session, act.id)}
    incoming = {p.ref: p for p in provisions}
    changes: list[ProvisionChange] = []

    for ref, new in incoming.items():
        old = current.get(ref)
        if old is not None and old.content_hash == new.content_hash:
            continue
        version = 1
        if old is not None:
            old.is_current = False
            version = old.version + 1
            changes.append(ProvisionChange(ref, "modified", old.text, new.text))
        elif not first_ingest:
            changes.append(ProvisionChange(ref, "added", None, new.text))
        session.add(
            Provision(
                act_id=act.id,
                ref=ref,
                article=new.article,
                paragraph=new.paragraph,
                heading=new.heading,
                text=new.text,
                content_hash=new.content_hash,
                version=version,
                is_current=True,
            )
        )
    for ref, old in current.items():
        if ref not in incoming:
            old.is_current = False
            changes.append(ProvisionChange(ref, "removed", old.text, None))

    for ch in changes:
        session.add(
            ChangeEvent(
                celex=celex,
                ref=ch.ref,
                change_type=ch.change_type,
                old_text=ch.old_text,
                new_text=ch.new_text,
            )
        )
    session.flush()
    return act, changes


def current_provisions(
    session: Session, act_id: str, articles: Sequence[str] | None = None
) -> Sequence[Provision]:
    stmt = select(Provision).where(Provision.act_id == act_id, Provision.is_current.is_(True))
    if articles:
        stmt = stmt.where(Provision.article.in_(list(articles)))
    return session.scalars(stmt).all()


def get_provision(session: Session, celex: str, ref: str) -> Provision | None:
    return session.scalar(
        select(Provision)
        .join(Act)
        .where(Act.celex == celex, Provision.ref == ref, Provision.is_current.is_(True))
    )


def get_article(session: Session, celex: str, article: str) -> Sequence[Provision]:
    return session.scalars(
        select(Provision)
        .join(Act)
        .where(Act.celex == celex, Provision.article == article, Provision.is_current.is_(True))
        .order_by(Provision.ref)
    ).all()


def list_change_events(session: Session, celex: str | None = None) -> Sequence[ChangeEvent]:
    stmt = select(ChangeEvent).order_by(ChangeEvent.created_at.desc())
    if celex:
        stmt = stmt.where(ChangeEvent.celex == celex)
    return session.scalars(stmt).all()


# --------------------------------------------------------------------- obligations


def list_obligations(
    session: Session, celex: str, articles: Sequence[str] | None = None
) -> Sequence[Obligation]:
    stmt = (
        select(Obligation)
        .join(Provision)
        .where(Obligation.celex == celex, Provision.is_current.is_(True))
    )
    if articles:
        stmt = stmt.where(Provision.article.in_(list(articles)))
    return session.scalars(stmt.order_by(Provision.ref)).all()


def replace_obligations(
    session: Session, provision: Provision, obligations: Iterable[Obligation]
) -> list[Obligation]:
    for old in list(provision.obligations):
        session.delete(old)
    saved = []
    for ob in obligations:
        ob.provision_id = provision.id
        session.add(ob)
        saved.append(ob)
    session.flush()
    return saved


def similar_obligations(
    session: Session, embedding: Sequence[float], celex: str | None = None, limit: int = 5
) -> list[tuple[Obligation, float]]:
    """Nearest obligations by cosine similarity (pgvector on Postgres, Python elsewhere)."""
    if session.get_bind().dialect.name == "postgresql":
        distance = Obligation.embedding.cosine_distance(list(embedding))  # type: ignore[attr-defined]
        stmt = select(Obligation, distance).where(Obligation.embedding.is_not(None))
        if celex:
            stmt = stmt.where(Obligation.celex == celex)
        rows = session.execute(stmt.order_by(distance).limit(limit)).all()
        return [(ob, 1.0 - float(d)) for ob, d in rows]

    stmt = select(Obligation).where(Obligation.embedding.is_not(None))
    if celex:
        stmt = stmt.where(Obligation.celex == celex)
    scored = [(ob, _cosine(embedding, ob.embedding or [])) for ob in session.scalars(stmt)]
    return sorted(scored, key=lambda x: x[1], reverse=True)[:limit]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ------------------------------------------------------------------------ policies


def create_policy(
    session: Session,
    *,
    tenant_id: str,
    title: str,
    source_key: str | None,
    sections: Iterable[tuple[str, str]],
) -> Policy:
    policy = Policy(tenant_id=tenant_id, title=title, source_key=source_key)
    session.add(policy)
    session.flush()
    for i, (heading, text) in enumerate(sections):
        session.add(
            PolicySection(
                policy_id=policy.id, tenant_id=tenant_id, heading=heading, text=text, position=i
            )
        )
    session.flush()
    return policy


def list_policies(session: Session, tenant_id: str) -> Sequence[Policy]:
    return session.scalars(
        select(Policy).where(Policy.tenant_id == tenant_id).order_by(Policy.title)
    ).all()


def get_policy_by_title(session: Session, tenant_id: str, title: str) -> Policy | None:
    return session.scalar(
        select(Policy).where(Policy.tenant_id == tenant_id, Policy.title == title)
    )


# ------------------------------------------------------------------- gap analyses


def create_gap_analysis(
    session: Session,
    *,
    tenant_id: str,
    celex: str,
    articles: Sequence[str] | None,
    requested_by: str,
) -> GapAnalysis:
    job = GapAnalysis(
        tenant_id=tenant_id,
        celex=celex,
        articles=list(articles) if articles else None,
        requested_by=requested_by,
        status=GapStatus.PENDING,
    )
    session.add(job)
    session.flush()
    return job


def get_gap_analysis(session: Session, job_id: str, tenant_id: str) -> GapAnalysis | None:
    return session.scalar(
        select(GapAnalysis).where(GapAnalysis.id == job_id, GapAnalysis.tenant_id == tenant_id)
    )


def list_gap_analyses(session: Session, tenant_id: str, limit: int = 20) -> Sequence[GapAnalysis]:
    return session.scalars(
        select(GapAnalysis)
        .where(GapAnalysis.tenant_id == tenant_id)
        .order_by(GapAnalysis.created_at.desc())
        .limit(min(limit, 100))
    ).all()


def claim_next_job(session: Session) -> GapAnalysis | None:
    """Pick the oldest job that needs worker attention (new or resumed)."""
    stmt = (
        select(GapAnalysis)
        .where(GapAnalysis.status.in_([GapStatus.PENDING, GapStatus.RESUME_REQUESTED]))
        .order_by(GapAnalysis.created_at)
        .limit(1)
    )
    if session.get_bind().dialect.name == "postgresql":
        stmt = stmt.with_for_update(skip_locked=True)
    return session.scalar(stmt)


def save_assessments(session: Session, job: GapAnalysis, assessments: Iterable[Assessment]) -> None:
    job.assessments.clear()
    session.flush()
    for a in assessments:
        job.assessments.append(a)
    session.flush()


def add_review_decision(
    session: Session,
    job: GapAnalysis,
    *,
    reviewer: str,
    decision: str,
    comment: str | None,
    overrides: dict[str, str] | None,
) -> ReviewDecision:
    rd = ReviewDecision(
        gap_analysis_id=job.id,
        reviewer=reviewer,
        decision=decision,
        comment=comment,
        overrides=overrides,
    )
    session.add(rd)
    session.flush()
    return rd
