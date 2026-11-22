"""Retrieval and answer metrics, implemented by hand so they are easy to inspect."""

from __future__ import annotations

from collections.abc import Sequence


def article_of(ref: str) -> str:
    """'32022R2554:art_19.4' -> '32022R2554:art_19'."""
    return ref.split(".", 1)[0]


def first_hit_rank(retrieved: Sequence[str], expected: Sequence[str], level: str) -> int | None:
    if level == "article":
        exp = {article_of(e) for e in expected}
        retrieved = [article_of(r) for r in retrieved]
    else:
        exp = set(expected)
    for rank, ref in enumerate(retrieved, start=1):
        if ref in exp:
            return rank
    return None


def hit_at_k(ranks: Sequence[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def mrr(ranks: Sequence[int | None]) -> float:
    return sum(1.0 / r for r in ranks if r is not None) / len(ranks) if ranks else 0.0


def dedupe(refs: Sequence[str]) -> list[str]:
    """Several chunks of one long provision share a ref; keep first occurrence."""
    seen: set[str] = set()
    out = []
    for r in refs:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out
