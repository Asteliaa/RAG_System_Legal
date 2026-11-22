"""Small text utilities shared by the lexical index, hashing embedder and fake LLM."""

from __future__ import annotations

import hashlib
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """a an and are as at be by for from has have in into is it its of on or that the their
    them they this to was were which with within shall may must should such any all other
    those these where when whether than not no been being also each under referred
    paragraph article point regulation what who how do does i we our us""".split()
)


def tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _stem(tok: str) -> str:
    for suffix in ("ations", "ation", "ities", "ings", "ing", "ies", "es", "ed", "s"):
        if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
            return tok[: -len(suffix)]
    return tok


def content_tokens(text: str) -> list[str]:
    return [_stem(t) for t in tokens(text) if t not in STOPWORDS and len(t) > 1]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
