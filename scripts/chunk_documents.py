#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import re
from typing import Any

VISA_TYPE_MAP: dict[str, list[str]] = {
    "§16b": ["student"],
    "§16c": ["student", "language_course"],
    "§18": ["work"],
    "§18b": ["work", "blue_card"],
    "§18c": ["work", "job_seeker"],
    "§27": ["family"],
    "§28": ["family"],
    "§29": ["family"],
    "§30": ["family", "spouse"],
    "§32": ["family", "child"],
    "Art.21": ["tourist", "schengen"],
    "Art.24": ["tourist", "schengen"],
}

_DOC_PATTERNS: dict[str, str] = {
    "zulassungsbescheid": "Zulassungsbescheid",
    "immatrikulation": "Immatrikulationsnachweis",
    "finanzierungsnachweis": "Finanzierungsnachweis",
    "sperrkonto": "Sperrkonto-Nachweis",
    "krankenversicherung": "Krankenversicherungsnachweis",
    "arbeitsvertrag": "Arbeitsvertrag",
    "job offer": "Arbeitsvertrag",
    "pass": "Reisepass",
    "reisepass": "Reisepass",
    "mietvertrag": "Mietvertrag",
    "geburtsurkunde": "Geburtsurkunde",
    "heiratsurkunde": "Heiratsurkunde",
}


def split_tokens(text: str, chunk_size: int, overlap: int) -> list[str]:
    tokens = text.split()
    if not tokens:
        return []

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(tokens), step):
        block = tokens[start: start + chunk_size]
        if not block:
            break
        chunks.append(" ".join(block))
        if start + chunk_size >= len(tokens):
            break
    return chunks


def make_chunk_id(parent_doc_id: str, index: int, text: str) -> str:
    digest = hashlib.sha1(
        f"{parent_doc_id}|{index}|{text}".encode("utf-8")).hexdigest()[:10]
    return f"{parent_doc_id}-c{index}-{digest}"


def _normalize_article(article: str) -> str:
    return article.lower().replace(" ", "")


def infer_visa_type(article: str) -> list[str]:
    normalized = _normalize_article(article)
    matched: list[str] = []
    for key, values in VISA_TYPE_MAP.items():
        if _normalize_article(key) in normalized:
            for value in values:
                if value not in matched:
                    matched.append(value)
    return matched


def extract_visa_metadata(chunk_text: str, article: str) -> dict[str, Any]:
    text = chunk_text.lower()
    visa_type = infer_visa_type(article)

    document_category = None
    applies_to: list[str] = []

    if "schengen" in text or "visa code" in text or "art. 21" in article.lower() or "art. 24" in article.lower():
        document_category = "schengen_visa"
    elif any(k in text for k in ("beschv", "arbeit", "employment", "blue card", "beschäftigung")):
        document_category = "work_permit"
    elif any(k in text for k in ("aufenthalt", "aufenthg", "aufenthv", "residence")):
        document_category = "residence_permit"
    elif any(k in text for k in ("regulation", "directive", "verordnung", "richtlinie")):
        document_category = "eu_regulation"

    if any(k in text for k in ("drittstaatsangehör", "non-eu", "ausländer", "non eu")):
        applies_to = ["non_eu_nationals"]
    elif any(k in text for k in ("eu-bürger", "unionsbürger", "union citizen", "eu national")):
        applies_to = ["eu_nationals"]
    elif text:
        applies_to = ["all"]

    requires_docs: list[str] = []
    for marker, normalized_doc in _DOC_PATTERNS.items():
        if marker in text and normalized_doc not in requires_docs:
            requires_docs.append(normalized_doc)

    deadline_weeks = None
    processing_time = None
    fee_eur = None

    deadline_match = re.search(
        r"(\d{1,2})\s*(wochen|weeks)\s*(vor|before)", text)
    if deadline_match:
        deadline_weeks = int(deadline_match.group(1))

    processing_match = re.search(
        r"(?:bearbeitungszeit|processing(?:\s+time)?|entscheidung(?:\s+innerhalb)?)\D{0,20}(\d{1,3})\s*(wochen|weeks|tage|days)",
        text,
    )
    if processing_match:
        value = int(processing_match.group(1))
        unit = processing_match.group(2)
        if unit in {"tage", "days"}:
            processing_time = f"{value} days"
        else:
            processing_time = f"{value} weeks"

    fee_match = re.search(r"(\d{1,4}(?:[\.,]\d{1,2})?)\s*(?:eur|€)", text)
    if fee_match:
        fee_raw = fee_match.group(1).replace(",", ".")
        try:
            fee_eur = float(fee_raw)
        except ValueError:
            fee_eur = None

    return {
        "visa_type": visa_type,
        "document_category": document_category,
        "applies_to": applies_to,
        "requires_docs": requires_docs,
        "processing_info": {
            "deadline_weeks": deadline_weeks,
            "processing_time": processing_time,
            "fee_eur": fee_eur,
        },
    }


def chunk_documents(documents: list[dict[str, Any]], chunk_size: int, overlap: int, index_version: str) -> list[dict[str, Any]]:
    all_chunks: list[dict[str, Any]] = []

    for doc in documents:
        full_text = doc.get("full_text", "")
        parts = split_tokens(full_text, chunk_size=chunk_size, overlap=overlap)
        total = len(parts)

        article = str(doc.get("citation") or doc.get(
            "article_or_paragraph") or "")

        for idx, chunk_text in enumerate(parts, start=1):
            chunk_id = make_chunk_id(str(doc["doc_id"]), idx, chunk_text)
            prev_chunk_id = make_chunk_id(
                str(doc["doc_id"]), idx - 1, parts[idx - 2]) if idx > 1 else None
            next_chunk_id = make_chunk_id(
                str(doc["doc_id"]), idx + 1, parts[idx]) if idx < total else None

            visa_meta = extract_visa_metadata(
                chunk_text=chunk_text, article=article)
            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "parent_doc_id": doc["doc_id"],
                    "jurisdiction": doc.get("jurisdiction", "EU"),
                    "source": doc.get("source", "unknown"),
                    "title": doc.get("title", "Untitled"),
                    "section_path": doc.get("citation", doc.get("title", "n/a")),
                    "article_or_paragraph": doc.get("citation"),
                    "chunk_text": chunk_text,
                    "token_count": len(chunk_text.split()),
                    "prev_chunk_id": prev_chunk_id,
                    "next_chunk_id": next_chunk_id,
                    "embedding_model_version": "hash-embedding-v1",
                    "index_version": index_version,
                    **visa_meta,
                }
            )

    return all_chunks
