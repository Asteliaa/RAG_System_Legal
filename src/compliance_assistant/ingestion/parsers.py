"""Parsers: EUR-Lex XHTML acts -> article paragraphs; policies (Markdown / PDF / text) ->
sections. PDF text extraction uses pdfplumber (the local stand-in for Textract)."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

from lxml import etree, html

from compliance_assistant.db.repository import ParsedProvision
from compliance_assistant.text import normalize_ws, sha256

_ARTICLE_ID = re.compile(r"^art_(\d+[a-z]?)$")
_PARA_ID = re.compile(r"^\d{3}\.(\d{3})$")


@dataclass
class ParsedAct:
    title: str
    provisions: list[ParsedProvision]


def _text(el: etree._Element) -> str:
    """Flatten an element: list tables "(a) | text" become "(a) text"."""
    parts: list[str] = []
    for p in el.iter("{*}p", "p"):
        cls = p.get("class", "")
        if cls in ("oj-ti-art", "oj-sti-art") or "oj-note" in cls:
            continue
        txt = normalize_ws("".join(p.itertext()))
        if txt:
            parts.append(txt)
    out = " ".join(parts)
    return re.sub(r"\((\w{1,4})\) ", r"(\1) ", out)


def parse_eurlex_xhtml(data: bytes) -> ParsedAct:
    root = html.fromstring(data)
    title = normalize_ws(
        " ".join("".join(p.itertext()) for p in root.xpath('//p[@class="oj-doc-ti"]'))
    )
    provisions: list[ParsedProvision] = []
    seen: set[str] = set()
    for art in root.xpath('//div[@class="eli-subdivision"][starts-with(@id, "art_")]'):
        m = _ARTICLE_ID.match(art.get("id", ""))
        if not m:
            continue
        article = m.group(1)
        heading_el = art.xpath('.//p[@class="oj-sti-art"]')
        heading = normalize_ws("".join(heading_el[0].itertext())) if heading_el else None
        paras = [d for d in art.xpath("./div[@id]") if _PARA_ID.match(d.get("id", ""))]
        items: list[tuple[str | None, str]] = []
        if paras:
            for d in paras:
                num = str(int(_PARA_ID.match(d.get("id", "")).group(1)))  # type: ignore[union-attr]
                items.append((num, _text(d)))
        else:
            items.append((None, _text(art)))
        for para, text in items:
            ref = f"art_{article}.{para}" if para else f"art_{article}"
            if not text or ref in seen:
                continue
            seen.add(ref)
            provisions.append(
                ParsedProvision(
                    ref=ref,
                    article=article,
                    paragraph=para,
                    heading=heading,
                    text=text,
                    content_hash=sha256(text),
                )
            )
    return ParsedAct(title=title, provisions=provisions)


@dataclass
class ParsedPolicy:
    title: str
    sections: list[tuple[str, str]]


def parse_markdown_policy(text: str, fallback_title: str) -> ParsedPolicy:
    title = fallback_title
    sections: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## ") or line.startswith("### "):
            sections.append((line.lstrip("#").strip(), []))
        elif line.strip() and not line.startswith(">"):
            if not sections:
                sections.append(("Introduction", []))
            sections[-1][1].append(line.strip())
    return ParsedPolicy(
        title=title,
        sections=[(h, normalize_ws(" ".join(body))) for h, body in sections if body],
    )


_HEADING = re.compile(r"^(\d+(\.\d+)*\.?)\s+[A-Z][^.]{2,80}$")


def parse_pdf_policy(data: bytes, fallback_title: str) -> ParsedPolicy:
    import pdfplumber

    lines: list[str] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            lines.extend((page.extract_text() or "").splitlines())
    title = lines[0].strip() if lines else fallback_title
    sections: list[tuple[str, list[str]]] = []
    for line in lines[1:]:
        if _HEADING.match(line.strip()):
            sections.append((line.strip(), []))
        elif line.strip():
            if not sections:
                sections.append(("Introduction", []))
            sections[-1][1].append(line.strip())
    return ParsedPolicy(
        title=title or fallback_title,
        sections=[(h, normalize_ws(" ".join(body))) for h, body in sections if body],
    )


def parse_policy(filename: str, data: bytes) -> ParsedPolicy:
    stem = filename.rsplit("/", 1)[-1].rsplit(".", 1)[0].replace("_", " ").replace("-", " ")
    if filename.lower().endswith(".pdf"):
        return parse_pdf_policy(data, stem)
    return parse_markdown_policy(data.decode("utf-8"), stem)
