from pathlib import Path

from compliance_assistant.db import repository as repo
from compliance_assistant.db.models import ChangeEvent
from compliance_assistant.ingestion.handlers import split_long
from compliance_assistant.ingestion.parsers import parse_eurlex_xhtml, parse_markdown_policy
from compliance_assistant.ingestion.pipeline import DATA_DIR
from compliance_assistant.text import sha256

DORA = DATA_DIR / "acts" / "32022R2554_dora.xhtml"


def test_parse_dora_articles_and_paragraphs():
    act = parse_eurlex_xhtml(DORA.read_bytes())
    assert "2022/2554" in act.title
    refs = {p.ref: p for p in act.provisions}
    assert len({p.article for p in act.provisions}) == 64
    p = refs["art_19.4"]
    assert p.heading.startswith("Reporting of major ICT-related incidents")
    assert "(a) an initial notification" in p.text
    assert len(refs) == len(act.provisions)  # refs are unique


def test_split_long_keeps_point_boundaries():
    text = "1. Definitions: " + " ".join(f"({i}) term {i} means " + "x " * 120 for i in range(1, 8))
    chunks = split_long(text, limit=600)
    assert len(chunks) > 1
    assert all(len(c) <= 900 for c in chunks)
    assert chunks[1].startswith("(")


def test_markdown_policy_sections_ignore_blockquotes():
    md = "# Title\n\n> disclaimer\n\n## 1. A\ntext a\n\n## 2. B\ntext b\n"
    policy = parse_markdown_policy(md, "fallback")
    assert policy.title == "Title"
    assert policy.sections == [("1. A", "text a"), ("2. B", "text b")]


def test_new_act_version_creates_change_events(container):
    act = parse_eurlex_xhtml(DORA.read_bytes())
    with container.sessions.begin() as s:
        repo.upsert_act_version(
            s,
            celex="X",
            short_name="X",
            title="t",
            source_url="",
            source_key=None,
            provisions=act.provisions,
        )
    changed = list(act.provisions)
    target = next(i for i, p in enumerate(changed) if p.ref == "art_19.1")
    new_text = changed[target].text + " Amended: within 4 hours."
    changed[target] = type(changed[target])(
        **{**changed[target].__dict__, "text": new_text, "content_hash": sha256(new_text)}
    )
    removed = changed.pop()  # last provision disappears
    with container.sessions.begin() as s:
        a, changes = repo.upsert_act_version(
            s,
            celex="X",
            short_name="X",
            title="t",
            source_url="",
            source_key=None,
            provisions=changed,
        )
        assert a.version == 2
        kinds = {(c.ref, c.change_type) for c in changes}
        assert kinds == {("art_19.1", "modified"), (removed.ref, "removed")}
        current = repo.get_provision(s, "X", "art_19.1")
        assert current.version == 2 and current.text.endswith("4 hours.")
        assert s.query(ChangeEvent).count() == 2


def test_seed_indexes_acts_and_policies(seeded):
    with seeded.sessions() as s:
        assert {a.short_name for a in repo.list_acts(s)} == {"DORA"}
        assert len(repo.list_policies(s, "acme-bank")) == 3
        assert len(repo.list_policies(s, "nordic-pay")) == 1
    assert Path(DATA_DIR / "golden" / "qa_golden_v1.jsonl").exists()
