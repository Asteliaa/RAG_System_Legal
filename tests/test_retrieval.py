from compliance_assistant.retrieval.hybrid import HybridRetriever, rrf
from compliance_assistant.retrieval.index import Hit, MemoryIndex, SearchDoc
from compliance_assistant.retrieval.models import HashingEmbedder, LexicalReranker


def _doc(i, text, tenant="public", doc_type="provision"):
    emb = HashingEmbedder(64)
    return SearchDoc(
        id=i, doc_type=doc_type, tenant_id=tenant, text=text, embedding=emb.embed_query(text)
    )


def test_rrf_prefers_documents_ranked_high_in_both_lists():
    a, b, c = _doc("a", "x"), _doc("b", "y"), _doc("c", "z")
    fused = rrf([[Hit(a, 3), Hit(b, 2)], [Hit(b, 0.9), Hit(c, 0.5)]])
    assert [d.id for d, _ in fused][0] == "b"


def test_tenant_filter_is_applied_inside_the_index():
    idx = MemoryIndex()
    idx.upsert(
        [
            _doc("p1", "incident reporting procedure", tenant="acme", doc_type="policy"),
            _doc("p2", "incident reporting procedure", tenant="other", doc_type="policy"),
            _doc("r1", "financial entities shall report major incidents"),
        ]
    )
    r = HybridRetriever(idx, HashingEmbedder(64), LexicalReranker())
    ids = {h.doc.id for h in r.search("incident reporting", tenant_id="acme")}
    assert ids == {"p1", "r1"}
    ids = {h.doc.id for h in r.search("incident reporting", tenant_id="acme", doc_type="policy")}
    assert ids == {"p1"}


def test_hybrid_search_finds_dora_incident_reporting(seeded):
    hits = seeded.tools.search_regulations(
        "Which reports must be submitted to the competent authority after a major incident?",
        tenant_id="acme-bank",
    )
    assert "art_19.4" in [h["ref"] for h in hits[:3]]
    assert all(h["citation"].startswith("DORA Art.") for h in hits)


def test_policy_search_never_crosses_tenants(seeded):
    acme = seeded.tools.search_client_policies("incident reporting", tenant_id="acme-bank")
    nordic = seeded.tools.search_client_policies("incident reporting", tenant_id="nordic-pay")
    assert acme and nordic
    assert {h["policy"] for h in nordic} == {"Information Security Policy"}
    assert not {h["id"] for h in acme} & {h["id"] for h in nordic}


def test_regulation_searches_are_cached_but_policy_searches_are_not(seeded):
    r = seeded.retriever
    r.clear_cache()
    before = r.cache_hits
    first = r.search("major incident report", tenant_id="acme-bank", doc_type="provision")
    again = r.search("  Major incident REPORT ", tenant_id="acme-bank", doc_type="provision")
    assert [d.doc.id for d in again] == [d.doc.id for d in first]
    assert r.cache_hits == before + 1
    r.search("incident escalation", tenant_id="acme-bank", doc_type="policy")
    r.search("incident escalation", tenant_id="acme-bank", doc_type="policy")
    assert r.cache_hits == before + 1
    r.clear_cache()
    r.search("major incident report", tenant_id="acme-bank", doc_type="provision")
    assert r.cache_hits == before + 1
