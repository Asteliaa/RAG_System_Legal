from compliance_assistant.agents import runner
from compliance_assistant.agents.graph import build_graph
from compliance_assistant.db.models import GapAnalysis, GapStatus
from compliance_assistant.llm.fake import FakeLLM
from compliance_assistant.worker import process_one


def test_qa_answer_is_cited_and_verified(seeded):
    res = runner.ask(
        seeded,
        tenant_id="acme-bank",
        user="u",
        question="Which criteria are used to classify ICT-related incidents?",
    )
    assert res["route"] == "qa"
    assert res["status"] == "verified"
    assert "DORA Art. 18(1)" in res["answer"]
    assert any(c["ref"] == "art_18.1" for c in res["citations"])
    assert "not legal advice" in res["answer"]


def test_qa_abstains_out_of_scope(seeded):
    res = runner.ask(
        seeded,
        tenant_id="acme-bank",
        user="u",
        question="What is the corporate income tax rate in Germany?",
    )
    assert res["answer"].startswith("I cannot answer")
    assert res["citations"] == []


def test_answers_are_cached_per_tenant(seeded):
    q = "Must resilience tests be performed by independent parties?"
    first = runner.ask(seeded, tenant_id="acme-bank", user="u", question=q)
    second = runner.ask(seeded, tenant_id="acme-bank", user="u", question=q)
    other = runner.ask(seeded, tenant_id="nordic-pay", user="u", question=q)
    assert (first["cached"], second["cached"], other["cached"]) == (False, True, False)


class BadCitationFirst(FakeLLM):
    """Cites a non-existent source on the first draft, then behaves."""

    def __init__(self):
        super().__init__()
        self.drafts = 0

    def stream(self, messages, *, small=False):
        self.drafts += 1
        if self.drafts == 1:
            yield "Entities must report everything within 1 hour [S99]."
            return
        yield from super().stream(messages, small=small)


def test_verification_failure_triggers_a_retry(seeded):
    llm = BadCitationFirst()
    original = seeded.llm
    seeded.__dict__["llm"] = llm  # replace the cached dependency
    graph = build_graph(seeded)
    try:
        state = graph.invoke(
            {
                "request": {
                    "tenant_id": "acme-bank",
                    "user": "u",
                    "question": "To whom must financial entities report major ICT incidents?",
                }
            }
        )
    finally:
        seeded.__dict__["llm"] = original
    assert llm.drafts == 2
    assert state["attempts"] == 2
    assert state["status"] == "verified"
    assert "S99" not in state["answer"]


def test_stream_emits_tokens_and_final(seeded):
    events = list(
        runner.ask_stream(
            seeded,
            tenant_id="acme-bank",
            user="u",
            question="Are exit strategies required for ICT services?",
        )
    )
    types = [e["type"] for e in events]
    assert types[0] == "route" and "sources" in types and "token" in types
    assert types[-1] == "final" and events[-1]["citations"]


def test_supervisor_routes_free_text(seeded):
    res = runner.ask(
        seeded, tenant_id="acme-bank", user="u", question="Extract obligations in Article 17"
    )
    assert res["route"] == "obligations"
    assert res["obligations"] and all(o["ref"].startswith("art_17") for o in res["obligations"])


def test_gap_analysis_pauses_for_review_and_resumes(seeded):
    from compliance_assistant.db import repository as repo

    with seeded.sessions.begin() as s:
        job_id = repo.create_gap_analysis(
            s,
            tenant_id="acme-bank",
            celex="32022R2554",
            articles=["19", "28"],
            requested_by="alice",
        ).id
    assert process_one(seeded) == job_id
    with seeded.sessions() as s:
        job = s.get(GapAnalysis, job_id)
        assert job.status == GapStatus.AWAITING_REVIEW
        assert job.summary["total"] == len(job.assessments) > 0
        # Art. 19 also binds Member States and the ECB; those duties are not client gaps
        assert job.summary["authority_duties_excluded"] > 0
        assert {a.coverage.value for a in job.assessments} <= {"covered", "partial", "missing"}
        first = job.assessments[0].obligation_id

    with seeded.sessions.begin() as s:
        job = s.get(GapAnalysis, job_id)
        repo.add_review_decision(
            s, job, reviewer="alice", decision="approve", comment="ok", overrides={first: "missing"}
        )
        job.status = GapStatus.RESUME_REQUESTED
    process_one(seeded)
    with seeded.sessions() as s:
        job = s.get(GapAnalysis, job_id)
        assert job.status == GapStatus.COMPLETED
        overridden = next(a for a in job.assessments if a.obligation_id == first)
        assert overridden.coverage.value == "missing"
        assert "overridden by analyst" in overridden.rationale


def test_change_detection_runs_impact_agent(seeded):
    from compliance_assistant.db import repository as repo
    from compliance_assistant.ingestion.parsers import parse_eurlex_xhtml
    from compliance_assistant.ingestion.pipeline import DATA_DIR
    from compliance_assistant.text import sha256

    act = parse_eurlex_xhtml((DATA_DIR / "acts" / "32022R2554_dora.xhtml").read_bytes())
    provs = list(act.provisions)
    i = next(k for k, p in enumerate(provs) if p.ref == "art_19.3")
    text = provs[i].text + " Clients shall be informed within 2 hours."
    provs[i] = type(provs[i])(**{**provs[i].__dict__, "text": text, "content_hash": sha256(text)})
    with seeded.sessions.begin() as s:
        _, changes = repo.upsert_act_version(
            s,
            celex="32022R2554",
            short_name="DORA",
            title=act.title,
            source_url="",
            source_key=None,
            provisions=provs,
        )
    assert [c.ref for c in changes] == ["art_19.3"]
    impact = runner.run_change_impact(seeded, tenant_id="acme-bank", celex="32022R2554")
    assert "art_19.3" in impact["summary"]
    assert set(impact["affected_sections"]) <= set(impact["candidates"])


def test_obligation_route_without_articles_falls_back_to_qa(seeded):
    from compliance_assistant.agents.nodes import Nodes

    class AlwaysObligations:
        small = True

        def complete(self, messages, *, small=False):
            return '{"route": "obligations", "reason": "mentions obligations"}'

        def stream(self, messages, *, small=False):
            yield self.complete(messages)

    original = seeded.__dict__.get("llm")
    seeded.__dict__["llm"] = AlwaysObligations()
    try:
        nodes = Nodes(seeded)
        q = {"tenant_id": "acme-bank", "question": "Which reports are owed after an incident?"}
        assert nodes.supervisor({"request": q})["route"] == "qa"
        q = {**q, "question": "Extract obligations in Article 17"}
        assert nodes.supervisor({"request": q})["route"] == "obligations"
    finally:
        if original is None:
            seeded.__dict__.pop("llm", None)
        else:
            seeded.__dict__["llm"] = original


def test_authority_duties_are_told_apart_from_entity_duties():
    from compliance_assistant.agents.addressees import is_authority_duty

    for actor in ["The ECB", "Member States", "EBA, ESMA or EIOPA", "The competent authority"]:
        assert is_authority_duty(actor), actor
    for actor in [
        "Financial entities",
        "Credit institutions classified as significant",
        "Issuers of asset-referenced tokens",
        "The management body of the financial entity",
        "",
    ]:
        assert not is_authority_duty(actor), actor


def test_plain_questions_skip_the_router_call(seeded, monkeypatch):
    from compliance_assistant.agents.nodes import _needs_router

    assert not _needs_router({"question": "Who approves the ICT risk framework?"})
    assert _needs_router({"question": "Extract obligations in Article 17"})
    assert _needs_router({"question": "What changed in DORA and what is the impact?"})
    calls: list[str] = []
    inner = seeded.llm

    class Counting:
        def complete(self, messages, *, small=False):  # type: ignore[no-untyped-def]
            calls.append(messages[0]["content"].split("\n", 1)[0])
            return inner.complete(messages, small=small)

        def stream(self, messages, *, small=False):  # type: ignore[no-untyped-def]
            calls.append(messages[0]["content"].split("\n", 1)[0])
            return inner.stream(messages, small=small)

    monkeypatch.setitem(seeded.__dict__, "llm", Counting())
    question = "Who approves the ICT budget?"
    res = runner.ask(seeded, tenant_id="router-test", user="u", question=question)
    assert res["route"] == "qa"
    assert "TASK: route" not in calls


def test_evaluation_answers_bypass_the_answer_cache(seeded):
    question = "What must the ICT-related incident management process include?"
    first = runner.ask(seeded, tenant_id="cache-test", user="u", question=question)
    again = runner.ask(seeded, tenant_id="cache-test", user="u", question=question)
    fresh = runner.ask(seeded, tenant_id="cache-test", user="u", question=question, use_cache=False)
    assert (first["cached"], again["cached"], fresh["cached"]) == (False, True, False)
