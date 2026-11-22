"""Graph nodes. Each node is a plain function `state -> partial state update`."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

from langgraph.config import get_stream_writer
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from compliance_assistant.db import repository as repo
from compliance_assistant.db.models import ChangeEvent
from compliance_assistant.llm.client import LLMError, complete_json
from compliance_assistant.llm.prompts import (
    DISCLAIMER,
    answer_prompt,
    assess_gap_prompt,
    change_impact_prompt,
    route_prompt,
    verify_answer_prompt,
)
from compliance_assistant.text import content_tokens

from .addressees import is_authority_duty
from .state import AgentState

if TYPE_CHECKING:
    from compliance_assistant.container import Container

log = logging.getLogger(__name__)

NO_ANSWER = "I cannot answer this from the indexed regulations."
UNVERIFIED = (
    "I could not produce an answer that passes verification against the sources. "
    "Please check the provisions listed below directly."
)
DEFAULT_GAP_ARTICLES = {"32022R2554": ["5", "6", "11", "12", "17", "19", "28"]}
MAX_GAP_OBLIGATIONS = 40
_CITE_RE = re.compile(r"\[(S\d+)\]")


# ------------------------------------------------------------------ schemas


class RouteDecision(BaseModel):
    route: str
    reason: str = ""


class AnswerCheck(BaseModel):
    supported: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    feedback: str = ""


class GapVerdict(BaseModel):
    coverage: str
    evidence: list[str] = Field(default_factory=list)
    rationale: str = ""
    confidence: float = 0.5


class ImpactReport(BaseModel):
    summary: str
    severity: str = "medium"
    affected_sections: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)


def _emit(event: dict[str, Any]) -> None:
    try:
        get_stream_writer()(event)
    except Exception:  # noqa: BLE001 - no stream consumer (plain invoke)
        pass


class Nodes:
    def __init__(self, container: Container) -> None:
        self.c = container
        self.tools = container.tools
        self.max_retries = container.settings.max_verification_retries

    # --------------------------------------------------------------- supervisor
    def supervisor(self, state: AgentState) -> AgentState:
        req = state["request"]
        if req.get("task"):
            route, reason = req["task"], "explicit task"
        elif not _needs_router(req):
            # Without named articles, an act or change wording every route but Q&A is
            # downgraded to Q&A below, so the router call (about 5-15 s locally) is skipped.
            route, reason = "qa", "question without articles or change wording"
        else:
            try:
                decision = complete_json(
                    self.c.llm, route_prompt(req.get("question", "")), RouteDecision, small=True
                )
                route, reason = decision.route, decision.reason
            except LLMError:
                route, reason = "qa", "routing failed, defaulting to Q&A"
            if route not in ("qa", "obligations", "gap_analysis", "change_impact"):
                route = "qa"
            # Free-text chat can only reach read-only flows; jobs go through their endpoints.
            if route == "gap_analysis" and not req.get("celex"):
                route, reason = "qa", f"{reason}; gap analysis needs an explicit job"
            # Extraction needs named articles; a question about obligations is still Q&A.
            if route == "obligations" and not (
                req.get("articles") or _articles_from_text(req.get("question", ""))
            ):
                route, reason = "qa", f"{reason}; no articles named, answering as Q&A"
        _emit({"type": "route", "route": route, "reason": reason})
        return {"route": route, "route_reason": reason, "attempts": 0, "feedback": None}

    # --------------------------------------------------------------------- Q&A
    def qa_agent(self, state: AgentState) -> AgentState:
        req = state["request"]
        sources = state.get("sources")
        if not sources:
            hits = self.tools.search_regulations(
                req["question"], tenant_id=req["tenant_id"], celex=req.get("celex")
            )
            sources = [
                {
                    "id": f"S{i}",
                    "doc_id": h["id"],
                    "celex": h["celex"],
                    "ref": h["ref"],
                    "citation": h["citation"],
                    "heading": h["heading"],
                    "text": h["text"],
                    "score": h["score"],
                }
                for i, h in enumerate(hits, start=1)
            ]
            _emit(
                {
                    "type": "sources",
                    "sources": [
                        {k: s[k] for k in ("id", "citation", "heading", "score")} for s in sources
                    ],
                }
            )
        if state.get("attempts", 0) > 0:
            _emit(
                {"type": "retry", "attempt": state["attempts"], "feedback": state.get("feedback")}
            )

        prompt_sources = [
            {"id": s["id"], "citation": s["citation"], "text": s["text"]} for s in sources
        ]
        parts: list[str] = []
        if not sources:
            parts.append(NO_ANSWER)
            _emit({"type": "token", "text": NO_ANSWER})
        else:
            for tok in self.c.llm.stream(
                answer_prompt(req["question"], prompt_sources, state.get("feedback"))
            ):
                parts.append(tok)
                _emit({"type": "token", "text": tok})
        return {"sources": sources, "draft": "".join(parts).strip()}

    # ------------------------------------------------------------- obligations
    def obligation_agent(self, state: AgentState) -> AgentState:
        req = state["request"]
        celex = req.get("celex") or "32022R2554"
        articles = req.get("articles") or _articles_from_text(req.get("question", ""))
        if not articles:
            return {"obligations": [], "draft": "Please name the article(s) to extract from."}
        obligations = self.tools.extract_obligations(
            celex, articles, force=state.get("attempts", 0) > 0
        )
        return {"obligations": obligations}

    # ------------------------------------------------------------ gap analysis
    def policy_gap_agent(self, state: AgentState) -> AgentState:
        req = state["request"]
        celex = req["celex"] or "32022R2554"
        articles = req.get("articles") or DEFAULT_GAP_ARTICLES.get(celex)
        if not articles:
            raise ValueError("Gap analysis needs a list of articles for this act")

        previous = {a["obligation_id"]: a for a in state.get("assessments", [])}
        retry_ids = set(state.get("verification", {}).get("issues_ids", []) or [])

        obligations = self.tools.list_obligations(celex, articles)
        if not obligations:
            obligations = self.tools.extract_obligations(celex, articles)
        # Duties of supervisors are not controls the client can have; keep them out of the
        # coverage verdicts and report them on their own.
        authority = [ob for ob in obligations if is_authority_duty(ob["actor"])]
        obligations = [ob for ob in obligations if not is_authority_duty(ob["actor"])]
        obligations = obligations[:MAX_GAP_OBLIGATIONS]

        assessments = []
        for i, ob in enumerate(obligations, start=1):
            if ob["id"] in previous and ob["id"] not in retry_ids:
                assessments.append(previous[ob["id"]])
                continue
            text = f"{ob['actor']} {ob['action']}"
            sections = self.tools.search_client_policies(text, tenant_id=req["tenant_id"])
            prompt_sections = [
                {"id": s["id"], "policy": s["policy"], "heading": s["heading"], "text": s["text"]}
                for s in sections
            ]
            feedback = state.get("feedback") if ob["id"] in retry_ids else None
            try:
                verdict = complete_json(
                    self.c.llm,
                    assess_gap_prompt(
                        {
                            "citation": ob["citation"],
                            "actor": ob["actor"],
                            "action": ob["action"],
                            "deadline": ob["deadline"],
                        },
                        prompt_sections,
                        feedback,
                    ),
                    GapVerdict,
                )
            except LLMError as err:
                verdict = GapVerdict(
                    coverage="missing", rationale=f"Model error: {err}", confidence=0.0
                )
            by_id = {s["id"]: s for s in sections}
            assessments.append(
                {
                    "obligation_id": ob["id"],
                    "ref": ob["ref"],
                    "citation": ob["citation"],
                    "obligation_text": f"{ob['actor']} shall {ob['action']}",
                    "coverage": verdict.coverage.lower().strip(),
                    "evidence": [
                        {"id": e, "policy": by_id[e]["policy"], "heading": by_id[e]["heading"]}
                        if e in by_id
                        else {"id": e}
                        for e in verdict.evidence
                    ],
                    "rationale": verdict.rationale,
                    "confidence": max(0.0, min(1.0, verdict.confidence)),
                    "candidates": list(by_id),
                }
            )
            _emit({"type": "progress", "done": i, "total": len(obligations)})
        excluded = [
            {"obligation_id": ob["id"], "citation": ob["citation"], "actor": ob["actor"]}
            for ob in authority
        ]
        return {"assessments": assessments, "excluded": excluded}

    # ----------------------------------------------------------- change impact
    def change_impact_agent(self, state: AgentState) -> AgentState:
        req = state["request"]
        celex = req.get("celex") or "32022R2554"
        with self.c.sessions() as s:
            events = repo.list_change_events(s, celex)[:20]
            changes = [
                {
                    "id": e.id,
                    "ref": e.ref,
                    "change_type": e.change_type,
                    "old_text": (e.old_text or "")[:800],
                    "new_text": (e.new_text or "")[:800],
                }
                for e in events
            ]
        if not changes:
            return {
                "impact": {
                    "summary": "No recorded changes for this act.",
                    "severity": "low",
                    "affected_sections": [],
                    "recommended_actions": [],
                    "candidates": [],
                }
            }
        sections: dict[str, dict[str, Any]] = {}
        for ch in changes:
            query = ch["new_text"] or ch["old_text"]
            for sec in self.tools.search_client_policies(
                query, tenant_id=req["tenant_id"], top_k=3
            ):
                sections[sec["id"]] = sec
        try:
            report = complete_json(
                self.c.llm,
                change_impact_prompt(
                    changes,
                    [
                        {
                            "id": s["id"],
                            "policy": s["policy"],
                            "heading": s["heading"],
                            "text": s["text"],
                        }
                        for s in sections.values()
                    ],
                ),
                ImpactReport,
                small=True,
            )
            impact = report.model_dump()
        except LLMError as err:
            impact = {
                "summary": f"Impact analysis failed: {err}",
                "severity": "unknown",
                "affected_sections": [],
                "recommended_actions": [],
            }
        impact["candidates"] = list(sections)
        impact["changes"] = [{"ref": c["ref"], "change_type": c["change_type"]} for c in changes]
        with self.c.sessions.begin() as s:
            for ch in changes:
                ev = s.get(ChangeEvent, ch["id"])
                if ev is not None:
                    ev.impact = {**(ev.impact or {}), req["tenant_id"]: impact}
        return {"impact": impact}

    # ------------------------------------------------------------ verification
    def verification(self, state: AgentState) -> AgentState:
        route = state["route"]
        attempts = state.get("attempts", 0)
        issues: list[str] = []
        issue_ids: list[str] = []

        if route == "qa":
            issues = self._verify_answer(state)
        elif route == "obligations":
            issues = self._verify_obligations(state)
        elif route == "gap_analysis":
            issues, issue_ids = self._verify_gap(state)
        elif route == "change_impact":
            impact = state.get("impact", {})
            bad = set(impact.get("affected_sections", [])) - set(impact.get("candidates", []))
            if bad:
                impact["affected_sections"] = [
                    a for a in impact["affected_sections"] if a not in bad
                ]
                issues = []  # repaired deterministically

        passed = not issues
        feedback = "; ".join(issues)
        _emit({"type": "verification", "passed": passed, "issues": issues, "attempt": attempts})
        return {
            "verification": {
                "passed": passed,
                "issues": issues,
                "feedback": feedback,
                "issues_ids": issue_ids,
            },
            "feedback": feedback or None,
            "attempts": attempts + 1,
        }

    def _verify_answer(self, state: AgentState) -> list[str]:
        draft = state.get("draft", "")
        sources = state.get("sources", [])
        if draft.startswith(NO_ANSWER):
            return []
        labels = {s["id"] for s in sources}
        cited = set(_CITE_RE.findall(draft))
        issues = []
        if not cited:
            issues.append("The answer cites no sources; cite [S#] for every rule.")
        if unknown := cited - labels:
            issues.append(f"Citations {sorted(unknown)} do not exist in the sources.")
        if issues:
            return issues
        used = [s for s in sources if s["id"] in cited]
        try:
            check = complete_json(
                self.c.llm,
                verify_answer_prompt(
                    state["request"]["question"],
                    draft,
                    [{"id": s["id"], "citation": s["citation"], "text": s["text"]} for s in used],
                ),
                AnswerCheck,
            )
        except LLMError:
            return []  # judge unavailable: deterministic checks passed
        if not check.supported:
            return [check.feedback or "Unsupported claims: " + "; ".join(check.unsupported_claims)]
        return []

    def _verify_obligations(self, state: AgentState) -> list[str]:
        issues = []
        for ob in state.get("obligations", []):
            provision = self.tools.get_provision(ob["celex"], ob["ref"])
            if provision is None:
                issues.append(f"{ob['ref']}: provision not found")
                continue
            action = set(content_tokens(ob["action"]))
            source = set(content_tokens(provision["text"]))
            if action and len(action & source) / len(action) < 0.4:
                issues.append(f"{ob['ref']}: obligation text is not grounded in the provision")
        return issues

    def _verify_gap(self, state: AgentState) -> tuple[list[str], list[str]]:
        issues, ids = [], []
        for a in state.get("assessments", []):
            problem = None
            if a["coverage"] not in ("covered", "partial", "missing"):
                problem = f"invalid coverage '{a['coverage']}'"
            elif a["coverage"] != "missing" and not a["evidence"]:
                problem = "coverage claimed without evidence"
            elif bad := [e["id"] for e in a["evidence"] if e["id"] not in a["candidates"]]:
                problem = f"evidence {bad} was not among the retrieved policy sections"
            if problem:
                issues.append(f"{a['citation']}: {problem}")
                ids.append(a["obligation_id"])
        return issues, ids

    def after_verification(self, state: AgentState) -> str:
        v = state.get("verification", {})
        if not v.get("passed") and state.get("attempts", 0) <= self.max_retries:
            return state["route"]
        return "human_review" if state["route"] == "gap_analysis" else "finalize"

    # ------------------------------------------------------------ human review
    def human_review(self, state: AgentState) -> AgentState:
        summary = {
            **_coverage_summary(state.get("assessments", [])),
            "authority_duties_excluded": len(state.get("excluded", [])),
        }
        decision = interrupt(
            {
                "type": "gap_review",
                "summary": summary,
                "unverified": state.get("verification", {}).get("issues", []),
                "message": "Approve, reject, or override individual coverage verdicts.",
            }
        )
        overrides: dict[str, str] = decision.get("overrides") or {}
        assessments = []
        for a in state.get("assessments", []):
            a = dict(a)
            if a["obligation_id"] in overrides:
                a["coverage"] = overrides[a["obligation_id"]]
                a["rationale"] += " [overridden by analyst]"
            assessments.append(a)
        return {"assessments": assessments, "review": decision}

    # ---------------------------------------------------------------- finalize
    def finalize(self, state: AgentState) -> AgentState:
        route = state["route"]
        verified = state.get("verification", {}).get("passed", False)
        if route == "qa":
            draft = state.get("draft", "")
            sources = state.get("sources", [])
            if not verified:
                answer = UNVERIFIED
                cited_ids: set[str] = {s["id"] for s in sources[:3]}
            else:
                answer = draft
                cited_ids = set(_CITE_RE.findall(draft))
            label_to_citation = {s["id"]: s["citation"] for s in sources}
            answer = _CITE_RE.sub(
                lambda m: f"[{label_to_citation.get(m.group(1), m.group(1))}]", answer
            )
            citations = [
                {
                    "citation": s["citation"],
                    "celex": s["celex"],
                    "ref": s["ref"],
                    "heading": s["heading"],
                    "quote": s["text"][:400],
                    "text": s["text"],  # full source, for evaluation
                }
                for s in sources
                if s["id"] in cited_ids
            ]
            return {
                "answer": f"{answer}\n\n_{DISCLAIMER}_",
                "citations": citations,
                "status": "verified" if verified else "unverified",
            }
        if route == "gap_analysis":
            decision = (state.get("review") or {}).get("decision", "approve")
            return {"status": "approved" if decision == "approve" else "rejected"}
        return {"status": "verified" if verified else "unverified"}


_CHANGE_RE = re.compile(r"\b(chang\w*|amend\w*|revis\w*|updat\w*|impact\w*|new version)\b", re.I)


def _needs_router(req: dict[str, Any]) -> bool:
    question = req.get("question", "")
    return bool(
        req.get("celex")
        or req.get("articles")
        or _articles_from_text(question)
        or _CHANGE_RE.search(question)
    )


def _articles_from_text(text: str) -> list[str]:
    return re.findall(r"[Aa]rt(?:icle|\.)?\s*(\d+[a-z]?)", text)


def _coverage_summary(assessments: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {"covered": 0, "partial": 0, "missing": 0}
    for a in assessments:
        counts[a["coverage"]] = counts.get(a["coverage"], 0) + 1
    return {"total": len(assessments), **counts}
