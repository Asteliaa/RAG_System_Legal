"""Deterministic, offline stand-in for an LLM.

It reads the `TASK:` marker and `<data>` JSON of the prompts in `prompts.py` and produces
simple extractive outputs. Used by unit tests, CI and `LLM_PROVIDER=fake` demos. It is not a
model: quality numbers measured with it say nothing about generation quality.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from compliance_assistant.llm.client import Message
from compliance_assistant.text import content_tokens

_DATA_RE = re.compile(r"<data>\s*(.*?)\s*</data>", re.DOTALL)
_NO_ANSWER = "I cannot answer this from the indexed regulations."


def _task_and_data(messages: list[Message]) -> tuple[str, dict[str, Any]]:
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    task = system.split("\n", 1)[0].removeprefix("TASK:").strip()
    user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    match = _DATA_RE.search(user)
    if not match:  # a JSON-repair turn: re-use the original user message
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        match = _DATA_RE.search(user)
    return task, json.loads(match.group(1)) if match else {}


def _overlap(a: str, b: str) -> float:
    ta, tb = set(content_tokens(a)), set(content_tokens(b))
    return len(ta & tb) / len(ta) if ta else 0.0


def _first_sentence(text: str, limit: int = 320) -> str:
    text = re.sub(r"^\d+\.\s+", "", text.strip())
    sentence = re.split(r"(?<=[.;:])\s", text, maxsplit=1)[0]
    return sentence[:limit].rstrip()


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(self, messages: list[Message], *, small: bool = False) -> str:
        task, data = _task_and_data(messages)
        self.calls.append(task)
        handler = getattr(self, f"_{task}", None)
        if handler is None:
            return "{}"
        result = handler(data)
        return result if isinstance(result, str) else json.dumps(result)

    def stream(self, messages: list[Message], *, small: bool = False) -> Iterator[str]:
        text = self.complete(messages, small=small)
        yield from re.findall(r"\S+\s*", text)

    # ------------------------------------------------------------------ tasks
    def _route(self, data: dict[str, Any]) -> dict[str, Any]:
        q = data.get("question", "").lower()
        if any(w in q for w in ("gap", "our polic", "compliant", "cover")):
            route = "gap_analysis"
        elif any(w in q for w in ("changed", "amend", "change impact", "new version")):
            route = "change_impact"
        elif any(w in q for w in ("list the obligations", "extract obligations", "obligations in")):
            route = "obligations"
        else:
            route = "qa"
        return {"route": route, "reason": "keyword heuristic (fake LLM)"}

    def _answer(self, data: dict[str, Any]) -> str:
        sources = data.get("sources", [])
        if not sources:
            return _NO_ANSWER
        question = data.get("question", "")
        ranked = sorted(sources, key=lambda s: _overlap(question, s["text"]), reverse=True)
        best = ranked[0]
        if _overlap(question, best["text"]) < 0.3:
            return _NO_ANSWER
        parts = [f"According to {best['citation']}, {_first_sentence(best['text'])} [{best['id']}]"]
        if len(ranked) > 1 and _overlap(question, ranked[1]["text"]) >= 0.3:
            nxt = ranked[1]
            parts.append(
                f"See also {nxt['citation']}: {_first_sentence(nxt['text'])} [{nxt['id']}]"
            )
        return " ".join(parts)

    def _verify(self, data: dict[str, Any]) -> dict[str, Any]:
        answer = data.get("answer", "")
        if answer.startswith(_NO_ANSWER):
            return {"supported": True, "unsupported_claims": [], "feedback": ""}
        cited = set(re.findall(r"\[(S\d+)\]", answer))
        ok = bool(cited)
        return {
            "supported": ok,
            "unsupported_claims": [] if ok else [answer[:120]],
            "feedback": "" if ok else "Cite the sources for every claim.",
        }

    def _extract_obligations(self, data: dict[str, Any]) -> dict[str, Any]:
        text = data.get("provision", {}).get("text", "")
        obligations = []
        for sentence in re.split(r"(?<=[.;])\s+", text):
            m = re.search(r"([A-Z][^.;:]{2,120}?)\s+(shall|must)\s+(?!not\b)(.+)", sentence)
            if not m or "Commission shall be empowered" in sentence:
                continue
            actor = re.sub(r"^(\d+\.\s+|\([a-z]\)\s*)", "", m.group(1)).strip()
            deadline = re.search(r"(within [^,.;]+|without undue delay|at least [^,.;]+)", sentence)
            obligations.append(
                {
                    "actor": actor[:120],
                    "action": m.group(3).strip().rstrip(";.")[:400],
                    "deadline": deadline.group(1) if deadline else None,
                    "category": "other",
                }
            )
        return {"obligations": obligations[:5]}

    def _assess_gap(self, data: dict[str, Any]) -> dict[str, Any]:
        ob = data.get("obligation", {})
        target = f"{ob.get('action', '')}"
        sections = data.get("policy_sections", [])
        if not sections:
            return {
                "coverage": "missing",
                "evidence": [],
                "rationale": "No policy text.",
                "confidence": 0.6,
            }
        scored = sorted(
            ((s, _overlap(target, s["text"])) for s in sections), key=lambda x: x[1], reverse=True
        )
        best, score = scored[0]
        if score >= 0.45:
            coverage = "covered"
        elif score >= 0.25:
            coverage = "partial"
        else:
            coverage = "missing"
        evidence = [best["id"]] if coverage != "missing" else []
        return {
            "coverage": coverage,
            "evidence": evidence,
            "rationale": f"Term overlap with the best matching section is {score:.2f}.",
            "confidence": round(0.5 + abs(score - 0.35), 2),
        }

    def _change_impact(self, data: dict[str, Any]) -> dict[str, Any]:
        changes = data.get("changes", [])
        sections = data.get("policy_sections", [])
        affected = [
            s["id"]
            for s in sections
            if any(
                _overlap(c.get("new_text") or c.get("old_text") or "", s["text"]) > 0.2
                for c in changes
            )
        ]
        return {
            "summary": f"{len(changes)} provision(s) changed: "
            + ", ".join(f"{c['ref']} ({c['change_type']})" for c in changes),
            "severity": "high" if len(changes) > 3 else "medium" if changes else "low",
            "affected_sections": affected,
            "recommended_actions": [f"Review policy section {a}" for a in affected],
        }
