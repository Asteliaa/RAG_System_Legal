"""LangGraph workflow.

START -> supervisor -> {qa | obligations | gap_analysis | change_impact}
      -> verification --(failed, retries left)--> back to the same agent
                      --(gap_analysis)--> human_review (interrupt) -> finalize
                      --(otherwise)--> finalize -> END
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from compliance_assistant.agents.nodes import Nodes
from compliance_assistant.agents.state import AgentState

if TYPE_CHECKING:
    from compliance_assistant.container import Container


def build_graph(container: Container, checkpointer: BaseCheckpointSaver | None = None):
    n = Nodes(container)
    g = StateGraph(AgentState)
    g.add_node("supervisor", n.supervisor)
    g.add_node("qa", n.qa_agent)
    g.add_node("obligations", n.obligation_agent)
    g.add_node("gap_analysis", n.policy_gap_agent)
    g.add_node("change_impact", n.change_impact_agent)
    g.add_node("verification", n.verification)
    g.add_node("human_review", n.human_review)
    g.add_node("finalize", n.finalize)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges(
        "supervisor",
        lambda s: s["route"],
        ["qa", "obligations", "gap_analysis", "change_impact"],
    )
    for agent in ("qa", "obligations", "gap_analysis", "change_impact"):
        g.add_edge(agent, "verification")
    g.add_conditional_edges(
        "verification",
        n.after_verification,
        ["qa", "obligations", "gap_analysis", "change_impact", "human_review", "finalize"],
    )
    g.add_edge("human_review", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
