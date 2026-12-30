from __future__ import annotations

import time
from typing import Any, Literal

from agents.specialists import (
    clinical_agent_node,
    image_agent_node,
    lab_agent_node,
    report_agent_node,
    research_agent_node,
    verification_agent_node,
)
from schemas.state import AssistantState


def orchestrator_entry_node(state: AssistantState) -> dict[str, Any]:
    """Validate provenance and initialize total latency tracking."""
    if state.get("data_origin") not in ("public", "synthetic"):
        raise ValueError("data_origin must be 'public' or 'synthetic'.")
    latency = {**state.get("latency_ms", {}), "_start": time.perf_counter() * 1000}
    return {"educational_only": True, "latency_ms": latency}


def _route_after_verification(
    state: AssistantState,
) -> Literal["retry_image", "report"]:
    if state.get("abstain"):
        return "report"
    if state.get("has_conflict") and state.get("retry_count", 0) <= state.get("max_retries", 1):
        # First verification pass incremented retry_count to 1 on conflict;
        # avoid re-running the retry branch more than max_retries times.
        if state.get("_retry_executed"):
            return "report"
        return "retry_image"
    return "report"


def _mark_retry_executed_node(state: AssistantState) -> dict[str, Any]:
    return {"_retry_executed": True}  # type: ignore[typeddict-item]


def _finalize_latency_node(state: AssistantState) -> dict[str, Any]:
    latency = dict(state.get("latency_ms", {}))
    start = latency.pop("_start", None)
    if start is not None:
        latency["total"] = round(time.perf_counter() * 1000 - start, 2)
    return {"latency_ms": latency}


def build_medical_assistant_graph():
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(AssistantState)

    graph.add_node("orchestrator", orchestrator_entry_node)
    graph.add_node("clinical", clinical_agent_node)
    graph.add_node("lab", lab_agent_node)
    graph.add_node("image", image_agent_node)
    graph.add_node("research", research_agent_node)
    graph.add_node("verification", verification_agent_node)
    graph.add_node("mark_retry", _mark_retry_executed_node)
    graph.add_node("report", report_agent_node)
    graph.add_node("finalize", _finalize_latency_node)

    graph.add_edge(START, "orchestrator")
    graph.add_edge("orchestrator", "clinical")
    graph.add_edge("clinical", "lab")
    graph.add_edge("lab", "image")
    graph.add_edge("image", "research")
    graph.add_edge("research", "verification")

    graph.add_conditional_edges(
        "verification",
        _route_after_verification,
        {
            "retry_image": "mark_retry",
            "report": "report",
        },
    )
    graph.add_edge("mark_retry", "image")
    graph.add_edge("report", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()