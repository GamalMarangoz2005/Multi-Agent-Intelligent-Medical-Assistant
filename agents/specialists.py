from __future__ import annotations

import time
from typing import Any

from schemas.state import AssistantState, ToolCallRecord
from tools import (
    analyze_medical_image,
    extract_report_text,
    flag_lab_values,
    search_pubmed,
)


def _record_tool(
    state: AssistantState,
    *,
    tool_name: str,
    agent: str,
    ok: bool,
    elapsed_ms: float,
    error: str | None = None,
) -> list[dict[str, Any]]:
    record = ToolCallRecord(
        tool_name=tool_name,
        agent=agent,
        success=ok,
        latency_ms=round(elapsed_ms, 2),
        error=error,
    ).model_dump()
    return [*state.get("tool_calls", []), record]


def clinical_agent_node(state: AssistantState) -> dict[str, Any]:
    t0 = time.perf_counter()
    pdf_result = extract_report_text(state.get("report_pdf_path"))
    elapsed = (time.perf_counter() - t0) * 1000

    symptom_text = (state.get("symptom_text") or "").strip()
    pdf_text = (pdf_result.get("text") or "").strip()
    combined = " | ".join(part for part in (symptom_text, pdf_text) if part)

    lowered = combined.lower()
    asymptomatic = "asymptomatic" in lowered or "routine screening" in lowered
    keywords = [kw for kw in ("cough", "fatigue", "fever", "dyspnea", "pain") if kw in lowered]

    findings = {
        "has_clinical_text": bool(combined),
        "asymptomatic_flag": asymptomatic,
        "keywords": keywords,
        "summary": combined or "No symptom text or report provided.",
    }
    latency = {**state.get("latency_ms", {}), "clinical": round(elapsed, 2)}

    return {
        "extracted_pdf_text": pdf_text or None,
        "clinical_findings": findings,
        "latency_ms": latency,
        "tool_calls": _record_tool(
            state,
            tool_name="extract_report_text",
            agent="clinical",
            ok=bool(pdf_result.get("ok")),
            elapsed_ms=elapsed,
            error=pdf_result.get("error"),
        ),
    }


def lab_agent_node(state: AssistantState) -> dict[str, Any]:
    t0 = time.perf_counter()
    lab_values = state.get("lab_values") or []
    result = flag_lab_values(lab_values)
    elapsed = (time.perf_counter() - t0) * 1000

    latency = {**state.get("latency_ms", {}), "lab": round(elapsed, 2)}
    return {
        "lab_flags": result["flags"],
        "latency_ms": latency,
        "tool_calls": _record_tool(
            state,
            tool_name="flag_lab_values",
            agent="lab",
            ok=len(result["errors"]) == 0,
            elapsed_ms=elapsed,
            error="; ".join(result["errors"]) or None,
        ),
    }


def image_agent_node(state: AssistantState) -> dict[str, Any]:
    t0 = time.perf_counter()
    second_pass = state.get("retry_count", 0) > 0
    focus_hint = "; ".join(state.get("conflict_reasons", [])) or None
    result = analyze_medical_image(
        state.get("image_path"),
        focus_hint=focus_hint,
        second_pass=second_pass,
    )
    elapsed = (time.perf_counter() - t0) * 1000

    findings = {
        "available": result.get("available", False),
        "backend": result.get("backend", "none"),
        "summary": result.get("summary", ""),
        "second_pass": second_pass,
    }
    latency = {**state.get("latency_ms", {}), "image": round(elapsed, 2)}
    return {
        "image_findings": findings,
        "gradcam_path": result.get("gradcam_path") or state.get("gradcam_path"),
        "latency_ms": latency,
        "tool_calls": _record_tool(
            state,
            tool_name="analyze_medical_image",
            agent="image",
            ok=bool(result.get("ok")),
            elapsed_ms=elapsed,
            error=result.get("error"),
        ),
    }


def research_agent_node(state: AssistantState) -> dict[str, Any]:
    t0 = time.perf_counter()
    terms: list[str] = []
    keywords = state.get("clinical_findings", {}).get("keywords") or []
    terms.extend(keywords[:2])

    abnormal_labs = [
        f["name"] for f in (state.get("lab_flags") or []) if f.get("status") in ("low", "high")
    ]
    terms.extend(abnormal_labs[:2])

    if state.get("has_conflict"):
        terms.append("discordant clinical imaging findings")

    query = " ".join(terms).strip()
    if not query:
        latency = {**state.get("latency_ms", {}), "research": round((time.perf_counter() - t0) * 1000, 2)}
        return {"citations": [], "latency_ms": latency}

    result = search_pubmed(query, retmax=2)
    elapsed = (time.perf_counter() - t0) * 1000
    latency = {**state.get("latency_ms", {}), "research": round(elapsed, 2)}
    return {
        "citations": result.get("citations", []),
        "latency_ms": latency,
        "tool_calls": _record_tool(
            state,
            tool_name="search_pubmed",
            agent="research",
            ok=bool(result.get("ok")),
            elapsed_ms=elapsed,
            error=result.get("error"),
        ),
    }


def verification_agent_node(state: AssistantState) -> dict[str, Any]:
    clinical = state.get("clinical_findings") or {}
    lab_flags = state.get("lab_flags") or []
    image_findings = state.get("image_findings") or {}
    citations = state.get("citations") or []

    has_any_modality = bool(
        clinical.get("has_clinical_text")
        or lab_flags
        or image_findings.get("available")
    )
    if not has_any_modality:
        return {
            "has_conflict": False,
            "conflict_reasons": [],
            "evidence_sufficient": False,
            "abstain": True,
            "abstain_reason": "Insufficient multimodal inputs (no symptoms/report, labs, or image).",
        }

    abnormal_labs = [f for f in lab_flags if f.get("status") in ("low", "high")]
    conflicts: list[str] = []
    if clinical.get("asymptomatic_flag") and abnormal_labs:
        names = ", ".join(f["name"] for f in abnormal_labs)
        conflicts.append(f"Asymptomatic clinical note conflicts with abnormal labs ({names}).")

    has_conflict = bool(conflicts)
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 1)

    if has_conflict and retry_count < max_retries:
        return {
            "has_conflict": True,
            "conflict_reasons": conflicts,
            "retry_count": retry_count + 1,
            "evidence_sufficient": False,
            "abstain": False,
            "abstain_reason": None,
        }

    evidence_sufficient = bool(citations) or (not has_conflict and has_any_modality)
    abstain = not evidence_sufficient and has_conflict
    abstain_reason = (
        "Conflict remained unresolved after retry and literature lookup." if abstain else None
    )

    return {
        "has_conflict": has_conflict,
        "conflict_reasons": conflicts,
        "evidence_sufficient": evidence_sufficient,
        "abstain": abstain,
        "abstain_reason": abstain_reason,
    }


def report_agent_node(state: AssistantState) -> dict[str, Any]:
    header = (
        "# Preliminary Educational Assessment\n"
        "> **Scope notice:** Public/synthetic data only. Not a clinical diagnosis.\n\n"
    )
    if state.get("abstain"):
        body = (
            f"**Status:** Abstention requested.\n\n"
            f"**Reason:** {state.get('abstain_reason') or 'Insufficient evidence.'}\n"
        )
        return {"report_markdown": header + body}

    clinical_summary = state.get("clinical_findings", {}).get("summary", "N/A")
    lab_flags = state.get("lab_flags") or []
    citations = state.get("citations") or []
    conflicts = state.get("conflict_reasons") or []

    lab_lines = [
        f"- {f['name']}: {f['value']} {f['unit']} (**{f['status']}**, ref: {f['reference_range']})"
        for f in lab_flags
    ] or ["- None supplied."]

    cite_lines = [
        f"- [{c['pmid']}]({c['url']}) — {c['title']}"
        for c in citations
    ] or ["- No PubMed citations retrieved."]

    conflict_block = ""
    if conflicts:
        conflict_block = "## Uncertainty & Conflicts\n" + "\n".join(f"- {c}" for c in conflicts) + "\n\n"

    body = (
        f"## Clinical Summary\n{clinical_summary}\n\n"
        f"## Image Findings\n{state.get('image_findings', {}).get('summary', 'No image analyzed.')}\n\n"
        f"## Lab Flags\n" + "\n".join(lab_lines) + "\n\n"
        f"{conflict_block}"
        f"## Evidence Links\n" + "\n".join(cite_lines) + "\n"
    )
    return {"report_markdown": header + body}