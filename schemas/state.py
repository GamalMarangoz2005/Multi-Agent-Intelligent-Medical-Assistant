from __future__ import annotations

from typing import Literal, TypedDict
from pydantic import BaseModel, Field


DataOrigin = Literal["public", "synthetic"]


class LabValue(BaseModel):
    name: str
    value: float
    unit: str
    ref_low: float | None = None
    ref_high: float | None = None


class LabFlag(BaseModel):
    name: str
    value: float
    unit: str
    status: Literal["low", "normal", "high", "unknown_range"]
    reference_range: str


class Citation(BaseModel):
    pmid: str
    title: str
    source: str = "PubMed"
    url: str | None = None
    relevance_note: str = ""


class ToolCallRecord(BaseModel):
    tool_name: str
    agent: str
    success: bool
    latency_ms: float = 0.0
    error: str | None = None


class AssistantState(TypedDict):
    # Guardrails & provenance
    case_id: str
    data_origin: DataOrigin
    educational_only: bool

    # Multimodal inputs
    image_path: str | None
    symptom_text: str | None
    report_pdf_path: str | None
    lab_values: list[dict]

    # Parsed & specialist agent outputs
    extracted_pdf_text: str | None
    clinical_findings: dict
    image_findings: dict
    gradcam_path: str | None
    lab_flags: list[dict]
    citations: list[dict]

    # Verification, dynamic routing & abstention
    has_conflict: bool
    conflict_reasons: list[str]
    retry_count: int
    max_retries: int
    retry_executed: bool
    evidence_sufficient: bool
    abstain: bool
    abstain_reason: str | None

    # Final deliverable & evaluation telemetry
    report_markdown: str | None
    latency_ms: dict[str, float]
    token_usage: dict[str, int]
    tool_calls: list[dict]


def initial_state(
    case_id: str,
    data_origin: DataOrigin,
    *,
    image_path: str | None = None,
    symptom_text: str | None = None,
    report_pdf_path: str | None = None,
    lab_values: list[dict] | None = None,
    max_retries: int = 1,
) -> AssistantState:
    return {
        "case_id": case_id,
        "data_origin": data_origin,
        "educational_only": True,
        "image_path": image_path,
        "symptom_text": symptom_text,
        "report_pdf_path": report_pdf_path,
        "lab_values": lab_values or [],
        "extracted_pdf_text": None,
        "clinical_findings": {},
        "image_findings": {},
        "gradcam_path": None,
        "lab_flags": [],
        "citations": [],
        "has_conflict": False,
        "conflict_reasons": [],
        "retry_count": 0,
        "max_retries": max_retries,
        "retry_executed": False,
        "evidence_sufficient": False,
        "abstain": False,
        "abstain_reason": None,
        "report_markdown": None,
        "latency_ms": {},
        "token_usage": {},
        "tool_calls": [],
    }