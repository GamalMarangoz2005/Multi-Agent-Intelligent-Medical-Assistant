from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from agents import build_medical_assistant_graph
from schemas.state import initial_state
from tools import extract_report_text, flag_lab_values, search_pubmed


def run_single_agent_baseline(case: dict[str, Any]) -> dict[str, Any]:
    """Minimal single-pass baseline without verification retries or abstention logic."""
    t0 = time.perf_counter()
    pdf_res = extract_report_text(case.get("report_pdf_path"))
    lab_res = flag_lab_values(case.get("lab_values") or [])

    symptom = (case.get("symptom_text") or "").strip()
    keywords = [kw for kw in ("cough", "fatigue", "fever", "dyspnea", "pain") if kw in symptom.lower()]
    abnormal = [f["name"] for f in lab_res["flags"] if f["status"] in ("low", "high")]
    query = " ".join((keywords + abnormal)[:3]).strip()

    citations = []
    pubmed_ok = True
    if query:
        pub_res = search_pubmed(query, retmax=2)
        pubmed_ok = bool(pub_res.get("ok"))
        citations = pub_res.get("citations", [])

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    tool_calls_total = 2 + (1 if query else 0)
    tool_calls_ok = int(bool(pdf_res.get("ok"))) + int(len(lab_res["errors"]) == 0) + (
        int(pubmed_ok) if query else 0
    )

    return {
        "case_id": case["case_id"],
        "scenario": case.get("scenario"),
        "abstained": False,  # baseline does not abstain
        "retries": 0,
        "citations_count": len(citations),
        "tool_call_success_rate": round(tool_calls_ok / max(tool_calls_total, 1), 3),
        "latency_ms": elapsed_ms,
    }


def run_multi_agent_eval(cases: list[dict[str, Any]]) -> dict[str, Any]:
    graph = build_medical_assistant_graph()
    rows: list[dict[str, Any]] = []

    for case in cases:
        state = initial_state(
            case_id=case["case_id"],
            data_origin=case["data_origin"],
            image_path=case.get("image_path"),
            report_pdf_path=case.get("report_pdf_path"),
            symptom_text=case.get("symptom_text"),
            lab_values=case.get("lab_values") or [],
        )
        multi_out = graph.invoke(state)
        base_out = run_single_agent_baseline(case)

        calls = multi_out.get("tool_calls") or []
        multi_rate = (
            round(sum(1 for c in calls if c.get("success")) / len(calls), 3) if calls else 1.0
        )

        rows.append(
            {
                "case_id": case["case_id"],
                "scenario": case.get("scenario"),
                "expected_behavior": case.get("expected_behavior"),
                "multi_agent": {
                    "has_conflict": multi_out.get("has_conflict"),
                    "retries": multi_out.get("retry_count", 0),
                    "abstained": multi_out.get("abstain", False),
                    "citations_count": len(multi_out.get("citations") or []),
                    "tool_call_success_rate": multi_rate,
                    "latency_ms": multi_out.get("latency_ms", {}).get("total"),
                },
                "single_agent_baseline": base_out,
            }
        )

    abstention_matches = sum(
        1
        for r in rows
        if (r["expected_behavior"] == "abstain") == r["multi_agent"]["abstained"]
    )
    conflict_retry_matches = sum(
        1
        for r in rows
        if (r["expected_behavior"] == "retry_image_and_pubmed_then_verify")
        == (r["multi_agent"]["retries"] >= 1)
    )

    return {
        "total_cases": len(rows),
        "abstention_accuracy": round(abstention_matches / max(len(rows), 1), 3),
        "conflict_retry_accuracy": round(conflict_retry_matches / max(len(rows), 1), 3),
        "results": rows,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cases_path = root / "data" / "synthetic" / "cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))

    summary = run_multi_agent_eval(cases)
    out_path = root / "eval" / "results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Cases: {summary['total_cases']} | "
        f"Abstention acc: {summary['abstention_accuracy']} | "
        f"Conflict-retry acc: {summary['conflict_retry_accuracy']}"
    )
    for row in summary["results"]:
        m = row["multi_agent"]
        b = row["single_agent_baseline"]
        print(
            f"- {row['case_id']} ({row['scenario']}): "
            f"multi[conflict={m['has_conflict']}, retries={m['retries']}, abstain={m['abstained']}, "
            f"rate={m['tool_call_success_rate']}, ms={m['latency_ms']}] vs "
            f"base[abstain={b['abstained']}, rate={b['tool_call_success_rate']}, ms={b['latency_ms']}]"
        )


if __name__ == "__main__":
    main()