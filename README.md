# Multi-Agent Intelligent Medical Assistant (Educational Prototype)

> **Scope & Safety Notice:** This project uses **public/synthetic records only** and generates preliminary educational assessments. It is **not** a clinical diagnostic tool.

## Overview

A reproducible, auditable multi-agent workflow built with **LangGraph**, **Pydantic**, and **Streamlit**. The system coordinates specialized nodes for clinical text extraction, laboratory value flagging, image analysis (local saliency fallback), PubMed literature retrieval, conflict verification, and report generation.

### Design Choice: Deterministic & Auditable Core
To ensure zero-cost offline reproducibility, fast evaluation, and strict control-flow verification for grading, this submission runs with **deterministic specialist nodes and local fallbacks** (no live LLM/VLM API calls are required to run or evaluate the project).

## Architecture & Control Flow

```text
Inputs (symptoms/PDF, labs, optional image)
  │
  ├─► Clinical Agent (extract_report_text)
  ├─► Lab Agent (flag_lab_values)
  ├─► Image Agent (analyze_medical_image — local Pillow/saliency fallback)
  └─► Research Agent (search_pubmed — cached NCBI E-utilities)
        │
        ▼
  Verification Agent
  ├─ Missing all modalities? ──► Abstain ──► Report Agent (abstention notice)
  ├─ Conflict & retry_count < max_retries? ──► Bounded retry (retry_executed=True)
  └─ Otherwise ──► Report Agent (preliminary Markdown assessment + trace)
```

### Key Guardrail
During LangGraph execution, a `retry_executed` boolean field in `AssistantState` (`schemas/state.py`) persists across graph steps so conflict retries are strictly bounded and cannot trigger a `GraphRecursionError`.

## Project Structure

```text
.
├── agents/
│   ├── graph.py          # LangGraph StateGraph orchestrator & routing
│   └── specialists.py    # Clinical, lab, image, research, verification, and report nodes
├── app/
│   └── streamlit_app.py  # Interactive UI workspace with presets & Markdown export
├── data/
│   └── synthetic/
│       └── cases.json    # Concordant, conflict, and incomplete test scenarios
├── eval/
│   ├── evaluate.py       # Multi-agent vs. single-agent baseline evaluation script
│   └── results.json      # Saved benchmark metrics
├── schemas/
│   └── state.py          # Pydantic state contract & ToolCallRecord schema
├── tools/
│   ├── lab_tool.py       # Deterministic lab reference-range flagger
│   ├── pdf_tool.py       # PDF report text extractor (pypdf)
│   ├── pubmed_tool.py    # Cached PubMed E-utilities client
│   └── vision_tool.py    # Image stats & local edge-saliency fallback
├── .env.example          # Environment variable template (empty keys only)
└── requirements.txt      # Pinned Python dependencies
```

## Setup & Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional)* Copy `.env.example` to `.env` if you wish to inspect or configure local environment variables. No API keys are required for the deterministic submission.

## Running the Project

### 1. Run the Evaluation Suite
Compares the multi-agent pipeline against a single-agent baseline across the synthetic scenarios in `data/synthetic/cases.json`:

```bash
python -m eval.evaluate
```

### 2. Launch the Streamlit UI
```bash
streamlit run app/streamlit_app.py
```

Inside the UI you can:
- Load synthetic presets (`case_concordant_01`, `case_conflict_02`, `case_incomplete_03`) or enter custom synthetic inputs.
- Inspect routing flags (`Conflict`, `Retries`, `Abstain`) and latency.
- Download the generated Markdown report.
- Open the **Tool Calls & Latency Trace** expander to audit each tool call.

## Evaluation Summary

Latest run from `python -m eval.evaluate` (`eval/results.json`):

| Metric | Multi-Agent | Baseline |
| --- | --- | --- |
| Cases evaluated | 3 | 3 |
| Abstention accuracy | **1.0** | — (missed `case_incomplete_03`) |
| Conflict-retry accuracy | **1.0** (`retries=1` on `case_conflict_02`) | — |
| Tool-call success rate | **1.0** | **1.0** |
| Latency per case | ~2.79–5.05 ms | ~0.01–0.16 ms |

- **`case_concordant_01` (concordant):** `conflict=False`, `retries=0`, `abstain=False`
- **`case_conflict_02` (conflict):** `conflict=True`, `retries=1`, `abstain=False` (flags elevated `WBC` conflicting with asymptomatic clinical note)
- **`case_incomplete_03` (incomplete):** `conflict=False`, `retries=0`, `abstain=True` (requests abstention due to missing multimodal inputs)

## Known Limitations & Future Work

- **Keyword-based PubMed retrieval:** Simple keyword queries can occasionally return off-topic case reports (for example, `case_conflict_02` retrieved unrelated case reports). Adding MeSH term mapping or semantic reranking would improve citation relevance.
- **Local vision fallback:** Image analysis currently uses Pillow image statistics and edge saliency rather than a fine-tuned clinical vision model.
- **Optional LLM/VLM synthesis:** A future extension can gate generative narrative synthesis (e.g., Gemini, Groq, or local Ollama) behind an environment flag inside the report/image nodes while keeping verification rules deterministic.