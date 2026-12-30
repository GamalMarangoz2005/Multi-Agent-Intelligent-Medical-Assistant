from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import build_medical_assistant_graph
from schemas.state import initial_state

st.set_page_config(page_title="Intelligent Medical Assistant", layout="wide")

st.title("Intelligent Medical Assistant (Educational Prototype)")
st.warning(
    "Public/synthetic records only. Preliminary educational assessment — NOT a clinical diagnosis."
)

cases_path = ROOT / "data" / "synthetic" / "cases.json"
cases = json.loads(cases_path.read_text(encoding="utf-8")) if cases_path.exists() else []
case_map = {c["case_id"]: c for c in cases}

selected_id = st.selectbox(
    "Load synthetic scenario",
    options=["custom"] + list(case_map.keys()),
    format_func=lambda k: "Custom synthetic input" if k == "custom" else f"{k} ({case_map[k]['scenario']})",
)

preset = case_map.get(selected_id, {})

col1, col2 = st.columns(2)
with col1:
    case_id = st.text_input("Case ID", value=preset.get("case_id", "case_custom_01"))
    data_origin = st.selectbox("Data origin", options=["synthetic", "public"], index=0)
    symptom_text = st.text_area(
        "Symptom / clinical text",
        value=preset.get("symptom_text") or "",
        height=110,
    )
with col2:
    labs_default = json.dumps(preset.get("lab_values", []), indent=2)
    labs_raw = st.text_area("Lab values (JSON list)", value=labs_default, height=150)
    uploaded_image = st.file_uploader("Optional image (PNG/JPG)", type=["png", "jpg", "jpeg"])

if st.button("Run Assistant", type="primary"):
    try:
        lab_values = json.loads(labs_raw) if labs_raw.strip() else []
    except json.JSONDecodeError as exc:
        st.error(f"Invalid lab JSON: {exc}")
        st.stop()

    image_path: str | None = None
    if uploaded_image is not None:
        upload_dir = ROOT / "reports" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / uploaded_image.name
        dest.write_bytes(uploaded_image.getbuffer())
        image_path = str(dest)

    state = initial_state(
        case_id=case_id.strip() or "case_custom_01",
        data_origin=data_origin,  # type: ignore[arg-type]
        image_path=image_path,
        symptom_text=symptom_text.strip() or None,
        lab_values=lab_values,
    )

    graph = build_medical_assistant_graph()
    result = graph.invoke(state)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Conflict", str(result.get("has_conflict")))
    m2.metric("Retries", result.get("retry_count", 0))
    m3.metric("Abstain", str(result.get("abstain")))
    m4.metric("Total (ms)", result.get("latency_ms", {}).get("total", "n/a"))

    st.markdown(result.get("report_markdown") or "_No report generated._")

    if result.get("gradcam_path") and Path(result["gradcam_path"]).exists():
        st.image(result["gradcam_path"], caption="Saliency / Heatmap Artifact")

    st.download_button(
        "Download Report (.md)",
        data=result.get("report_markdown") or "",
        file_name=f"{case_id}_report.md",
        mime="text/markdown",
    )

    with st.expander("Tool Calls & Latency Trace"):
        st.json({"latency_ms": result.get("latency_ms"), "tool_calls": result.get("tool_calls")})