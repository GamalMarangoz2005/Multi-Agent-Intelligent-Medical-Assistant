from __future__ import annotations

from pathlib import Path
from typing import Any


def extract_report_text(file_path: str | None, *, max_chars: int = 8000) -> dict[str, Any]:
    """Extract text from a PDF or plain-text report with safe error handling."""
    if not file_path:
        return {"ok": True, "text": "", "source_type": "none", "error": None}

    path = Path(file_path)
    if not path.exists() or not path.is_file():
        return {"ok": False, "text": "", "source_type": "missing", "error": f"File not found: {file_path}"}

    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".csv"}:
        text = path.read_text(encoding="utf-8", errors="replace")[:max_chars]
        return {"ok": True, "text": text, "source_type": suffix.lstrip("."), "error": None}

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            return {
                "ok": False,
                "text": "",
                "source_type": "pdf",
                "error": "pypdf is not installed; run `pip install pypdf`.",
            }

        try:
            reader = PdfReader(str(path))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            text = "\n\n".join(p for p in pages if p)[:max_chars]
            return {
                "ok": True,
                "text": text,
                "page_count": len(reader.pages),
                "source_type": "pdf",
                "error": None,
            }
        except Exception as exc:
            return {"ok": False, "text": "", "source_type": "pdf", "error": str(exc)}

    return {
        "ok": False,
        "text": "",
        "source_type": suffix.lstrip(".") or "unknown",
        "error": f"Unsupported report format: {suffix}",
    }