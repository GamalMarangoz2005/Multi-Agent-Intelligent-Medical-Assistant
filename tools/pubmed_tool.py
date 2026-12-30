from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


def _cache_path(query: str, retmax: int, cache_dir: str) -> Path:
    digest = hashlib.sha256(f"{query}|{retmax}".encode("utf-8")).hexdigest()[:16]
    root = Path(cache_dir) / "pubmed"
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{digest}.json"


def _fetch_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "Project01-MedicalAssistant/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def search_pubmed(
    query: str,
    *,
    retmax: int = 3,
    cache_dir: str | None = None,
    sleep_seconds: float = 0.4,
) -> dict[str, Any]:
    """Search PubMed via E-utilities with local caching and fallback handling."""
    cleaned = " ".join(query.split()).strip()
    if not cleaned:
        return {"ok": False, "citations": [], "error": "Empty PubMed query.", "cached": False}

    resolved_cache_dir = cache_dir or os.getenv("CACHE_DIR", ".cache")
    cache_file = _cache_path(cleaned, retmax, resolved_cache_dir)
    if cache_file.exists():
        cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
        cached_payload["cached"] = True
        return cached_payload

    params: dict[str, Any] = {
        "db": "pubmed",
        "term": cleaned,
        "retmode": "json",
        "retmax": retmax,
    }
    email = os.getenv("PUBMED_EMAIL", "").strip()
    api_key = os.getenv("PUBMED_API_KEY", "").strip()
    if email:
        params["email"] = email
    if api_key:
        params["api_key"] = api_key

    try:
        search_data = _fetch_json(f"{ESEARCH_URL}?{urllib.parse.urlencode(params)}")
        pmids = search_data.get("esearchresult", {}).get("idlist", [])
        if not pmids:
            payload = {"ok": True, "citations": [], "error": None, "cached": False}
            cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return payload

        time.sleep(sleep_seconds)
        summary_params = {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "json",
        }
        if api_key:
            summary_params["api_key"] = api_key

        summary_data = _fetch_json(f"{ESUMMARY_URL}?{urllib.parse.urlencode(summary_params)}")
        result_map = summary_data.get("result", {})

        citations: list[dict[str, Any]] = []
        for pmid in pmids:
            entry = result_map.get(pmid, {})
            title = (entry.get("title") or "").rstrip(".")
            source = entry.get("source") or "PubMed"
            pubdate = entry.get("pubdate") or ""
            citations.append(
                {
                    "pmid": pmid,
                    "title": title,
                    "source": f"{source} ({pubdate})".strip(),
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    "relevance_note": f"Matched query: {cleaned}",
                }
            )

        payload = {"ok": True, "citations": citations, "error": None, "cached": False}
        cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
    except Exception as exc:
        return {"ok": False, "citations": [], "error": str(exc), "cached": False}