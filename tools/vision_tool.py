from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()


def analyze_medical_image(
    image_path: str | None,
    *,
    focus_hint: str | None = None,
    output_dir: str = "reports/gradcam",
    second_pass: bool = False,
) -> dict[str, Any]:
    """Analyze a medical image with safe fallback and optional saliency/heatmap output."""
    if not image_path:
        return {
            "ok": True,
            "available": False,
            "backend": "none",
            "summary": "No image provided.",
            "gradcam_path": None,
            "error": None,
        }

    path = Path(image_path)
    if not path.exists() or not path.is_file():
        return {
            "ok": False,
            "available": False,
            "backend": "missing",
            "summary": "",
            "gradcam_path": None,
            "error": f"Image file not found: {image_path}",
        }

    try:
        from PIL import Image, ImageFilter, ImageOps
    except ImportError:
        return {
            "ok": False,
            "available": False,
            "backend": "pillow_missing",
            "summary": "",
            "gradcam_path": None,
            "error": "Pillow is not installed; run `pip install pillow`.",
        }

    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            width, height = rgb.size
            gray = ImageOps.grayscale(rgb)
            hist = gray.histogram()
            total_pixels = max(sum(hist), 1)
            mean_intensity = sum(i * count for i, count in enumerate(hist)) / total_pixels

            # Generate a lightweight fallback saliency map (not a clinical Grad-CAM)
            edges = gray.filter(ImageFilter.FIND_EDGES)
            heatmap = ImageOps.colorize(edges, black="#0b132b", white="#ff6b35")
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            suffix = "_pass2.png" if second_pass else "_saliency.png"
            heatmap_path = out_dir / f"{path.stem}{suffix}"
            heatmap.save(heatmap_path)

            gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
            backend = "local_fallback"
            note = "Local image-stats + edge-saliency fallback (educational prototype only)."
            if gemini_key:
                backend = "gemini_configured_local_fallback"
                note = "GEMINI_API_KEY detected; using local fallback until VLM wrapper is wired."

            pass_label = "second-pass re-check" if second_pass else "initial pass"
            hint_part = f" Focus hint: {focus_hint}." if focus_hint else ""
            summary = (
                f"Image {path.name} ({width}x{height}, mean_intensity={mean_intensity:.1f}/255, "
                f"{pass_label}). {note}{hint_part}"
            )

            return {
                "ok": True,
                "available": True,
                "backend": backend,
                "summary": summary,
                "gradcam_path": str(heatmap_path),
                "error": None,
            }
    except Exception as exc:
        return {
            "ok": False,
            "available": False,
            "backend": "error",
            "summary": "",
            "gradcam_path": None,
            "error": str(exc),
        }