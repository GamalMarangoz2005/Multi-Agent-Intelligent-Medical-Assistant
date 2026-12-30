from __future__ import annotations

from typing import Any
from pydantic import ValidationError

from schemas.state import LabFlag, LabValue


def flag_lab_values(lab_values: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate and flag lab values against supplied reference ranges."""
    flags: list[dict[str, Any]] = []
    errors: list[str] = []

    for idx, raw_item in enumerate(lab_values):
        try:
            item = LabValue.model_validate(raw_item)
        except ValidationError as exc:
            errors.append(f"row_{idx}: {exc.errors()[0]['msg']}")
            continue

        if item.ref_low is not None and item.value < item.ref_low:
            status = "low"
        elif item.ref_high is not None and item.value > item.ref_high:
            status = "high"
        elif item.ref_low is not None or item.ref_high is not None:
            status = "normal"
        else:
            status = "unknown_range"

        low_str = str(item.ref_low) if item.ref_low is not None else "N/A"
        high_str = str(item.ref_high) if item.ref_high is not None else "N/A"
        ref_range = f"{low_str} - {high_str} {item.unit}".strip()

        flagged = LabFlag(
            name=item.name,
            value=item.value,
            unit=item.unit,
            status=status,
            reference_range=ref_range,
        )
        flags.append(flagged.model_dump())

    return {
        "flags": flags,
        "abnormal_count": sum(1 for f in flags if f["status"] in ("low", "high")),
        "errors": errors,
    }