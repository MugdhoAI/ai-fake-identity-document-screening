from __future__ import annotations
import re
from typing import Any

def extract_fields(image_path: str) -> dict[str, Any]:
    """Tesseract adapter. PaddleOCR can replace this without API changes."""
    try:
        import pytesseract
        text = pytesseract.image_to_string(image_path)
    except Exception:
        return {"status": "unavailable", "warning": "OCR engine is not installed or could not read this image.", "fields": {}, "boxes": []}
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    joined = "\n".join(lines)
    patterns = {
        "name": r"(?:name)\s*[:\-]?\s*([A-Za-z][A-Za-z .]{2,})",
        "dob": r"(?:dob|date of birth)\s*[:\-]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
        "id_number": r"(?:id|number|document no)\s*[:#\-]?\s*([A-Z0-9X-]{4,})",
        "gender": r"(?:gender|sex)\s*[:\-]?\s*(male|female|other)",
    }
    fields = {}
    for key, pattern in patterns.items():
        found = re.search(pattern, joined, re.I)
        if found:
            fields[key] = {"value": found.group(1).strip(), "confidence": 0.75}
    return {"status": "ok", "warning": None, "fields": fields, "boxes": [], "raw_text": joined[:1200]}
