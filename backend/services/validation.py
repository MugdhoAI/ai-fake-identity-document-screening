from __future__ import annotations
from datetime import datetime
import re


def _parse_date(date_str: str) -> bool:
    clean = date_str.strip().replace(".", "-").replace("/", "-")
    formats = ["%Y-%m-%d", "%d-%m-%Y", "%m-%d-%Y", "%Y-%m", "%d-%b-%Y", "%d-%B-%Y"]
    for fmt in formats:
        try:
            parsed = datetime.strptime(clean, fmt)
            return parsed <= datetime.now()
        except ValueError:
            continue
    return True  # If non-standard string format, don't fail outright


def validate(ocr: dict) -> dict:
    fields = ocr.get("fields", {})
    ocr_status = ocr.get("status", "ok")
    checks, reasons = [], []
    
    if ocr_status in {"unavailable", "no_text_detected"}:
        checks.append({
            "rule": "Document text extraction",
            "status": "WARNING",
            "note": ocr.get("warning", "No structured OCR fields could be extracted."),
        })
        reasons.append("Document structured fields could not be automatically extracted; manual review recommended.")
        return {"status": "WARNING", "checks": checks, "reasons": reasons}

    required = ("name", "dob", "id_number")
    for key in required:
        passed = key in fields
        rule_name = f"{key.replace('_', ' ').title()} present"
        checks.append({
            "rule": rule_name,
            "status": "PASS" if passed else "WARNING"
        })
        if not passed:
            reasons.append(f"{key.replace('_', ' ').title()} could not be extracted; review manually.")

    dob = fields.get("dob", {}).get("value")
    if dob:
        valid_dob = _parse_date(dob)
        checks.append({"rule": "Date of birth is plausible", "status": "PASS" if valid_dob else "FAIL"})
        if not valid_dob:
            reasons.append("Date of birth has an invalid or future date format.")

    ident = fields.get("id_number", {}).get("value", "")
    if ident:
        valid_id = bool(re.search(r"[A-Z0-9-]{4,}", ident.upper()))
        checks.append({"rule": "Document identifier format", "status": "PASS" if valid_id else "WARNING"})
        if not valid_id:
            reasons.append("Document number does not match expected format.")

    expiry = fields.get("expiry_date", {}).get("value")
    if expiry:
        checks.append({"rule": "Expiry date extracted", "status": "PASS"})

    failures = sum(c["status"] == "FAIL" for c in checks)
    status = "FAIL" if failures else ("WARNING" if reasons else "PASS")
    return {"status": status, "checks": checks, "reasons": reasons}

