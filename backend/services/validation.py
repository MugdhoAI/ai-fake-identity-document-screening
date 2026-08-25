from __future__ import annotations
from datetime import datetime
import re

def validate(ocr: dict) -> dict:
    fields = ocr.get("fields", {})
    checks, reasons = [], []
    required = ("name", "dob", "id_number")
    for key in required:
        passed = key in fields
        checks.append({"rule": f"{key.replace('_', ' ').title()} present", "status": "PASS" if passed else "WARNING"})
        if not passed: reasons.append(f"{key.replace('_', ' ').title()} could not be extracted; review manually.")
    dob = fields.get("dob", {}).get("value")
    if dob:
        try:
            parsed = datetime.strptime(dob.replace("-", "/"), "%d/%m/%Y")
            valid = parsed <= datetime.now()
        except ValueError: valid = False
        checks.append({"rule": "Date of birth is plausible", "status": "PASS" if valid else "FAIL"})
        if not valid: reasons.append("Date of birth has an invalid or future date format.")
    ident = fields.get("id_number", {}).get("value", "")
    if ident:
        valid = bool(re.fullmatch(r"[A-Z0-9X]{2,}[- ][A-Z0-9X]{2,}", ident.upper()))
        checks.append({"rule": "Demo document number format", "status": "PASS" if valid else "WARNING"})
        if not valid: reasons.append("Document number does not match the expected demo format.")
    failures = sum(c["status"] == "FAIL" for c in checks)
    status = "FAIL" if failures else ("WARNING" if reasons else "PASS")
    return {"status": status, "checks": checks, "reasons": reasons}
