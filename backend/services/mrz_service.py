"""Parse and validate machine-readable zones from OCR text.

The parser is pure: it takes text and returns structured fields plus
check-digit results. A failed check is a screening warning, never an
authenticity verdict, because OCR errors cause false failures.
"""

from __future__ import annotations

import re
from typing import Any

_MRZ_LINE = re.compile(r"^[A-Z0-9<]+$")
_WEIGHTS = (7, 3, 1)
_LAYOUTS = {"TD1": (3, 30), "TD2": (2, 36), "TD3": (2, 44)}


def check_digit(value: str) -> str:
    """Return the ICAO 7-3-1 check digit for an MRZ field."""
    total = 0
    for index, char in enumerate(value):
        if char == "<":
            number = 0
        elif char.isdigit():
            number = int(char)
        else:
            number = ord(char) - 55
        total += number * _WEIGHTS[index % 3]
    return str(total % 10)


def _clean(value: str) -> str:
    return value.replace("<", " ").strip()


def _check(name: str, value: str, expected: str) -> dict[str, str]:
    actual = check_digit(value)
    passed = actual == expected
    return {
        "name": name,
        "status": "PASS" if passed else "WARNING",
        "expected": expected,
        "actual": actual,
        "note": (
            f"{name} check digit matches."
            if passed
            else f"{name} check digit mismatch: expected {expected}, "
            f"computed {actual}. OCR may have misread a character; "
            "review manually."
        ),
    }


def _result(fmt: str, fields: dict[str, Any], checks: list[dict[str, str]]) -> dict[str, Any]:
    status = "PASS" if all(c["status"] == "PASS" for c in checks) else "WARNING"
    return {"detected": True, "format": fmt, "fields": fields, "checks": checks, "status": status}


def _parse_td3(lines: list[str]) -> dict[str, Any]:
    first, second = lines
    surname, _, given = first[5:].partition("<<")
    fields = {
        "document_type": _clean(first[:2]),
        "issuing_state": _clean(first[2:5]),
        "surname": _clean(surname),
        "given_names": _clean(given),
        "document_number": _clean(second[:9]),
        "nationality": _clean(second[10:13]),
        "date_of_birth": second[13:19],
        "sex": _clean(second[20]),
        "expiry_date": second[21:27],
        "optional_data": _clean(second[28:42]),
    }
    checks = [
        _check("document_number", second[:9], second[9]),
        _check("date_of_birth", second[13:19], second[19]),
        _check("expiry_date", second[21:27], second[27]),
        _check("optional_data", second[28:42], second[42]),
        _check(
            "composite",
            second[:10] + second[13:20] + second[21:43],
            second[43],
        ),
    ]
    return _result("TD3", fields, checks)


def _parse_td2(lines: list[str]) -> dict[str, Any]:
    first, second = lines
    surname, _, given = first[5:].partition("<<")
    fields = {
        "document_type": _clean(first[:2]),
        "issuing_state": _clean(first[2:5]),
        "surname": _clean(surname),
        "given_names": _clean(given),
        "document_number": _clean(second[:9]),
        "nationality": _clean(second[10:13]),
        "date_of_birth": second[13:19],
        "sex": _clean(second[20]),
        "expiry_date": second[21:27],
        "optional_data": _clean(second[28:35]),
    }
    checks = [
        _check("document_number", second[:9], second[9]),
        _check("date_of_birth", second[13:19], second[19]),
        _check("expiry_date", second[21:27], second[27]),
        _check(
            "composite",
            second[:10] + second[13:20] + second[21:35],
            second[35],
        ),
    ]
    return _result("TD2", fields, checks)


def _parse_td1(lines: list[str]) -> dict[str, Any]:
    first, second, third = lines
    surname, _, given = third.partition("<<")
    fields = {
        "document_type": _clean(first[:2]),
        "issuing_state": _clean(first[2:5]),
        "document_number": _clean(first[5:14]),
        "optional_data": _clean(first[15:30] + second[18:29]),
        "date_of_birth": second[:6],
        "sex": _clean(second[7]),
        "expiry_date": second[8:14],
        "nationality": _clean(second[15:18]),
        "surname": _clean(surname),
        "given_names": _clean(given),
    }
    checks = [
        _check("document_number", first[5:14], first[14]),
        _check("date_of_birth", second[:6], second[6]),
        _check("expiry_date", second[8:14], second[14]),
        _check(
            "composite",
            first[5:30] + second[:7] + second[8:15] + second[18:29],
            second[29],
        ),
    ]
    return _result("TD1", fields, checks)


def _candidate_lines(text: str) -> list[str]:
    lines = []
    for raw in text.upper().splitlines():
        line = re.sub(r"\s+", "", raw.strip())
        if line and _MRZ_LINE.match(line):
            lines.append(line)
    return lines


def parse_mrz(text: str) -> dict[str, Any]:
    """Detect and parse an MRZ in OCR text, or report not detected."""
    lines = _candidate_lines(text or "")
    for fmt, (count, width) in _LAYOUTS.items():
        for start in range(len(lines) - count + 1):
            group = lines[start : start + count]
            if all(len(line) == width for line in group):
                if fmt == "TD3":
                    return _parse_td3(group)
                if fmt == "TD2":
                    return _parse_td2(group)
                return _parse_td1(group)
    return {
        "detected": False,
        "format": None,
        "fields": {},
        "checks": [],
        "status": "NOT_DETECTED",
        "note": "MRZ: not detected",
    }